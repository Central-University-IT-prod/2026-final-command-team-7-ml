import logging
import re
import asyncio
from collections import Counter

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.clients.postgres import pg
from src.clients.qdrant import qdrant_manager
from src.clients.llm import LLMTimeoutError, llm_client
from src.ml.embeddings import embedding_model
from src.ml.mcc_reference import mcc_reference


logger = logging.getLogger(__name__)

router = APIRouter()


def _log_llm_response(endpoint: str, content: str, max_len: int = 2000) -> None:
    preview = content if len(content) <= max_len else content[:max_len] + "...<truncated>"
    logger.info("LLM response [%s]: %s", endpoint, preview)


def _extract_final_answer(content: str) -> str:
    # Remove explicit chain-of-thought blocks when model still emits them.
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned:
        return cleaned

    marker = "</think>"
    idx = content.lower().rfind(marker)
    if idx != -1:
        tail = content[idx + len(marker):].strip()
        if tail:
            return tail

    return content.strip()


def _fallback_explanation(common_codes: list[str], descriptions: dict[str, str]) -> str:
    if not common_codes:
        return "У вас пока не видно общих категорий покупок, поэтому начните с нейтрального знакомства и общих тем."

    top = common_codes[:2]
    top_desc = ", ".join(descriptions[c] for c in top)
    return (
        f"У вас совпадают категории {top_desc}."
    )


# ── Request / Response models ──────────────────────────────────────

class AddEmbeddingsRequest(BaseModel):
    party_rk: str = Field(description="party_rk пользователя")


class FindNearestRequest(BaseModel):
    source_party_rk: str
    filtered_party_rks: list[str]
    top_k: int = Field(default=10, ge=1)


class MatchResult(BaseModel):
    party_rk: str
    score: float


class FindNearestResponse(BaseModel):
    results: list[MatchResult]


class ExplainRequest(BaseModel):
    party_rk_a: str
    party_rk_b: str


class ExplainResponse(BaseModel):
    common_categories: list[str]
    explanation: str


class IcebreakersRequest(BaseModel):
    party_rk_a: str
    party_rk_b: str


class IcebreakersResponse(BaseModel):
    icebreakers: list[str]


class UserTopCategoriesRequest(BaseModel):
    party_rk: str


class UserTopCategoriesResponse(BaseModel):
    top_categories: list[str]
    about_me: str


async def _get_common_category_descriptions(
    party_rk_a: str,
    party_rk_b: str,
) -> tuple[list[str], dict[str, str]]:
    payload_a = await qdrant_manager.get_payload(party_rk_a)
    payload_b = await qdrant_manager.get_payload(party_rk_b)

    if payload_a is None or payload_b is None:
        raise HTTPException(status_code=404, detail="Embeddings not found for one or both users")

    cats_a: list[str] = payload_a.get("top_categories", [])
    cats_b: list[str] = payload_b.get("top_categories", [])

    common = set(cats_a) & set(cats_b)

    # sort by combined popularity rank (most popular for both → first)
    rank_a = {g: i for i, g in enumerate(cats_a)}
    rank_b = {g: i for i, g in enumerate(cats_b)}
    common_sorted = sorted(common, key=lambda g: rank_a.get(g, 999) + rank_b.get(g, 999))

    descriptions = mcc_reference.get_ru_names(common_sorted)
    return common_sorted, descriptions


def _fallback_about_me(top_categories: list[str]) -> str:
    if not top_categories:
        return "Люблю открывать новое, ценю живое общение и приятные моменты каждый день."
    joined = ", ".join(top_categories[:3])
    return (
        f"Мне близки {joined}. Люблю интересные места, теплые разговоры и совместные впечатления."
    )


# ── Endpoints ──────────────────────────────────────────────────────

@router.post("/add-embeddings")
async def add_embeddings(req: AddEmbeddingsRequest):
    row = await pg.fetchone(
        "SELECT mcc_codes FROM t_users WHERE party_rk = $1",
        req.party_rk,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="party_rk not found")

    raw_codes = [c.strip() for c in row["mcc_codes"].split("|") if c.strip()]

    groups = []
    for code in raw_codes:
        group = mcc_reference.map_to_group(code)
        if group is not None:
            groups.append(group)

    if not groups:
        raise HTTPException(status_code=400, detail="No known MCC codes for this user")

    group_counts = Counter(groups)
    top_categories = [g for g, _ in group_counts.most_common(5)]

    vector = embedding_model.build_embedding(groups)

    await qdrant_manager.upsert_embedding(
        user_id=req.party_rk,
        vector=vector,
        payload={
            "mcc_codes": raw_codes,
            "top_categories": top_categories,
        },
    )

    return {
        "status": "ok",
        "party_rk": req.party_rk,
        "vector_dim": len(vector),
    }


@router.post("/user-top-categories", response_model=UserTopCategoriesResponse)
async def user_top_categories(req: UserTopCategoriesRequest):
    row = await pg.fetchone(
        "SELECT mcc_codes FROM t_users WHERE party_rk = $1",
        req.party_rk,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="party_rk not found")

    raw_codes = [c.strip() for c in row["mcc_codes"].split("|") if c.strip()]

    groups = []
    for code in raw_codes:
        group = mcc_reference.map_to_group(code)
        if group is not None:
            groups.append(group)

    if not groups:
        raise HTTPException(status_code=400, detail="No known MCC codes for this user")

    group_counts = Counter(groups)
    top_category_codes = [g for g, _ in group_counts.most_common(5)]
    top_categories = [mcc_reference.get_ru_name(cat) for cat in top_category_codes]

    prompt = (
        "Составь короткий текст 'О себе' на русском (до 50 слов) на основе категорий интересов. "
        "Пиши тепло, естественно и без перечисления всех категорий подряд. Только готовый текст, без пояснений.\n\n"
        f"Категории: {', '.join(top_categories)}"
    )

    try:
        raw_about = await asyncio.wait_for(
            llm_client.generate(
                prompt,
                max_tokens=120,
                temperature=0.3,
                disable_thinking=True,
            ),
            timeout=10.0,
        )
        about_me = _extract_final_answer(raw_about)
        if not about_me:
            about_me = _fallback_about_me(top_categories)
        _log_llm_response("user-top-categories", about_me)
    except (LLMTimeoutError, asyncio.TimeoutError):
        about_me = _fallback_about_me(top_categories)
        logger.warning("LLM user-top-categories timeout. Returning fallback about_me")

    return UserTopCategoriesResponse(
        top_categories=top_categories,
        about_me=about_me,
    )


@router.post("/find-nearest", response_model=FindNearestResponse)
async def find_nearest(req: FindNearestRequest):
    results = await qdrant_manager.search_nearest(
        source_party_rk=req.source_party_rk,
        filtered_party_rks=req.filtered_party_rks,
        top_k=req.top_k,
    )
    
    return FindNearestResponse(
        results=[
            MatchResult(party_rk=r["party_rk"], score=1 - (r["distance"] / 2))
            for r in results
        ],
    )


@router.post("/explain", response_model=ExplainResponse)
async def explain(req: ExplainRequest):
    common_codes, descriptions = await _get_common_category_descriptions(
        req.party_rk_a,
        req.party_rk_b,
    )

    if not common_codes:
        return ExplainResponse(common_categories=[], explanation="No common spending categories found.")

    categories_text = "\n".join(f"- {code}: {descriptions[code]}" for code in common_codes)

    prompt1 = (
        "Тебе дан список категорий покупок на русском. Сформулируй одно короткое предложение (до 20 слов), описывающее общий интерес людей. Начинай с \"Вы оба любите\". Не перечисляй категории напрямую, обобщай смысл."
        f"Общие категории:\n{categories_text}"
    )

    try:
        raw_explanation = await asyncio.wait_for(
            llm_client.generate(
                prompt1,
                max_tokens=80,
                temperature=0.1,
                disable_thinking=True,
            ),
            timeout=10.0,
        )
        explanation = _extract_final_answer(raw_explanation)
        if not explanation:
            explanation = _fallback_explanation(common_codes, descriptions)
        _log_llm_response("explain", explanation)
    except (LLMTimeoutError, asyncio.TimeoutError):
        explanation = _fallback_explanation(common_codes, descriptions)
        logger.warning("LLM explain timeout. Returning fallback explanation")

    return ExplainResponse(
        common_categories=[descriptions[c] for c in common_codes],
        explanation=explanation,
    )


@router.post("/icebreakers", response_model=IcebreakersResponse)
async def icebreakers(req: IcebreakersRequest):
    common_codes, descriptions = await _get_common_category_descriptions(
        req.party_rk_a,
        req.party_rk_b,
    )

    if not common_codes:
        return IcebreakersResponse(
            common_categories=[],
            icebreakers=[
                "Привет! Я тут ищу человека, который любит открывать новые места в городе.",
                "Привет! Как насчёт обсудить любимые места для отдыха на выходных?",
                "Привет! Давай начнём с простого: что тебе чаще всего поднимает настроение?",
            ],
        )

    categories_text = "\n".join(f"- {code}: {descriptions[code]}" for code in common_codes)

    prompt = (
        "Сгенерируй 3 коротких дружелюбных айсбрейкера для чата знакомств на основе общих покупок. Важно в начале как-то поприветствовать.\n"
        "Требования:\n"
        "1) Каждый айсбрейкер в отдельной строке\n"
        "2) Без нумерации\n"
        "3) До 20 слов\n\n"
        f"Общие категории покупок:\n{categories_text}"
    )

    try:
        raw = await llm_client.generate(
            prompt,
            max_tokens=140,
            temperature=0.2,
            disable_thinking=True,
        )
        raw = _extract_final_answer(raw)
        _log_llm_response("icebreakers", raw)
    except LLMTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    lines = [line.strip(" -\t") for line in raw.splitlines() if line.strip()]
    cleaned = [line for line in lines if len(line) > 1]

    if len(cleaned) < 3:
        cleaned = cleaned + [
            "Привет! Вижу, у нас похожие интересы, расскажешь про любимое место?",
            "Привет! Похоже, мы на одной волне, что тебе сейчас особенно интересно?",
            "Привет! Есть идея для приятного разговора: с чего начнём?",
        ]

    return IcebreakersResponse(icebreakers=cleaned[:3])

