import csv
import json
import logging
from pathlib import Path

from src.config import settings

logger = logging.getLogger(__name__)


class MCCReference:
    def __init__(self) -> None:
        self._groups: dict[str, str] | None = None
        self._group_index: dict[str, int] | None = None
        self._descriptions: dict[str, str] | None = None
        self._ru_names: dict[str, str] | None = None

    def _load_groups(self) -> None:
        if self._groups is not None:
            return
        path = Path(settings.mcc_groups_path)
        with open(path, encoding="utf-8") as f:
            self._groups = json.load(f)

        unique_groups = sorted(set(self._groups.values()))
        self._group_index = {name: idx for idx, name in enumerate(unique_groups)}
        logger.info(
            "Loaded MCC groups from %s (%d codes -> %d groups)",
            path, len(self._groups), len(self._group_index),
        )

    def _load_descriptions(self) -> None:
        if self._descriptions is not None:
            return
        path = Path(settings.mcc_codes_path)
        self._descriptions = {}
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self._descriptions[row["MCC"].strip()] = row["Название"].strip()
        logger.info("Loaded MCC descriptions from %s (%d entries)", path, len(self._descriptions))

    def _load_ru_names(self) -> None:
        if self._ru_names is not None:
            return
        path = Path(settings.cat_to_ru_path)
        with open(path, encoding="utf-8") as f:
            self._ru_names = json.load(f)
        logger.info("Loaded category RU names from %s (%d entries)", path, len(self._ru_names))

    def map_to_group(self, mcc_code: str) -> str | None:
        self._load_groups()
        return self._groups.get(mcc_code)

    def get_group_index(self) -> dict[str, int]:
        self._load_groups()
        return self._group_index

    def get_num_groups(self) -> int:
        self._load_groups()
        return len(self._group_index)

    def get_description(self, mcc_code: str) -> str:
        self._load_descriptions()
        return self._descriptions.get(mcc_code, f"MCC {mcc_code}")

    def get_descriptions(self, mcc_codes: list[str]) -> dict[str, str]:
        self._load_descriptions()
        return {code: self._descriptions.get(code, f"MCC {code}") for code in mcc_codes}

    def get_ru_name(self, category: str) -> str:
        self._load_ru_names()
        return self._ru_names.get(category, category.replace("_", " ").title())

    def get_ru_names(self, categories: list[str]) -> dict[str, str]:
        self._load_ru_names()
        return {cat: self._ru_names.get(cat, cat.replace("_", " ").title()) for cat in categories}


mcc_reference = MCCReference()
