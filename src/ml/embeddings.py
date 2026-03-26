import logging
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None

    def _load(self) -> None:
        if self._vectorizer is not None:
            return
        if not os.path.exists(settings.tfidf_model_path):
            raise RuntimeError(f"TF-IDF model not found at {settings.tfidf_model_path}")
        self._vectorizer = joblib.load(settings.tfidf_model_path)
        logger.info("TF-IDF model loaded from %s", settings.tfidf_model_path)

    def build_embedding(self, categories: list[str]) -> list[float]:
        """Прогоняет категории пользователя через обученный TF-IDF."""
        self._load()
        text = " ".join(categories)
        vector = self._vectorizer.transform([text])


        return vector.toarray()[0].tolist()


embedding_model = EmbeddingModel()
