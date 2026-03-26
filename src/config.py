import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    def __init__(self) -> None:
        self.qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
        self.qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
        self.qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "user_embeddings")

        self.pg_host: str = os.getenv("PG_HOST", "localhost")
        self.pg_port: int = int(os.getenv("PG_PORT", "5432"))
        self.pg_user: str = os.getenv("PG_USER", "appuser")
        self.pg_password: str = os.getenv("PG_PASSWORD", "")
        self.pg_database: str = os.getenv("PG_DATABASE", "t_match")

        self.tfidf_model_path: str = os.getenv("TFIDF_MODEL_PATH", "models/tfidf.pkl")

        self.llm_base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:8199/v1")
        self.llm_model_name: str = os.getenv("LLM_MODEL_NAME", "qwen3-8b")

        self.mcc_codes_path: str = os.getenv("MCC_CODES_PATH", "mcc_codes.csv")
        self.mcc_groups_path: str = os.getenv("MCC_GROUPS_PATH", "mcc_groups.json")
        self.cat_to_ru_path: str = os.getenv("CAT_TO_RU_PATH", "cat_to_ru.json")


settings = Settings()
