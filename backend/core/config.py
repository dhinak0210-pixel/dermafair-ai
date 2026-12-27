import secrets

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    APP_NAME: str = "DermaFair AI"
    APP_ENV: str = "development"
    DEBUG: bool = False

    SECRET_KEY: str = "dev-secret-key-change-in-production"
    ADMIN_BOOTSTRAP_TOKEN: str = ""

    @model_validator(mode="after")
    def _ensure_prod_secret(self):
        if self.APP_ENV == "production" and self.SECRET_KEY == "dev-secret-key-change-in-production":
            self.SECRET_KEY = secrets.token_hex(32)
        return self
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    CORS_ORIGINS: str = "http://localhost:5173,http://localhost:3000"

    DATABASE_URL: str = "sqlite:///./dermafair.db"
    MLFLOW_TRACKING_URI: str = "file:./mlruns"
    MLFLOW_EXPERIMENT_NAME: str = "dermafair-skin-classification"

    UPLOAD_DIR: str = "./datasets/uploads"
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: str = "jpg,jpeg,png,webp"
    DATA_RETENTION_DAYS: int = 30

    MODEL_ARTIFACTS_DIR: str = "./ml/artifacts"
    DEFAULT_DEVICE: str = "cpu"
    HF_SPACE_INFER_URL: str = ""

    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip() and o.strip() != "*"]
        if not origins:
            origins = ["https://dermafair-ai.vercel.app"]
        hf_origin = "https://dhina4213-dermafair-ai.static.hf.space"
        if hf_origin not in origins:
            origins.append(hf_origin)
        return origins

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {e.strip().lower() for e in self.ALLOWED_EXTENSIONS.split(",") if e.strip()}


settings = Settings()
