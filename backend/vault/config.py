from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "VAULT API"
    app_env: str = "development"
    debug: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]
    max_upload_size_bytes: int = 20 * 1024 * 1024  # 20 MiB

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
