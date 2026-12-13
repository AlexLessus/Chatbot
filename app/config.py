from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuración centralizada de la aplicación cargada desde variables de entorno."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram
    telegram_bot_token: str = ""
    telegram_webhook_secret: str = "melomano-secret-token"
    webhook_base_url: str = ""

    # Google Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Spotify API
    spotify_client_id: str = ""
    spotify_client_secret: str = ""

    # Database
    database_url: str = (
        "postgresql+asyncpg://melomano:melomano_secret@localhost:5432/melomano_db"
    )

    # Local NLP Models
    embedding_model_name: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    emotion_model_name: str = "pysentimiento/robertuito-emotion-analysis"
    embedding_dim: int = 384

    # Conversation / RAG limits
    history_window_size: int = 6
    rag_top_k: int = 5
    recent_tracks_limit: int = 25


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Devuelve una instancia cacheada de Settings."""
    return Settings()
