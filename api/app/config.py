from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    database_url: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.8-flash"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    max_upload_mb: int = 5
    max_pages: int = 80
    max_uploads_per_session: int = 3
    upload_ttl_hours: int = 24
    questions_per_ip_per_day: int = 30
    uploads_per_ip_per_day: int = 5
    questions_per_day: int = 1000
    seed_samples: bool = True
    web_dir: str | None = None
    model_cache: str | None = None


def load_settings() -> Settings:
    return Settings(
        database_url=os.environ.get("DATABASE_URL") or None,
        gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
        gemini_model=os.environ.get("GEMINI_MODEL") or Settings.gemini_model,
        groq_api_key=os.environ.get("GROQ_API_KEY") or None,
        groq_model=os.environ.get("GROQ_MODEL") or Settings.groq_model,
        max_upload_mb=_int("MAX_UPLOAD_MB", Settings.max_upload_mb),
        max_pages=_int("MAX_PAGES", Settings.max_pages),
        max_uploads_per_session=_int("MAX_UPLOADS_PER_SESSION", Settings.max_uploads_per_session),
        upload_ttl_hours=_int("UPLOAD_TTL_HOURS", Settings.upload_ttl_hours),
        questions_per_ip_per_day=_int("QUESTIONS_PER_IP_PER_DAY", Settings.questions_per_ip_per_day),
        uploads_per_ip_per_day=_int("UPLOADS_PER_IP_PER_DAY", Settings.uploads_per_ip_per_day),
        questions_per_day=_int("QUESTIONS_PER_DAY", Settings.questions_per_day),
        seed_samples=_bool("SEED_SAMPLES", True),
        web_dir=os.environ.get("WEB_DIR") or None,
        model_cache=os.environ.get("MODEL_CACHE") or None,
    )
