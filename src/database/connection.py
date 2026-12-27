"""
Database engine and session management for CivicPulse AI.
Supports both local PostgreSQL (.env) and Streamlit Cloud Secrets (Neon PostgreSQL).
"""

import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import DATABASE_URL


def get_database_url() -> str:
    """Resolve DATABASE_URL from Streamlit secrets if available, else environment."""
    try:
        import streamlit as st
        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"])
    except Exception:
        pass
    return os.getenv("DATABASE_URL", "").strip() or DATABASE_URL


def create_db_engine(url: str = None):
    db_url = url or get_database_url()
    connect_args = {}
    if db_url.startswith("sqlite"):
        connect_args = {"check_same_thread": False}
    return create_engine(db_url, pool_pre_ping=True, connect_args=connect_args)


_ENGINE = None
_SessionLocal = None


def get_session_factory(url: str = None):
    global _ENGINE, _SessionLocal
    if _ENGINE is None or url is not None:
        _ENGINE = create_db_engine(url)
        _SessionLocal = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False)
    return _SessionLocal


@contextmanager
def get_db_session(url: str = None) -> Generator[Session, None, None]:
    factory = get_session_factory(url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
