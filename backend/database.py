"""
SQLite persistence layer (SQLAlchemy ORM).

Chosen over PostgreSQL for this deliverable so the whole project runs with
zero external services -- `pip install -r requirements.txt && uvicorn main:app`
and it just works. The schema and all queries are plain SQLAlchemy, so
swapping the engine URL for a real Postgres instance in production is a
one-line change (see README).
"""

from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./scans.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class ScanRecord(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    url = Column(Text, index=True, nullable=False)
    verdict = Column(String(16), nullable=False)       # "safe" | "suspicious" | "malicious"
    confidence = Column(Float, nullable=False)          # 0..100, confidence in the verdict
    malicious_probability = Column(Float, nullable=False)
    top_features = Column(Text, nullable=True)           # JSON string
    from_cache = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    Base.metadata.create_all(bind=engine)


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
