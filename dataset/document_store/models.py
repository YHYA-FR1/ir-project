"""SQLAlchemy table definition for stored documents."""

from __future__ import annotations

from sqlalchemy import JSON, MetaData, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    metadata = MetaData()


_MODEL_CACHE: dict[str, type[Base]] = {}


def build_document_model(table_name: str) -> type[Base]:
    """Return a cached ORM model bound to the configured table name."""
    cached = _MODEL_CACHE.get(table_name)
    if cached is not None:
        return cached

    class StoredDocument(Base):
        __tablename__ = table_name

        dataset_name: Mapped[str] = mapped_column(String(255), primary_key=True)
        doc_id: Mapped[str] = mapped_column(String(255), primary_key=True)
        title: Mapped[str | None] = mapped_column(String(1024), nullable=True)
        content: Mapped[str] = mapped_column(Text, nullable=False)
        metadata_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    _MODEL_CACHE[table_name] = StoredDocument
    return StoredDocument
