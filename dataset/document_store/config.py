"""Configuration for the PostgreSQL document store."""

from __future__ import annotations

from dataclasses import dataclass

import config


@dataclass(frozen=True)
class DocumentStoreConfig:
    """Connection and table settings for the document repository."""

    database_url: str
    table_name: str
    batch_size: int
    enabled: bool = True

    @classmethod
    def from_project_config(cls) -> DocumentStoreConfig:
        return cls(
            database_url=config.DOCUMENT_STORE_DATABASE_URL,
            table_name=config.DOCUMENT_STORE_TABLE_NAME,
            batch_size=config.DOCUMENT_STORE_BATCH_SIZE,
            enabled=config.DOCUMENT_STORE_ENABLED,
        )
