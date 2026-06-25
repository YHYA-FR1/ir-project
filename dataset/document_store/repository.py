"""PostgreSQL document repository for original corpus text."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, func, inspect, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from dataset.document_store.config import DocumentStoreConfig
from dataset.document_store.exceptions import DocumentStoreError
from dataset.document_store.models import build_document_model
from utils.schemas import Document


@dataclass(frozen=True)
class IngestReport:
    """Summary of a bulk ingestion run."""

    dataset_name: str
    inserted: int
    skipped_existing: bool
    total_in_store: int


class PostgreSQLDocumentStore:
    """Persistent store for full original documents keyed by dataset + doc_id."""

    def __init__(self, settings: DocumentStoreConfig | None = None) -> None:
        self._settings = settings or DocumentStoreConfig.from_project_config()
        self._record_model = build_document_model(self._settings.table_name)
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None
        self._initialized = False

    @property
    def settings(self) -> DocumentStoreConfig:
        return self._settings

    def _require_engine(self) -> Engine:
        if self._engine is None:
            try:
                self._engine = create_engine(
                    self._settings.database_url,
                    pool_pre_ping=True,
                    future=True,
                )
                self._session_factory = sessionmaker(
                    bind=self._engine,
                    autoflush=False,
                    autocommit=False,
                    future=True,
                )
            except Exception as exc:
                raise DocumentStoreError(
                    f"Failed to create database engine: {exc}"
                ) from exc
        return self._engine

    def _session(self) -> Session:
        self._require_engine()
        assert self._session_factory is not None
        return self._session_factory()

    def initialize(self) -> None:
        """Create the documents table when it does not already exist."""
        if self._initialized:
            return
        engine = self._require_engine()
        try:
            self._record_model.metadata.create_all(engine, checkfirst=True)
            self._upgrade_schema(engine)
        except Exception as exc:
            raise DocumentStoreError(
                f"Failed to initialize document store table "
                f"{self._settings.table_name!r}: {exc}"
            ) from exc
        self._initialized = True

    def _upgrade_schema(self, engine: Engine) -> None:
        """Apply lightweight column migrations for existing tables."""
        inspector = inspect(engine)
        if self._settings.table_name not in inspector.get_table_names():
            return

        columns = {
            column["name"]: column
            for column in inspector.get_columns(self._settings.table_name)
        }
        title_column = columns.get("title")
        if title_column is None:
            return

        column_type = str(title_column.get("type", "")).upper()
        if "VARCHAR" not in column_type and "CHARACTER VARYING" not in column_type:
            return

        table_name = self._settings.table_name
        with engine.begin() as connection:
            connection.execute(
                text(f'ALTER TABLE "{table_name}" ALTER COLUMN title TYPE TEXT')
            )

    def count(self, dataset_name: str | None = None) -> int:
        """Return stored document count, optionally filtered by dataset."""
        self.initialize()
        with self._session() as session:
            stmt = select(func.count()).select_from(self._record_model)
            if dataset_name is not None:
                stmt = stmt.where(self._record_model.dataset_name == dataset_name)
            return int(session.scalar(stmt) or 0)

    def purge_dataset(self, dataset_name: str) -> int:
        """Delete all stored documents for one dataset. Returns rows removed."""
        from sqlalchemy import delete

        self.initialize()
        with self._session() as session:
            stmt = delete(self._record_model).where(
                self._record_model.dataset_name == dataset_name
            )
            result = session.execute(stmt)
            session.commit()
            return int(result.rowcount or 0)

    def get_by_id(
        self,
        doc_id: str,
        *,
        dataset_name: str | None = None,
    ) -> Document | None:
        """Fetch a single document by id with optional dataset scoping."""
        self.initialize()
        normalized_id = str(doc_id)
        with self._session() as session:
            stmt = select(self._record_model).where(
                self._record_model.doc_id == normalized_id
            )
            if dataset_name is not None:
                stmt = stmt.where(self._record_model.dataset_name == dataset_name)
            row = session.scalar(stmt.limit(1))
            if row is None:
                return None
            return self._to_document(row)

    def get_many(
        self,
        doc_ids: Iterable[str],
        *,
        dataset_name: str | None = None,
    ) -> dict[str, Document]:
        """Batch-fetch documents by id."""
        ids = [str(doc_id) for doc_id in doc_ids]
        if not ids:
            return {}

        self.initialize()
        with self._session() as session:
            stmt = select(self._record_model).where(
                self._record_model.doc_id.in_(ids)
            )
            if dataset_name is not None:
                stmt = stmt.where(self._record_model.dataset_name == dataset_name)
            rows = session.scalars(stmt).all()
            return {row.doc_id: self._to_document(row) for row in rows}

    def upsert_documents(
        self,
        documents: Iterable[Document],
        *,
        dataset_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert or update documents in batches. Returns rows written."""
        self.initialize()
        written = 0
        batch: list[dict[str, Any]] = []

        for document in documents:
            batch.append(self._row_payload(document, dataset_name, metadata))
            if len(batch) >= self._settings.batch_size:
                written += self._flush_batch(batch)
                batch.clear()

        if batch:
            written += self._flush_batch(batch)
        return written

    def ingest_from_dataset(
        self,
        *,
        dataset_name: str | None = None,
        limit: int | None = None,
        skip_if_loaded: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> IngestReport:
        """Load the official dataset corpus into PostgreSQL without splitting."""
        import config as project_config
        from dataset.loader import iter_documents

        resolved_dataset = dataset_name or project_config.DATASET_NAME
        self.initialize()

        if skip_if_loaded:
            existing = self.count(resolved_dataset)
            if existing > 0:
                return IngestReport(
                    dataset_name=resolved_dataset,
                    inserted=0,
                    skipped_existing=True,
                    total_in_store=existing,
                )

        source = self._limited_documents(iter_documents(resolved_dataset), limit)
        inserted = self.upsert_documents(
            source,
            dataset_name=resolved_dataset,
            metadata=metadata,
        )
        return IngestReport(
            dataset_name=resolved_dataset,
            inserted=inserted,
            skipped_existing=False,
            total_in_store=self.count(resolved_dataset),
        )

    @staticmethod
    def _limited_documents(
        documents: Iterable[Document],
        limit: int | None,
    ) -> Iterator[Document]:
        if limit is None:
            yield from documents
            return
        for index, document in enumerate(documents):
            if index >= limit:
                break
            yield document

    def _flush_batch(self, batch: list[dict[str, Any]]) -> int:
        engine = self._require_engine()
        table = self._record_model.__table__
        stmt = pg_insert(table).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=[table.c.dataset_name, table.c.doc_id],
            set_={
                "title": stmt.excluded.title,
                "content": stmt.excluded.content,
                "metadata_json": stmt.excluded.metadata_json,
            },
        )
        with engine.begin() as connection:
            result = connection.execute(stmt)
        return int(result.rowcount or 0)

    def _row_payload(
        self,
        document: Document,
        dataset_name: str,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        row_metadata = dict(metadata or {})
        if document.title:
            row_metadata.setdefault("title_present", True)
        return {
            "dataset_name": dataset_name,
            "doc_id": str(document.doc_id),
            "title": document.title,
            "content": document.text,
            "metadata_json": row_metadata or None,
        }

    @staticmethod
    def _to_document(row: Any) -> Document:
        return Document(
            doc_id=str(row.doc_id),
            text=str(row.content),
            title=row.title,
        )

    def iter_stored_documents(
        self,
        *,
        dataset_name: str | None = None,
        limit: int | None = None,
    ) -> Iterator[Document]:
        """Stream stored documents (utility for diagnostics)."""
        self.initialize()
        with self._session() as session:
            stmt = select(self._record_model)
            if dataset_name is not None:
                stmt = stmt.where(self._record_model.dataset_name == dataset_name)
            if limit is not None:
                stmt = stmt.limit(limit)
            for row in session.scalars(stmt):
                yield self._to_document(row)

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None
            self._initialized = False
