import json
import sqlite3
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_DIR = PROJECT_ROOT / "data" / "database"
DATABASE_PATH = DATABASE_DIR / "rag.db"


def get_connection() -> sqlite3.Connection:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database() -> None:
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                total_chunks INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                start_word INTEGER NOT NULL,
                end_word INTEGER NOT NULL,
                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
            ON chunks(document_id)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                experiment_name TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                status TEXT NOT NULL,
                config_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                run_dir TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
def save_document(
    document_id: str,
    original_filename: str,
    stored_filename: str,
    file_type: str,
    page_count: int,
    chunks: list[dict],
    status: str = "success",
) -> None:
    with get_connection() as connection:
        connection.execute("PRAGMA foreign_keys = ON")

        connection.execute(
            """
            INSERT INTO documents (
                document_id,
                original_filename,
                stored_filename,
                file_type,
                page_count,
                total_chunks,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                original_filename,
                stored_filename,
                file_type,
                page_count,
                len(chunks),
                status,
            ),
        )

        connection.executemany(
            """
            INSERT INTO chunks (
                chunk_id,
                document_id,
                page_number,
                text,
                word_count,
                start_word,
                end_word
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk["chunk_id"],
                    document_id,
                    chunk["page_number"],
                    chunk["text"],
                    chunk["word_count"],
                    chunk["start_word"],
                    chunk["end_word"],
                )
                for chunk in chunks
            ],
        )


def get_document(document_id: str):
    with get_connection() as connection:
        document = connection.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()

        return dict(document) if document else None

def get_document_chunks(document_id: str) -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM chunks
            WHERE document_id = ?
            ORDER BY page_number, start_word
            """,
            (document_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def list_documents() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM documents
            ORDER BY created_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]


def delete_document(document_id: str) -> bool:
    with get_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM documents WHERE document_id = ?",
            (document_id,),
        )
        return cursor.rowcount > 0


def get_all_chunks(
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    with get_connection() as connection:
        if document_ids:
            placeholders = ",".join("?" for _ in document_ids)
            rows = connection.execute(
                f"""
                SELECT c.*, d.original_filename
                FROM chunks c
                JOIN documents d ON d.document_id = c.document_id
                WHERE c.document_id IN ({placeholders})
                ORDER BY c.document_id, c.page_number, c.start_word
                """,
                tuple(document_ids),
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT c.*, d.original_filename
                FROM chunks c
                JOIN documents d ON d.document_id = c.document_id
                ORDER BY c.document_id, c.page_number, c.start_word
                """
            ).fetchall()

        return [dict(row) for row in rows]


def save_experiment(
    experiment_id: str,
    experiment_name: str,
    dataset_name: str,
    status: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    run_dir: str | None = None,
) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO experiments (
                experiment_id,
                experiment_name,
                dataset_name,
                status,
                config_json,
                metrics_json,
                run_dir
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                experiment_name,
                dataset_name,
                status,
                json.dumps(config),
                json.dumps(metrics),
                run_dir,
            ),
        )


def _deserialize_experiment(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["config"] = json.loads(data.pop("config_json") or "{}")
    data["metrics"] = json.loads(data.pop("metrics_json") or "{}")
    return data


def list_experiments() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM experiments
            ORDER BY created_at DESC
            """
        ).fetchall()

        return [_deserialize_experiment(row) for row in rows]


def get_experiment(experiment_id: str) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()

        return _deserialize_experiment(row) if row else None
