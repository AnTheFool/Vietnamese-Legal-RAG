"""Build a content-hash inventory for the legal corpus and its chunks.

The manifest is SQLite because the current corpus has hundreds of thousands
of chunks. Chunk text is not copied into the manifest; only stable hashes,
lengths, ids and document metadata are stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import pyarrow.parquet as parquet
import yaml


METADATA_FIELDS = (
    "ten_van_ban",
    "so_hieu",
    "loai_van_ban",
    "linh_vuc_nganh",
    "noi_ban_hanh",
    "nguoi_ky",
    "ngay_ban_hanh",
    "ngay_hieu_luc",
    "ngay_dang",
    "so_cong_bao",
    "tinh_trang",
)
VALIDITY_FIELDS = ("tinh_trang", "ngay_ban_hanh", "ngay_hieu_luc")


def normalize_text(text: str) -> str:
    """Canonicalize Unicode and line endings before hashing text."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of canonical UTF-8 text."""
    canonical = normalize_text(text)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(value, str) and not value.strip()


def _json_value(value: Any) -> Any:
    if _is_missing(value):
        return None
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def _resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _read_metadata(metadata_file: Path) -> Dict[str, Dict[str, Any]]:
    frame = pd.read_parquet(metadata_file)
    if "doc_id" not in frame.columns:
        raise ValueError(f"Metadata parquet has no doc_id column: {metadata_file}")

    metadata_by_id: Dict[str, Dict[str, Any]] = {}
    for row in frame.to_dict(orient="records"):
        doc_id = str(row["doc_id"])
        if doc_id in metadata_by_id:
            raise ValueError(f"Duplicate doc_id in metadata parquet: {doc_id}")
        metadata_by_id[doc_id] = {key: _json_value(value) for key, value in row.items()}
    return metadata_by_id


def _read_qa_counts(qa_file: Path) -> Tuple[int, int]:
    frame = pd.read_excel(qa_file)
    question_col, answer_col = "Câu Hỏi", "Trả lời"
    missing = [col for col in (question_col, answer_col) if col not in frame.columns]
    if missing:
        raise ValueError(f"QA workbook is missing expected columns: {missing}")
    usable = frame[question_col].map(lambda value: not _is_missing(value)) & frame[answer_col].map(
        lambda value: not _is_missing(value)
    )
    return int(len(frame)), int(usable.sum())


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE manifest_info (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            file_name TEXT NOT NULL,
            source_path TEXT NOT NULL,
            doc_hash TEXT NOT NULL,
            status TEXT,
            issued_date TEXT,
            effective_date TEXT,
            validity_note TEXT,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES documents(doc_id),
            chunk_hash TEXT NOT NULL,
            char_count INTEGER NOT NULL
        );
        CREATE INDEX chunks_doc_id_idx ON chunks(doc_id);
        CREATE TABLE missing_metadata (
            doc_id TEXT NOT NULL REFERENCES documents(doc_id),
            field TEXT NOT NULL,
            PRIMARY KEY (doc_id, field)
        );
        CREATE INDEX missing_metadata_field_idx ON missing_metadata(field);
        """
    )


def build_manifest(
    *,
    root: Path,
    raw_docs_dir: Path,
    metadata_file: Path,
    chunks_file: Path,
    qa_file: Path,
    output_file: Path,
    summary_file: Path,
    embedding_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Build SQLite manifest and JSON summary, returning summary statistics."""
    root = root.resolve()
    raw_docs_dir = raw_docs_dir.resolve()
    metadata_file = metadata_file.resolve()
    chunks_file = chunks_file.resolve()
    qa_file = qa_file.resolve()
    output_file = output_file.resolve()
    summary_file = summary_file.resolve()

    for required in (raw_docs_dir, metadata_file, chunks_file, qa_file):
        if not required.exists():
            raise FileNotFoundError(required)

    source_files = sorted(raw_docs_dir.glob("*.txt"))
    if not source_files:
        raise FileNotFoundError(f"No .txt documents found in {raw_docs_dir}")

    metadata_by_id = _read_metadata(metadata_file)
    source_ids = {path.stem for path in source_files}
    metadata_ids = set(metadata_by_id)
    if source_ids != metadata_ids:
        missing_rows = sorted(source_ids - metadata_ids)[:10]
        stale_rows = sorted(metadata_ids - source_ids)[:10]
        raise ValueError(
            "Raw document ids and metadata ids do not match. "
            f"Missing metadata rows (first 10): {missing_rows}; "
            f"metadata without raw files (first 10): {stale_rows}"
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    temp_handle = tempfile.NamedTemporaryFile(
        prefix=f".{output_file.name}.", suffix=".tmp", dir=output_file.parent, delete=False
    )
    temp_manifest = Path(temp_handle.name)
    temp_handle.close()

    missing_counts: Counter[str] = Counter()
    missing_rows: List[Dict[str, str]] = []
    validity_missing_counts: Counter[str] = Counter()
    chunk_count = 0
    generated_at = datetime.now(timezone.utc).isoformat()
    qa_rows, usable_qa_rows = _read_qa_counts(qa_file)
    connection: Optional[sqlite3.Connection] = None

    try:
        connection = sqlite3.connect(temp_manifest)
        with connection:
            _create_schema(connection)
            document_inserts = []
            missing_inserts = []

            for source_path in source_files:
                doc_id = source_path.stem
                metadata = metadata_by_id[doc_id]
                missing_fields = [
                    field for field in METADATA_FIELDS if _is_missing(metadata.get(field))
                ]
                missing_counts.update(missing_fields)
                missing_inserts.extend((doc_id, field) for field in missing_fields)
                missing_rows.extend({"doc_id": doc_id, "field": field} for field in missing_fields)

                missing_validity = [field for field in VALIDITY_FIELDS if field in missing_fields]
                validity_missing_counts.update(missing_validity)
                validity_note = None
                if missing_validity:
                    validity_note = "Thiếu giá trị trong metadata nguồn: " + ", ".join(
                        missing_validity
                    )

                raw_text = source_path.read_bytes().decode("utf-8", errors="replace")
                doc_hash = sha256_text(raw_text)
                metadata_json = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
                try:
                    relative_path = source_path.relative_to(root).as_posix()
                except ValueError:
                    relative_path = str(source_path)

                document_inserts.append(
                    (
                        doc_id,
                        str(metadata.get("file_name") or source_path.name),
                        relative_path,
                        doc_hash,
                        metadata.get("tinh_trang"),
                        metadata.get("ngay_ban_hanh"),
                        metadata.get("ngay_hieu_luc"),
                        validity_note,
                        metadata_json,
                    )
                )

            connection.executemany(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", document_inserts
            )
            connection.executemany(
                "INSERT INTO missing_metadata VALUES (?, ?)", missing_inserts
            )

            parquet_file = parquet.ParquetFile(chunks_file)
            for batch in parquet_file.iter_batches(
                columns=["chunk_id", "doc_id", "raw_text"], batch_size=8192
            ):
                chunk_inserts = []
                for row in batch.to_pylist():
                    raw_chunk = row.get("raw_text") or ""
                    canonical_chunk = normalize_text(raw_chunk)
                    chunk_inserts.append(
                        (
                            str(row["chunk_id"]),
                            str(row["doc_id"]),
                            hashlib.sha256(canonical_chunk.encode("utf-8")).hexdigest(),
                            len(canonical_chunk),
                        )
                    )
                connection.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?)", chunk_inserts
                )
                chunk_count += len(chunk_inserts)

            orphan_count = connection.execute(
                "SELECT COUNT(*) FROM chunks c LEFT JOIN documents d USING (doc_id) "
                "WHERE d.doc_id IS NULL"
            ).fetchone()[0]
            if orphan_count:
                raise ValueError(f"Found {orphan_count} chunks without a matching document")

            info: Dict[str, Any] = {
                "generated_at_utc": generated_at,
                "hash_policy": "NFC; CRLF and CR converted to LF; SHA-256 over UTF-8",
                "source_docs": len(source_files),
                "documents": len(document_inserts),
                "chunks": chunk_count,
                "qa_rows": qa_rows,
                "usable_qa_rows": usable_qa_rows,
                "documents_with_missing_metadata": len({row["doc_id"] for row in missing_rows}),
                "missing_metadata_fields": len(missing_rows),
                "missing_metadata_by_field": dict(sorted(missing_counts.items())),
                "validity_missing_by_field": dict(sorted(validity_missing_counts.items())),
                "embedding_model_from_config": embedding_model,
            }
            connection.executemany(
                "INSERT INTO manifest_info(key, value) VALUES (?, ?)",
                [(key, json.dumps(value, ensure_ascii=False)) for key, value in info.items()],
            )
            connection.commit()

        connection.close()
        connection = None
        os.replace(temp_manifest, output_file)
    except Exception:
        if connection is not None:
            connection.close()
        temp_manifest.unlink(missing_ok=True)
        raise

    summary: Dict[str, Any] = {
        "manifest_file": str(output_file),
        "generated_at_utc": generated_at,
        "hash_policy": "NFC; CRLF and CR converted to LF; SHA-256 over UTF-8",
        "source_docs": len(source_files),
        "documents": len(source_files),
        "chunks": chunk_count,
        "qa_rows": qa_rows,
        "usable_qa_rows": usable_qa_rows,
        "documents_with_missing_metadata": len({row["doc_id"] for row in missing_rows}),
        "missing_metadata_fields": len(missing_rows),
        "missing_metadata_by_field": dict(sorted(missing_counts.items())),
        "validity_missing_by_field": dict(sorted(validity_missing_counts.items())),
        "missing_metadata_records": missing_rows,
        "embedding_model_from_config": embedding_model,
    }
    temp_summary = summary_file.with_name(f".{summary_file.name}.tmp")
    temp_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp_summary, summary_file)
    summary["summary_file"] = str(summary_file)
    return summary


def _load_config(config_path: Path, root: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    paths = config.get("paths", {})
    models = config.get("models", {})
    return {
        "raw_docs_dir": _resolve_path(root, paths["raw_docs_dir"]),
        "metadata_file": _resolve_path(root, paths["metadata_file"]),
        "chunks_file": _resolve_path(root, paths["chunks_file"]),
        "qa_file": _resolve_path(root, paths["res_file"]),
        "output_file": _resolve_path(
            root, paths.get("manifest_file", "data/processed/manifest.sqlite")
        ),
        "summary_file": _resolve_path(
            root, paths.get("manifest_summary_file", "data/processed/manifest_summary.json")
        ),
        "embedding_model": models.get("retrieval_embedding"),
    }


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Project YAML config path"
    )
    parser.add_argument("--output", help="Override the SQLite manifest output path")
    parser.add_argument("--summary", help="Override the JSON summary output path")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    config_path = _resolve_path(root, args.config)
    options = _load_config(config_path, root)
    if args.output:
        options["output_file"] = _resolve_path(root, args.output)
    if args.summary:
        options["summary_file"] = _resolve_path(root, args.summary)

    summary = build_manifest(root=root, **options)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
