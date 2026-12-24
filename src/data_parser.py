import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from tqdm import tqdm
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Các mẫu tiêu đề cấu trúc phổ biến trong văn bản pháp luật Việt Nam
LEGAL_BOUNDARY_PATTERN = re.compile(
    r"(?m)^(?="
    r"(?:PHẦN|Phần)\s+[IVXLCDM\d]+|"
    r"(?:CHƯƠNG|Chương)\s+[IVXLCDM\d]+|"
    r"(?:MỤC|Mục)\s+[IVXLCDM\d]+|"
    r"Điều\s+\d+[\.\:]?|"
    r"[IVXLCDM]+\.\s+[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ]|"
    r"\d+[\.\-\)]\s+|"
    r"[a-zđ][\/\.\)]\s+"
    r")"
)

METADATA_KEY_MAP = {
    "Ten": "ten_van_ban",
    "So hieu": "so_hieu",
    "Loai van ban": "loai_van_ban",
    "Linh vuc nganh": "linh_vuc_nganh",
    "Noi ban hanh": "noi_ban_hanh",
    "Nguoi ky": "nguoi_ky",
    "Ngay ban hanh": "ngay_ban_hanh",
    "Ngay hieu luc": "ngay_hieu_luc",
    "Ngay dang": "ngay_dang",
    "So cong bao": "so_cong_bao",
    "Tinh trang": "tinh_trang",
}


def parse_single_legal_file(file_path: Path) -> Tuple[str, Dict[str, str]]:
    """
    Tách file văn bản luật thành 2 phần:
    1. Nội dung quy phạm pháp luật chính (đã chuẩn hóa ngắt dòng theo cấu trúc).
    2. Từ điển metadata trích xuất từ khối '--- THÔNG TIN THÊM ---'.
    """
    raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
    raw_text = raw_text.replace("\xa0", " ").replace("\r\n", "\n")

    # Tách phần nội dung chính trước khối metadata cuối file
    split_markers = [
        "--- THÔNG TIN THÊM ---",
        "--- MỤC LỤC ---",
        "--- VĂN BẢN LIÊN QUAN ---",
    ]
    main_body = raw_text
    extra_block = ""

    earliest_pos = len(raw_text)
    for marker in split_markers:
        idx = raw_text.find(marker)
        if idx != -1 and idx < earliest_pos:
            earliest_pos = idx

    if earliest_pos < len(raw_text):
        main_body = raw_text[:earliest_pos]
        extra_block = raw_text[earliest_pos:]

    # Khởi tạo metadata mặc định
    metadata: Dict[str, str] = {
        "file_name": file_path.name,
        "doc_id": file_path.stem,
        "ten_van_ban": "",
        "so_hieu": "",
        "loai_van_ban": "",
        "linh_vuc_nganh": "",
        "noi_ban_hanh": "",
        "nguoi_ky": "",
        "ngay_ban_hanh": "",
        "ngay_hieu_luc": "",
        "tinh_trang": "",
    }

    # Trích xuất khối --- THÔNG TIN THÊM ---
    if "--- THÔNG TIN THÊM ---" in extra_block:
        info_part = extra_block.split("--- THÔNG TIN THÊM ---", 1)[1]
        for end_marker in ("--- MỤC LỤC ---", "--- VĂN BẢN LIÊN QUAN ---"):
            if end_marker in info_part:
                info_part = info_part.split(end_marker, 1)[0]

        for line in info_part.strip().splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                clean_key = key.strip()
                if clean_key in METADATA_KEY_MAP:
                    metadata[METADATA_KEY_MAP[clean_key]] = re.sub(r"\s+", " ", val).strip()

    # Chuẩn hóa khoảng trắng trong nội dung chính nhưng bảo toàn ranh giới điều/khoản
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in main_body.splitlines()]
    lines = [line for line in lines if line]

    reconstructed_lines: List[str] = []
    for line in lines:
        if LEGAL_BOUNDARY_PATTERN.match(line) or line.startswith("- "):
            reconstructed_lines.append("\n" + line)
        else:
            if reconstructed_lines:
                reconstructed_lines[-1] += " " + line
            else:
                reconstructed_lines.append(line)

    clean_body = "\n".join(reconstructed_lines).strip()
    clean_body = re.sub(r"\n{3,}", "\n\n", clean_body)
    return clean_body, metadata


def build_context_header(meta: Dict[str, str]) -> str:
    """Tạo chuỗi định danh ngắn gọn gắn vào đầu mỗi chunk để chống mất ngữ cảnh."""
    parts = []
    if meta.get("loai_van_ban") or meta.get("so_hieu"):
        doc_tag = f"{meta.get('loai_van_ban', '')} {meta.get('so_hieu', '')}".strip()
        parts.append(f"Văn bản: {doc_tag}")
    if meta.get("linh_vuc_nganh"):
        parts.append(f"Lĩnh vực: {meta['linh_vuc_nganh']}")
    if meta.get("ten_van_ban"):
        short_title = meta["ten_van_ban"][:180]
        parts.append(f"Trích yếu: {short_title}")
    if meta.get("tinh_trang"):
        parts.append(f"Tình trạng: {meta['tinh_trang']}")

    if not parts:
        return ""
    return "[" + " | ".join(parts) + "]\n"


def process_corpus(
    raw_docs_dir: str,
    metadata_output_path: str,
    chunks_output_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    min_chunk_length: int = 80,
    add_context_header: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Xử lý toàn bộ 16,440 file .txt và xuất ra 2 file Parquet:
    - documents_metadata.parquet: phục vụ EDA & lọc metadata.
    - legal_chunks.parquet: phục vụ đánh chỉ mục FAISS + BM25.
    """
    docs_path = Path(raw_docs_dir)
    txt_files = sorted(docs_path.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"Không tìm thấy file .txt nào trong thư mục: {raw_docs_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\nPhần ",
            "\nCHƯƠNG ",
            "\nChương ",
            "\nĐiều ",
            "\nMỤC ",
            "\nMục ",
            "\n\n",
            "\n",
            ". ",
            "; ",
            " ",
            "",
        ],
        length_function=len,
    )

    doc_records: List[Dict] = []
    chunk_records: List[Dict] = []

    for file_path in tqdm(txt_files, desc="Parsing & Chunking Legal Docs"):
        clean_body, meta = parse_single_legal_file(file_path)
        meta["char_length"] = len(clean_body)
        meta["word_count"] = len(clean_body.split())
        doc_records.append(meta)

        if not clean_body:
            continue

        raw_chunks = splitter.split_text(clean_body)
        header = build_context_header(meta) if add_context_header else ""

        chunk_idx = 0
        for piece in raw_chunks:
            piece = piece.strip()
            if len(piece) < min_chunk_length:
                continue

            contextual_text = f"{header}{piece}" if header else piece
            chunk_records.append(
                {
                    "chunk_id": f"{meta['doc_id']}_c{chunk_idx:04d}",
                    "doc_id": meta["doc_id"],
                    "so_hieu": meta["so_hieu"],
                    "loai_van_ban": meta["loai_van_ban"],
                    "linh_vuc_nganh": meta["linh_vuc_nganh"],
                    "tinh_trang": meta["tinh_trang"],
                    "raw_text": piece,
                    "contextual_text": contextual_text,
                }
            )
            chunk_idx += 1

    df_meta = pd.DataFrame(doc_records)
    df_chunks = pd.DataFrame(chunk_records)

    os.makedirs(Path(metadata_output_path).parent, exist_ok=True)
    os.makedirs(Path(chunks_output_path).parent, exist_ok=True)

    df_meta.to_parquet(metadata_output_path, index=False)
    df_chunks.to_parquet(chunks_output_path, index=False)

    print(f"Đã lưu metadata của {len(df_meta):,} văn bản -> {metadata_output_path}")
    print(f"Đã tạo {len(df_chunks):,} chunks sạch -> {chunks_output_path}")
    return df_meta, df_chunks