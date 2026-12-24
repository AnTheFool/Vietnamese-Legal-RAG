import gc
import os
from pathlib import Path
from typing import List

import bm25s
import pandas as pd
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer


def get_best_device(preferred_device: str = "cuda") -> str:
    if preferred_device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_indices(
    chunks_file: str,
    faiss_dir: str,
    bm25_dir: str,
    embedding_model_name: str = "intfloat/multilingual-e5-base",
    preferred_device: str = "cuda",
    use_fp16: bool = True,
    batch_size: int = 64,
    force_rebuild_bm25: bool = False,
) -> None:
    """
    Xây dựng và lưu trữ 2 bộ chỉ mục tối ưu cho GPU 4GB VRAM:
    1. BM25S sparse lexical index.
    2. FAISS dense vector index (dùng SentenceTransformer FP16 + length-sorted batching).
    """
    df_chunks = pd.read_parquet(chunks_file)
    texts: List[str] = df_chunks["contextual_text"].tolist()
    metadatas = df_chunks[
        ["chunk_id", "doc_id", "so_hieu", "loai_van_ban", "linh_vuc_nganh", "tinh_trang", "raw_text"]
    ].to_dict(orient="records")

    print(f"Tổng số chunks cần đánh chỉ mục: {len(texts):,}")

    # --- 1. Xây dựng BM25S Index (Bỏ qua nếu đã build ở lần chạy trước) ---
    if force_rebuild_bm25 or not Path(bm25_dir).exists():
        print("Đang xây dựng BM25S lexical index...")
        corpus_tokens = bm25s.tokenize(texts, stopwords=None, show_progress=True)
        bm25_retriever = bm25s.BM25()
        bm25_retriever.index(corpus_tokens, show_progress=True)

        os.makedirs(bm25_dir, exist_ok=True)
        bm25_retriever.save(bm25_dir)
        print(f"Đã lưu BM25S index tại: {bm25_dir}")

        del corpus_tokens, bm25_retriever
        gc.collect()
    else:
        print(f"Đã có sẵn BM25S index tại '{bm25_dir}', bỏ qua bước tạo lại.")

    # --- 2. Xây dựng FAISS Vector Index với FP16 thật sự & giới hạn max_seq_length ---
    device = get_best_device(preferred_device)
    effective_batch = batch_size if device == "cuda" else 32

    print(f"Đang nạp '{embedding_model_name}' trên {device.upper()} (FP16={use_fp16})...")
    st_model = SentenceTransformer(embedding_model_name, device=device)
    st_model.max_seq_length = 512  # Tránh cấp phát VRAM thừa cho padding 8192 tokens
    if device == "cuda" and use_fp16:
        st_model.half()

    # SentenceTransformer.encode tự động sắp xếp chunk theo độ dài -> tăng tốc 3x-4x
    vectors = st_model.encode(
        texts,
        batch_size=effective_batch,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    del st_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Đang đóng gói và lưu FAISS index xuống ổ đĩa...")
    lc_embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    text_embedding_pairs = list(zip(texts, vectors))
    vectorstore = FAISS.from_embeddings(
        text_embeddings=text_embedding_pairs,
        embedding=lc_embeddings,
        metadatas=metadatas,
    )

    os.makedirs(faiss_dir, exist_ok=True)
    vectorstore.save_local(faiss_dir)
    print(f"Đã lưu FAISS index thành công tại: {faiss_dir}")