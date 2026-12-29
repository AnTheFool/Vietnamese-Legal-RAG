import gc
from pathlib import Path
from typing import Dict, List

import bm25s
import faiss
import numpy as np
import pandas as pd
import torch
from langchain_huggingface import HuggingFaceEmbeddings

from .query_parser import retrieval_query


class HybridLegalRetriever:
    def __init__(
        self,
        chunks_file: str,
        faiss_dir: str,
        bm25_dir: str,
        embedding_model_name: str = "intfloat/multilingual-e5-base",
        preferred_device: str = "cuda",
        use_fp16: bool = True,
        rrf_k: int = 60,
    ):
        self.rrf_k = rrf_k

        # Chỉ đọc đúng các cột cần thiết để tiết kiệm RAM tối đa
        needed_cols = [
            "chunk_id",
            "doc_id",
            "so_hieu",
            "loai_van_ban",
            "linh_vuc_nganh",
            "tinh_trang",
            "contextual_text",
        ]
        self.df_chunks = pd.read_parquet(chunks_file, columns=needed_cols)

        device = "cuda" if (preferred_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        if device == "cuda" and use_fp16:
            self.embeddings._client.half()
            self.embeddings._client.max_seq_length = 512

        # Đọc trực tiếp file C++ index.faiss (bỏ qua index.pkl gây tràn RAM)
        faiss_index_path = str(Path(faiss_dir) / "index.faiss")
        self.index = faiss.read_index(faiss_index_path)
        self.bm25_retriever = bm25s.BM25.load(bm25_dir, load_corpus=False)

    def retrieve(
        self,
        query: str,
        top_k_dense: int = 25,
        top_k_bm25: int = 25,
        top_k_out: int = 25,
    ) -> List[Dict]:
        """Truy xuất ứng viên từ cả FAISS và BM25S, sau đó hợp nhất bằng RRF."""
        rrf_scores: Dict[int, float] = {}
        search_query = retrieval_query(query)

        # 1. Dense Retrieval (FAISS)
        q_vec = np.array([self.embeddings.embed_query(search_query)], dtype=np.float32)
        _, dense_indices = self.index.search(q_vec, top_k_dense)
        for rank, row_idx in enumerate(dense_indices[0], start=1):
            idx = int(row_idx)
            if idx >= 0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 2. Sparse Lexical Retrieval (BM25S)
        query_tokens = bm25s.tokenize([search_query], stopwords=None, show_progress=False)
        bm25_indices, _ = self.bm25_retriever.retrieve(
            query_tokens, k=top_k_bm25, show_progress=False
        )
        for rank, row_idx in enumerate(bm25_indices[0], start=1):
            idx = int(row_idx)
            if idx >= 0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

        # 3. Lấy top ứng viên theo điểm RRF
        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k_out]
        results = []
        for idx in sorted_indices:
            item = self.df_chunks.iloc[idx].to_dict()
            item["rrf_score"] = rrf_scores[idx]
            results.append(item)
        return results

    def unload(self) -> None:
        """Giải phóng RAM/VRAM sau khi hoàn tất bước truy xuất."""
        del self.index, self.embeddings, self.bm25_retriever, self.df_chunks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
