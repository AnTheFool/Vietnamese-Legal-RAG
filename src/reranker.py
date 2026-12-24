import gc
from typing import Dict, List

import torch
# pyrefly: ignore[missing-import]
from sentence_transformers import CrossEncoder


class LegalReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        preferred_device: str = "cuda",
        use_fp16: bool = True,
    ):
        device = "cuda" if (preferred_device == "cuda" and torch.cuda.is_available()) else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if (device == "cuda" and use_fp16) else {}

        self.model = CrossEncoder(
            model_name,
            device=device,
            max_length=1024,
            model_kwargs=model_kwargs,
        )

    @staticmethod
    def _lost_in_the_middle_reorder(items: List[Dict]) -> List[Dict]:
        """Đặt đoạn liên quan nhất ở đầu và cuối ngữ cảnh: [1, 3, 4, 2]."""
        if len(items) <= 2:
            return items
        reordered = []
        left, right = [], []
        for idx, item in enumerate(items):
            if idx % 2 == 0:
                left.append(item)
            else:
                right.insert(0, item)
        return left + right

    def rerank(
        self,
        query: str,
        candidates: List[Dict],
        top_k_final: int = 4,
        reorder_lost_in_middle: bool = True,
    ) -> List[Dict]:
        if not candidates:
            return []

        pairs = [(query, cand["contextual_text"]) for cand in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)

        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = float(score)

        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k_final]
        if reorder_lost_in_middle:
            ranked = self._lost_in_the_middle_reorder(ranked)
        return ranked

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()