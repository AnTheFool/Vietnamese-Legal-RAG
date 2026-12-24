import os
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def normalize_text(text: str) -> str:
    """Chuẩn hóa chuỗi trước khi tính các độ đo trùng khớp từ vựng."""
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def cosine_similarity_score(pred: str, true: str, emb_model) -> float:
    if not pred or not true:
        return 0.0
    pred_vec = emb_model.embed_query(pred)
    true_vec = emb_model.embed_query(true)
    return float(cosine_similarity([pred_vec], [true_vec])[0][0])


def jaccard_similarity(pred: str, true: str) -> float:
    pred_words = set(normalize_text(pred).split())
    true_words = set(normalize_text(true).split())
    if not pred_words or not true_words:
        return 0.0
    return len(pred_words & true_words) / len(pred_words | true_words)


def token_overlap_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    return overlap / len(true_words)


def bleu_score_simple(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    precision = overlap / len(pred_words)
    bp = 1.0 if len(pred_words) >= len(true_words) else float(np.exp(1.0 - len(true_words) / len(pred_words)))
    return bp * precision


def rouge_l_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    m, n = len(pred_words), len(true_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i - 1] == true_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    precision = lcs / m
    recall = lcs / n
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def load_eval_dataset(res_path: str, sample_size: int = 200, random_seed: int = 42) -> pd.DataFrame:
    """
    Đọc file RES.xlsx (hoặc .csv), làm sạch dòng trống và lấy mẫu cố định.
    """
    path = Path(res_path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    df = df.dropna(subset=["Câu Hỏi", "Trả lời"]).copy()
    df["Câu Hỏi"] = df["Câu Hỏi"].astype(str).str.strip()
    df["Trả lời"] = df["Trả lời"].astype(str).str.strip()
    df = df[(df["Câu Hỏi"] != "") & (df["Trả lời"] != "")]

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    print(f"Đã nạp tập đánh giá gồm {len(df)} cặp Q&A (seed={random_seed}).")
    return df


def evaluate_predictions(
    df_eval: pd.DataFrame,
    predictions: List[str],
    eval_emb_model,
    experiment_name: str = "experiment",
    output_dir: Optional[str] = None,
) -> Dict[str, float]:
    """
    Tính toàn bộ 5 metrics cho danh sách câu trả lời dự đoán và xuất báo cáo chi tiết.
    """
    assert len(df_eval) == len(predictions), "Số lượng câu dự đoán không khớp tập đánh giá!"

    records = []
    for idx, (row, pred) in tqdm(
        enumerate(zip(df_eval.itertuples(), predictions)),
        total=len(df_eval),
        desc=f"Scoring [{experiment_name}]",
    ):
        question = getattr(row, "_1") if not hasattr(row, "Câu Hỏi") else row["Câu Hỏi"]
        ground_truth = str(df_eval.loc[idx, "Trả lời"]).strip()
        pred_clean = str(pred).strip()

        records.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "prediction": pred_clean,
                "Cosine_Similarity": cosine_similarity_score(pred_clean, ground_truth, eval_emb_model),
                "Jaccard_Similarity": jaccard_similarity(pred_clean, ground_truth),
                "Token_Overlap": token_overlap_score(pred_clean, ground_truth),
                "BLEU_Score": bleu_score_simple(pred_clean, ground_truth),
                "ROUGE_L": rouge_l_score(pred_clean, ground_truth),
            }
        )

    df_detail = pd.DataFrame(records)
    metric_cols = [
        "Cosine_Similarity",
        "Jaccard_Similarity",
        "Token_Overlap",
        "BLEU_Score",
        "ROUGE_L",
    ]
    summary = df_detail[metric_cols].mean().to_dict()

    print(f"\n=== KẾT QUẢ ĐÁNH GIÁ: {experiment_name} (N={len(df_detail)}) ===")
    for k, v in summary.items():
        print(f"  {k:<20}: {v:.4f}")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        detail_path = Path(output_dir) / f"{experiment_name}_details.csv"
        df_detail.to_csv(detail_path, index=False, encoding="utf-8-sig")

        summary_path = Path(output_dir) / "metrics_comparison.csv"
        summary_row = pd.DataFrame([{"Experiment": experiment_name, "Num_Samples": len(df_detail), **summary}])
        if summary_path.exists():
            df_old = pd.read_csv(summary_path)
            df_old = df_old[df_old["Experiment"] != experiment_name]
            df_merged = pd.concat([df_old, summary_row], ignore_index=True)
        else:
            df_merged = summary_row
        df_merged.to_csv(summary_path, index=False, encoding="utf-8-sig")
        print(f"Đã lưu chi tiết tại: {detail_path}")

    return summary