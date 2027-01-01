# RAG evaluation summary

Fixture: `data/eval_sample_30.json` (30 câu); câu trả lời được sinh với `top_k=10`.

Expected-document coverage trong index: 0/30 (0.0%). Recall/Hit chỉ dùng case có ít nhất một expected document trong corpus.

## Retrieval

| Cấu hình | Recall@3 | Hit@3 | Recall@5 | Hit@5 | Recall@10 | Hit@10 |
|---|---:|---:|---:|---:|---:|---:|
| hybrid_query_parser | N/A | N/A | N/A | N/A | N/A | N/A |
| hybrid_no_parser | N/A | N/A | N/A | N/A | N/A | N/A |

## Grounding and systems (answers generated with K=10)

| Cấu hình | Có citation `[N]` | Marker `[N]` thiếu nguồn | Stale leakage proxy | Latency mean / p50 / p95 (ms) | Peak RAM (MiB) | Peak VRAM allocated / reserved (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| hybrid_query_parser | 10.0% | 25.0% | 36.9% | 16848.5 / 16498.2 / 19583.2 | 6639.3 | 3859 / 4116 |
| hybrid_no_parser | 6.7% | 33.3% | 36.6% | 16100.5 / 16126.6 / 19148.3 | 6639.3 | 3859 / 4116 |

`missing citation` = marker `[N]` trong câu trả lời không có khóa tương ứng trong citation map. `stale leakage` dùng status tường minh trong manifest làm proxy; 133/16.439 hồ sơ thiếu ngày hiệu lực, và nhãn status không xác nhận hiệu lực pháp lý tại một ngày truy vấn cụ thể.
