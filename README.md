# Vietnamese Legal RAG

Hệ thống hỏi–đáp pháp luật tiếng Việt kết hợp truy xuất từ khóa BM25S, tìm kiếm vector FAISS, cross-encoder reranking và Qwen2.5-3B-Instruct. Pipeline có thể chạy từ Python service hoặc qua các notebook phục vụ tiền xử lý và tái lập thí nghiệm.

Kho dữ liệu hiện có **16.439 văn bản**, **378.851 đoạn** và **2.745 cặp hỏi–đáp** trong `RES.xlsx`. Manifest được chuẩn hóa Unicode NFC và newline trước khi tạo SHA-256 để theo dõi thay đổi văn bản, đoạn và metadata.

## Bắt đầu nhanh

### 1. Cài đặt

Dự án đã được chạy với Python 3.12. Tạo môi trường ảo từ thư mục gốc:

```bash
python -m venv .venv
```

Kích hoạt môi trường:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
source .venv/bin/activate
```

Cài runtime dependencies. `requirements-dev.txt` bao gồm runtime dependencies cùng Jupyter và công cụ lint/test; chọn một trong hai lệnh:

```bash
# Chỉ chạy service và pipeline
python -m pip install -r requirements.txt

# Notebook và phát triển (đã bao gồm requirements.txt)
python -m pip install -r requirements-dev.txt
```

PyTorch cần được cài đúng biến thể CPU/CUDA theo máy. Cấu hình thực nghiệm ban đầu dùng GPU NVIDIA RTX 3050 Laptop 4 GB VRAM; Qwen được nạp 4-bit. Lần chạy model đầu tiên cần Internet để tải model từ Hugging Face.

### 2. Chuẩn bị dữ liệu

Đặt dữ liệu nguồn theo cấu hình trong `configs/config.yaml`. Các tệp `.txt` cần nằm trực tiếp trong `data/raw/export_1/`.

| Đường dẫn | Nội dung |
|---|---|
| `data/raw/export_1/` | Văn bản pháp luật nguồn (`*.txt`) |
| `data/raw/RES.xlsx` | Câu hỏi và đáp án tham chiếu dùng cho phân tích, đánh giá |

[Tải dữ liệu từ thư mục Google Drive của đề bài](https://drive.google.com/drive/u/0/folders/1gSX8w91c6Fu5Gsj5TimXoR8njeF8XFZu).

Thư mục `data/raw/`, `data/processed/` và `artifacts/` bị `.gitignore` loại khỏi Git. Hãy cung cấp dữ liệu nguồn và tạo lại các tệp dẫn xuất trên máy trước khi chạy service.

### 3. Tiền xử lý, tạo manifest và chỉ mục

Từ thư mục gốc của dự án:

1. Chạy notebook `notebooks/01_eda_and_preprocessing.ipynb`. Notebook tạo `documents_metadata.parquet` và `legal_chunks.parquet` trong `data/processed/`.
2. Tạo manifest SQLite và báo cáo thống kê:

   ```bash
   python -m src.manifest_builder
   ```

   Mặc định ghi `data/processed/manifest.sqlite` và `data/processed/manifest_summary.json`. Có thể đổi vị trí bằng `--output` và `--summary`.

3. Chạy `notebooks/02_build_indices.ipynb` để tạo FAISS và BM25S index.
4. Chạy `notebooks/04_final_demo.ipynb` để dùng demo notebook, hoặc chuyển sang service Python ở phần tiếp theo.

Manifest lưu `doc_hash` ở cấp văn bản, `chunk_hash` ở cấp đoạn, metadata hiệu lực/ngày ban hành có trong nguồn và ghi chú cho trường thiếu. Quy tắc hash là NFC, `\r\n`/`\r` chuyển thành `\n`, rồi SHA-256 trên UTF-8. Manifest hiện thống kê 134 văn bản thiếu metadata: 133 trường ngày hiệu lực và 1 trường người ký. Trạng thái hiệu lực phản ánh dữ liệu nguồn; pipeline không tự suy đoán trạng thái pháp lý.

## Dùng service Python

`LegalRAGService` nạp các model và chỉ mục theo `configs/config.yaml`. Chạy từ thư mục gốc:

```python
from src.rag_service import LegalRAGService

service = LegalRAGService.from_config()
try:
    response = service.answer(
        "Theo Luật 45/2019/QH14, Điều 2 Khoản 1, người lao động nào thuộc đối tượng áp dụng?",
        top_k=5,
        mode="hybrid",
    )
    print(response["answer"])
    print(response["citations"])
finally:
    service.unload()
```

Để nhận chuỗi JSON:

```python
service = LegalRAGService.from_config()
try:
    print(service.answer_json("Điều kiện áp dụng là gì?", top_k=5))
finally:
    service.unload()
```

Response có các trường:

- `answer`: câu trả lời của model.
- `citations`: map với khóa chuỗi `"1"`, `"2"`, …; mỗi citation có số hiệu văn bản, Điều/Khoản, `chunk_id`, hai hash, trạng thái hiệu lực, excerpt và score.
- `query_info`: tham chiếu được parser nhận dạng, mức chi tiết và query đã làm sạch.
- `trace`: latency theo `parse_ms`, `retrieve_ms`, `rerank_ms`, `generate_ms`, cùng `total_ms`.
- `missing_citations` và `unused_citations`: citation id bị thiếu trong map hoặc citation map không được câu trả lời dùng.

## HTTP API

API khởi tạo `LegalRAGService` một lần khi process bắt đầu và giải phóng model khi shutdown. Request inference chạy trong threadpool; các lần query dùng chung service và được tuần tự hóa để tránh nhiều lượt generation đồng thời trên cùng GPU.

Tạo file môi trường tùy chọn ở lần chạy đầu, rồi khởi động từ thư mục gốc. Trong Linux/WSL:

```bash
cp .env.example .env
uvicorn app:app --host 0.0.0.0 --port 8000 --reload --env-file .env
```

Trong PowerShell, dùng `Copy-Item .env.example .env` thay cho lệnh `cp`.

Mở `http://127.0.0.1:8000/docs` để xem OpenAPI. `/health` trả trạng thái readiness; nếu model hoặc VRAM không khởi tạo được, health trả `503` và lỗi chi tiết được ghi ở terminal server.

Request tới `POST /query`:

```json
{
  "query": "Theo Luật 45/2019/QH14, Điều 2 Khoản 1, người lao động nào thuộc đối tượng áp dụng?",
  "top_k": 5,
  "mode": "hybrid",
  "stream": false
}
```

Response JSON:

```json
{
  "answer": "Theo Luật 45/2019/QH14, Điều 2 khoản 1, người lao động thuộc đối tượng áp dụng là ... [1]",
  "citations": {
    "1": {
      "doc_ref": "Luật 45/2019/QH14",
      "article": "2",
      "clause": "1",
      "chunk_id": "45_2019_QH14_c0001",
      "doc_hash": "<sha256>",
      "chunk_hash": "<sha256>",
      "validity_status": "Còn hiệu lực",
      "excerpt": "Điều 2. Đối tượng áp dụng ...",
      "score": 0.99
    }
  },
  "query_info": {
    "doc_ref": "Luật 45/2019/QH14",
    "article": "2",
    "clause": "1",
    "point": null,
    "detail_level": "clause",
    "clean_query": "người lao động nào thuộc đối tượng áp dụng?",
    "matched": true
  },
  "warnings": [],
  "latency_ms": 1200.0
}
```

`latency_ms` là thời gian pipeline parse/retrieve/rerank/generate, chưa tính thời gian truyền HTTP. Các lỗi được quy ước như sau: JSON sai cú pháp `400`; body hợp lệ nhưng sai schema (query rỗng, top_k ngoài 1–25, mode không hỗ trợ) `422`; service chưa sẵn sàng `503`; lỗi inference/model/VRAM `500`; request quá thời gian `504`. `stream: true` trả Server-Sent Events theo thứ tự `retrieval`, `answer`, `done`; `answer` chứa response đầy đủ theo schema trên.

Chạy smoke test với API đang hoạt động:

```bash
python -X utf8 scripts/test_api.py
```

Có thể kiểm tra thêm SSE bằng `python -X utf8 scripts/test_api.py --check-stream`. Script gọi health, ba query mẫu, kiểm tra response shape và xác nhận `model_load_count`/`loaded_at` giữ nguyên giữa các request.

## Web UI

FastAPI phục vụ `templates/index.html` tại `GET /`. Khi API sẵn sàng, mở `http://127.0.0.1:8000/`. Giao diện có khung hỏi đáp, chọn `top_k`, ba câu hỏi mẫu, trạng thái API, câu trả lời, latency/query parsing và panel nguồn. Bấm một câu hỏi mẫu để gửi ngay tới `POST /query`.

Trong UI thật, kiểm tra ký hiệu `[N]` ở câu trả lời tương ứng với thẻ `[N]` bên panel nguồn. Nếu API báo `missing_citations`, cảnh báo sẽ xuất hiện phía trên danh sách nguồn.

![Giao diện với câu trả lời và nguồn từ API thật](screenshots/ui-live-query.png)

Để xem bản mockup mà không nạp model hoặc gọi API, chạy server tĩnh từ thư mục gốc:

```bash
python3 -m http.server 8081 --directory templates
```

Mở `http://127.0.0.1:8081/index.html?mock=1`. Trang sẽ hiển thị câu trả lời và citation minh họa, có nhãn rõ đây là mockup; các thao tác trong chế độ này không gọi API.

![Bản mockup tĩnh](screenshots/ui-mockup.png)

Để kiểm tra lỗi API chưa bật, mở `http://127.0.0.1:8081/index.html` (không có `?mock=1`) rồi gửi một câu hỏi mẫu. UI cần giữ nguyên trang và báo không tìm thấy `/query` tại địa chỉ đang mở.

Để thử timeout trên API thật, đổi `API_REQUEST_TIMEOUT_SECONDS=180` thành `API_REQUEST_TIMEOUT_SECONDS=1` trong `.env`, dừng rồi khởi động lại Uvicorn và gửi một câu hỏi mẫu. UI cần báo yêu cầu quá thời gian. Khôi phục giá trị `180` sau khi kiểm tra và khởi động lại API.

## Parser và retrieval

`src/query_parser.py` nhận diện số hiệu văn bản như `Nghị định 118/2025/NĐ-CP`, `36/2015/QĐ-TTg`, cùng `Điều`, `Khoản` và `Điểm`. Nếu không nhận diện được tham chiếu, `clean_query` giữ nguyên câu hỏi và hybrid retrieval dùng query gốc.

`LegalRetriever` kết hợp BM25S và FAISS bằng Reciprocal Rank Fusion, sau đó chấm lại ứng viên bằng cross-encoder. Khi query có tham chiếu, hệ thống ưu tiên chunk khớp chính xác; nếu pool query đã làm sạch không có kết quả phù hợp, thử lại bằng query gốc. `top_k` mặc định là 5 và có thể đổi khi gọi `answer()` hoặc CLI.

Chạy retriever riêng để xem chunk, score và metadata:

```bash
python -m src.retriever --query "Theo Luật 45/2019/QH14, Điều 2 Khoản 1, người lao động nào thuộc đối tượng áp dụng?" --k 5
```

## Smoke test

Chạy đủ ba câu hỏi với embedding, reranker và LLM theo config:

```bash
python -X utf8 scripts/smoke_test_service.py
```

Script in JSON cho một câu có tham chiếu Điều/Khoản, một câu hỏi tự nhiên và một câu ngoài phạm vi. Nó kiểm tra cấu trúc response, latency và citation id không bị treo.

Hai chế độ tùy chọn:

```bash
# Chạy FAISS/BM25S/reranker thật; thay phần sinh câu trả lời bằng stub
python -X utf8 scripts/smoke_test_service.py --stub-generator

# Kiểm tra wiring, schema và citation với các thành phần stub; không nạp model retrieval
python -X utf8 scripts/smoke_test_service.py --offline-stubs
```

`missing_citations` rỗng xác nhận các citation id được model phát ra đều có trong map. `unused_citations` có thể khác rỗng khi service trả nhiều context hơn số nguồn được câu trả lời viện dẫn.

## Evaluation

Fixture [data/eval_sample_30.json](data/eval_sample_30.json) gồm 30 cặp QA chọn từ `RES.xlsx`: 15 câu có Điều/Khoản/Điểm được parser nhận diện và 15 câu tự nhiên không khớp parser. Mỗi câu giữ `ground_truth` cùng số hiệu văn bản tham chiếu để đo retrieval.

Chạy mặc định cả hai cấu hình và báo Recall/Hit tại K=3, 5, 10:

```bash
python -X utf8 scripts/eval_rag.py
```

`hybrid_query_parser` bật parser và ưu tiên tham chiếu chính xác; `hybrid_no_parser` giữ BM25S + FAISS/RRF + reranker nhưng bỏ ưu tiên tham chiếu. Có thể chạy một cấu hình hoặc đổi K:

```bash
python -X utf8 scripts/eval_rag.py --mode hybrid --k 5
python -X utf8 scripts/eval_rag.py --mode hybrid_no_parser --k 3 5 10
python -X utf8 scripts/eval_rag.py --mode both --k 5 --limit 2
```

Fixture 30 câu được lưu trong repo, nhưng evaluation thật vẫn cần dữ liệu/manifest/index ở máy local và các model trong `configs/config.yaml`; các file lớn này không được commit. Lần chạy đầu có thể cần tải model từ Hugging Face. Trên lượt đo RTX 3050 local này, trung bình khoảng 46,5 giây/câu/cấu hình; chạy đủ hai cấu hình mất xấp xỉ 47 phút cộng thời gian nạp model.

Khi truyền nhiều giá trị `--k`, service truy xuất/sinh một lần ở K lớn nhất; Recall@K và Hit@K được tính trên các prefix xếp hạng tương ứng. Citation grounding và latency đo trên lượt sinh ở K lớn nhất. `--limit` hữu ích để kiểm tra wiring, nhưng vẫn cần nạp model.

Script ghi `artifacts/eval_summary.json`, bảng Markdown tại `artifacts/eval_summary.md` và kết quả từng case tại `artifacts/eval_case_results.json`. Hai summary nhỏ được Git cho phép track; details cùng FAISS/BM25S index vẫn bị ignore. Metric `missing_citation_rate` là tỷ lệ marker `[N]` không có trong citation map. `stale_matching_leakage` là proxy trên nhãn status của citation được truy xuất; manifest thiếu ngày hiệu lực cho 133/16.439 văn bản nên metric này không xác nhận hiệu lực pháp lý tại một ngày cụ thể.

### Kết quả chạy local

Fixture có 30 câu, nhưng **0/30 expected document có trong corpus đang index**. Vì vậy Recall@K/Hit@K được ghi `N/A` thay vì 0%; hiện chưa có mẫu hợp lệ để kết luận retrieval quality. Cần đồng bộ phiên bản nguồn QA với kho văn bản rồi chạy lại mới có thể so sánh Recall/Hit.

| Cấu hình (K sinh câu trả lời = 10) | Câu có `[N]` | Marker `[N]` thiếu nguồn | Stale leakage proxy | Latency p50 / p95 | Peak RAM | Peak VRAM allocated / reserved |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid + query parser | 3/30 (10,0%) | 1/4 (25,0%) | 106/287 (36,9%) | 48.114 / 51.379 ms | 6.770 MiB | 4.375 / 4.560 MiB |
| Hybrid, không ưu tiên parser | 2/30 (6,7%) | 1/3 (33,3%) | 105/287 (36,6%) | 47.647 / 52.286 ms | 6.770 MiB | 4.375 / 4.560 MiB |

Các tỷ lệ citation và latency đo trên đủ 30 câu mỗi cấu hình. Peak RAM/VRAM là số đo ước lượng trên máy local; VRAM lấy từ bộ đếm allocator của PyTorch, không phải phép đo bộ nhớ vật lý riêng của GPU. Xem [artifacts/eval_summary.md](artifacts/eval_summary.md) để lấy bảng đầy đủ, và [docs/eval_notes.md](docs/eval_notes.md) để xem ba lỗi quan sát được cùng giới hạn metric.

## Cấu hình model và chỉ mục

Các đường dẫn, model và số ứng viên được cấu hình trong `configs/config.yaml`. Cấu hình hiện tại dùng:

| Thành phần | Giá trị |
|---|---|
| Embedding retrieval | `intfloat/multilingual-e5-base` |
| Cross-encoder reranker | `BAAI/bge-reranker-v2-m3` |
| LLM | `Qwen/Qwen2.5-3B-Instruct` |
| FAISS candidates / BM25S candidates | 25 / 25 |
| RRF constant | 60 |
| Rerank candidates | 25 |

Thư mục chỉ mục tên `artifacts/faiss_bge_m3/`, nhưng embedding được dùng để tạo index hiện tại là `intfloat/multilingual-e5-base`. Đổi embedding sang BGE-M3 cần tạo lại FAISS index tương thích trước khi chạy retrieval.

## Notebook và kết quả thực nghiệm

Notebook chạy từ thư mục `notebooks/`:

```bash
cd notebooks
python -m jupyterlab
```

| Notebook | Vai trò |
|---|---|
| `01_eda_and_preprocessing.ipynb` | Khảo sát, làm sạch và phân đoạn dữ liệu |
| `02_build_indices.ipynb` | Tạo chỉ mục vector và từ khóa |
| `03_experiments_ablation.ipynb` | So sánh Baseline, Hybrid và Full RAG trên 200 câu hỏi, seed 42 |
| `04_final_demo.ipynb` | Demo hỏi đáp trong notebook |

Kết quả đã lưu trong `results/metrics_comparison.csv`, chi tiết theo câu trong `results/*_details.csv` và phân tích lỗi trong `results/error_analysis.csv`.

| Cấu hình | Cosine Similarity | Jaccard Similarity | Token Overlap | BLEU-1 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,4732 | 0,1013 | 0,1080 | 0,0735 | 0,0902 |
| Hybrid | 0,6635 | 0,2133 | 0,1527 | 0,0655 | 0,1548 |
| Full RAG | 0,6802 | 0,2224 | 0,1640 | 0,0758 | 0,1622 |

Điểm là trung bình trên 200 câu hỏi và được làm tròn bốn chữ số thập phân. Các con số là kết quả thực nghiệm đã lưu trong repository; chạy lại notebook có thể tạo kết quả khác tùy model, phần cứng và dữ liệu đầu vào.

## Cấu trúc repository

```text
app.py          FastAPI entrypoint, phục vụ API và `templates/index.html`
configs/        Cấu hình đường dẫn, model và tham số retrieval
src/            Tiền xử lý, manifest, parser, retriever, generator và RAG service
scripts/        Smoke test cho service và HTTP API
templates/      Giao diện hỏi đáp
screenshots/    Ảnh demo dùng trong README
notebooks/      EDA, lập chỉ mục, ablation và demo
data/raw/       Dữ liệu gốc (không commit)
data/processed/ Parquet, manifest và thống kê sinh ra (không commit)
data/sample/    Vị trí cho dữ liệu mẫu nhỏ
artifacts/      FAISS/BM25S index (không commit)
results/        Bảng điểm và phân tích lỗi
figures/        Hình dùng trong báo cáo
report/         Báo cáo và tài liệu liên quan
```
