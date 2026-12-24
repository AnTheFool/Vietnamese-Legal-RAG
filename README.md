# Hệ thống hỏi–đáp pháp luật tiếng Việt với Hybrid RAG và xếp hạng lại

Hệ thống truy xuất các đoạn văn bản pháp luật liên quan đến câu hỏi, sau đó sử dụng Qwen2.5-3B-Instruct để sinh câu trả lời dựa trên các đoạn đã chọn. Kho dữ liệu thực nghiệm gồm **16.439 văn bản**. Báo cáo so sánh ba cấu hình Baseline, Hybrid và Full RAG trên cùng **200 câu hỏi** lấy từ 2.745 cặp hỏi–đáp hợp lệ của tập RES.

| Mục đích | Notebook cần chạy |
|---|---|
| Hỏi thử từ dữ liệu gốc | 01 → 02 → 04 |
| Hỏi thử khi đã có dữ liệu phân đoạn và hai chỉ mục tương ứng | 04 |
| Tái lập Bảng 1 từ dữ liệu gốc | 01 → 02 → 03 |

## 1. Chuẩn bị môi trường và dữ liệu

Các notebook sử dụng Python **3.12.10**. Thực nghiệm trong báo cáo sử dụng GPU NVIDIA GeForce RTX 3050 Laptop với 4 GB VRAM. Trong notebook demo, mô hình sinh được nạp ở chế độ 4-bit trên GPU, còn bộ truy xuất và bộ xếp hạng lại chạy trên CPU. Lần chạy đầu cần kết nối Internet để tải các mô hình từ Hugging Face.

Từ thư mục gốc của dự án, dùng môi trường Python đã cài PyTorch hỗ trợ CUDA. Nếu gói nộp có tệp phụ thuộc, cài các thư viện bằng lệnh sau:

```bash
python -m pip install -r requirements.txt
```

Nếu chỉ có bản mã nguồn rút gọn, có thể cài các gói được sử dụng trong mã nguồn và notebook bằng lệnh dưới đây. Lệnh này liệt kê các phụ thuộc theo tên gói. Để tái lập đúng phiên bản thư viện của lượt chạy báo cáo, ưu tiên dùng tệp phụ thuộc xuất từ môi trường thực nghiệm.

```bash
python -m pip install jupyterlab ipykernel pyyaml numpy pandas openpyxl pyarrow matplotlib seaborn tqdm scikit-learn langchain-text-splitters langchain-community langchain-huggingface faiss-cpu bm25s sentence-transformers transformers accelerate bitsandbytes
```

Kiểm tra CUDA trong môi trường sẽ dùng làm kernel cho notebook. Giá trị mong đợi cho cấu hình thực nghiệm là `True`.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Đặt các đầu vào theo bảng dưới đây. Các tệp luật cần nằm trực tiếp trong `export_1/` vì bộ tiền xử lý đọc các tệp khớp với mẫu `*.txt` tại thư mục này. [Tải dữ liệu từ thư mục Google Drive của đề bài](https://drive.google.com/drive/u/0/folders/1gSX8w91c6Fu5Gsj5TimXoR8njeF8XFZu).

| Đường dẫn tính từ thư mục gốc | Nội dung |
|---|---|
| `data/raw/export_1/` | Các tệp văn bản pháp luật định dạng `.txt` |
| `data/raw/RES.xlsx` | Câu hỏi và đáp án tham chiếu dùng cho EDA và đánh giá |

## 2. Chạy thử hệ thống

Khởi động JupyterLab từ thư mục `notebooks/` để các đường dẫn tương đối như `../configs/config.yaml` được giải quyết đúng.

```bash
cd notebooks
python -m jupyterlab
```

1. Chạy **`01_eda_and_preprocessing.ipynb`** để làm sạch văn bản, phân đoạn và khảo sát dữ liệu. Hai đầu ra chính là `data/processed/documents_metadata.parquet` và `data/processed/legal_chunks.parquet`.
2. Chạy **`02_build_indices.ipynb`** để lập chỉ mục trên các đoạn vừa tạo. Theo cấu hình mặc định, chỉ mục FAISS được lưu tại `artifacts/faiss_bge_m3/` và chỉ mục từ khóa tại `artifacts/bm25_index/`. Mô hình nhúng thực tế của chỉ mục FAISS là `intfloat/multilingual-e5-base`.
3. Mở **`04_final_demo.ipynb`**, chạy cell khởi tạo rồi chạy các câu hỏi mẫu. Nếu đã có `legal_chunks.parquet` và cả hai chỉ mục được tạo từ cùng tập đoạn, có thể bắt đầu ngay ở bước này. Nên tắt kernel của notebook trước khi chuyển sang demo để giải phóng bộ nhớ GPU.

Để thử một câu hỏi khác, gọi hàm sau trong một cell mới của notebook 04:

```python
ask_legal_bot(
    "Thời hạn nộp hồ sơ đề nghị Tổng cục Bưu điện "
    "khen thưởng thành tích đột xuất là bao lâu?"
)
```

Đầu ra gồm câu trả lời và ba trích đoạn được liệt kê theo số thứ tự, kèm số hiệu văn bản, lĩnh vực, tình trạng hiệu lực và điểm xếp hạng. Trong ví dụ này, có thể đối chiếu văn bản được truy xuất với **Thông tư 01/1999/TCBĐ-TT**. Nhãn hiệu lực phản ánh thông tin ghi nhận trong kho dữ liệu.

## 3. Tái lập kết quả thực nghiệm

Sau khi hoàn thành notebook 01 và 02, chạy **`03_experiments_ablation.ipynb`** theo thứ tự các cell. Notebook lấy mẫu 200 cặp hỏi–đáp với `random_seed = 42` và sử dụng cùng mẫu cho ba cấu hình. Ở lần chạy đầu, notebook tạo thêm chỉ mục riêng cho Baseline tại `artifacts/faiss_baseline/`. Chạy đến hết phần sinh **từng câu** và phần tổng hợp cuối notebook để thu được bảng điểm dùng trong báo cáo.

| Cấu hình | Cosine Similarity | Jaccard Similarity | Token Overlap | BLEU-1 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,4732 | 0,1013 | 0,1080 | 0,0735 | 0,0902 |
| Hybrid | 0,6635 | 0,2133 | 0,1527 | 0,0655 | 0,1548 |
| Full RAG | 0,6802 | 0,2224 | 0,1640 | 0,0758 | 0,1622 |

Mỗi giá trị là điểm trung bình trên 200 câu hỏi, làm tròn đến bốn chữ số thập phân. Đối chiếu điểm tổng hợp tại `results/metrics_comparison.csv`, dự đoán theo từng câu tại `results/*_details.csv` và các trường hợp dùng trong phân tích lỗi tại `results/error_analysis.csv`.

## 4. Phương pháp

- **Phân đoạn văn bản.** Bộ tiền xử lý tách nội dung chính khỏi các khối phụ trợ cuối tệp và ưu tiên chia tại các dấu hiệu cấu trúc như phần, chương, mục và điều. Nội dung mỗi đoạn dài tối đa 1.000 ký tự trước khi gắn tiêu đề, với độ chồng lấp cấu hình là 150 ký tự. Các đoạn ngắn hơn 80 ký tự được loại. Tiêu đề bổ sung loại và số hiệu văn bản, lĩnh vực, trích yếu và tình trạng hiệu lực khi có dữ liệu.
- **Truy xuất lai.** FAISS tìm theo vector do `intfloat/multilingual-e5-base` mã hóa, còn BM25S tìm theo từ khóa. Mỗi nhánh trả 25 đoạn. Reciprocal Rank Fusion hợp nhất hai danh sách với `k = 60` và giữ 25 ứng viên.
- **Chọn ngữ cảnh.** Hybrid lấy trực tiếp ba đoạn đầu sau hợp hạng. Full RAG dùng cross-encoder `BAAI/bge-reranker-v2-m3` chấm lại 25 ứng viên, chọn ba đoạn tốt nhất rồi đưa vào ngữ cảnh theo thứ tự hạng 1–3–2.
- **Sinh câu trả lời.** Cả Hybrid và Full RAG dùng `Qwen/Qwen2.5-3B-Instruct`. Chỉ dẫn yêu cầu mô hình trả lời dựa trên các trích đoạn và giữ đúng thuật ngữ, số hiệu văn bản, điều khoản khi viện dẫn. Trong lượt đánh giá từng câu, đầu vào được giới hạn ở 2.048 token và đầu ra ở 150 token.

## 5. Tra cứu tệp trong dự án

| Đường dẫn | Vai trò |
|---|---|
| `configs/config.yaml` | Đường dẫn dữ liệu, tên mô hình và các tham số chính |
| `src/data_parser.py`, `src/indexer.py` | Làm sạch, phân đoạn và xây dựng chỉ mục |
| `src/retriever.py`, `src/reranker.py` | Truy xuất lai, hợp hạng và sắp xếp ngữ cảnh |
| `src/generator.py`, `src/evaluator.py` | Sinh câu trả lời và tính các chỉ số đánh giá |
| `notebooks/` | Bốn notebook để tiền xử lý, lập chỉ mục, đánh giá và chạy demo |
| `data/processed/`, `artifacts/` | Dữ liệu dẫn xuất và các chỉ mục được tạo khi chạy notebook |
| `results/`, `figures/` | Bảng kết quả, dự đoán theo từng câu và biểu đồ dùng trong báo cáo |
