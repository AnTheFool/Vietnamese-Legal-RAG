# Ghi chú đánh giá RAG

Lượt chạy local dùng `data/eval_sample_30.json`, hai cấu hình `hybrid_query_parser` và `hybrid_no_parser`, cùng `top_k=10` khi sinh câu trả lời. Full result ở `artifacts/eval_summary.json` và theo từng case ở `artifacts/eval_case_results.json`.

## Ba lỗi quan sát được

1. **Expected document không có trong corpus — `qa01`.** Câu hỏi nêu Điều 30 Thông tư `29/2024/TT-NHNN`, nhưng số hiệu này không xuất hiện trong `legal_chunks.parquet`. Top kết quả lại là Chỉ thị `06/CT-TTg` và Văn bản hợp nhất `20/VBHN-NHNN`. Đây là thiếu coverage giữa QA và corpus; Recall/Hit không được tính cho case này. Cần đồng bộ nguồn QA/văn bản rồi build lại chỉ mục.

2. **Câu hỏi tự nhiên được trả lời bằng ngữ cảnh không khớp — `qa16`.** Câu hỏi hỏi lãi suất vay mua/thuê mua nhà ở xã hội, nhãn tham chiếu là Nghị định `100/2015/NĐ-CP`, nhưng số hiệu này không có trong corpus và top kết quả đều là Quyết định `338/QĐ-TTg`. Câu trả lời vẫn nhắc `100/2015/NĐ-CP` và `49/2021/NĐ-CP` mà không gắn citation. Cần kiểm tra coverage trước, và yêu cầu service từ chối trả lời khi context không chứa căn cứ tương ứng.

3. **Citation id không hợp lệ — `qa04`.** Câu trả lời phát `[15]`, trong khi request chỉ có citation map đến `[10]`; service ghi nhận `missing_citations=["15"]`. Marker này chiếm 1/4 marker được sinh ở cấu hình parser (25%) và 1/3 ở cấu hình no-parser (33%). Nên kiểm tra id sau generation và retry hoặc trả cảnh báo rõ khi marker không nằm trong map.

## Data integrity

Expected document coverage của fixture hiện là **0/30**. Vì vậy Recall@3/5/10 và Hit@3/5/10 phải là `N/A`; ghi 0% sẽ trộn lỗi thiếu nguồn vào điểm retrieval. Trên top-10 citations, status proxy phân loại 106/287 chunk là stale ở cấu hình parser (36,9%) và 105/287 ở cấu hình no-parser (36,6%). Manifest không thiếu trường status nhưng thiếu ngày hiệu lực ở 133/16.439 văn bản; nhãn `Không còn phù hợp`/`Hết hiệu lực` chỉ là dữ liệu nguồn, chưa phải kết luận pháp lý theo ngày truy vấn. Peak VRAM lấy từ allocator PyTorch; đây không phải phép đo physical VRAM và có thể khác số bộ nhớ riêng của GPU trên Windows.

## Giới hạn metric

Bài [All for law and law for all: Adaptive RAG Pipeline for Legal Research, arXiv:2508.13107v2](https://arxiv.org/abs/2508.13107v2) dùng nhiều tín hiệu đánh giá bổ sung nhau, gồm RAGAS, BERTScore-F1 và ROUGE-Recall, cùng điều chỉnh theo đặc thù truy vấn pháp luật.
ROUGE đo chồng lấp từ ngữ nên có thể chấm thấp một câu diễn đạt đúng bằng cách khác, hoặc chấm cao câu lặp từ nhưng thiếu căn cứ.
Answer Relevancy/độ tương đồng ngữ nghĩa cho biết câu có bám chủ đề hay không, nhưng không chứng minh nội dung được hỗ trợ bởi điều khoản đã truy xuất.
Vì vậy báo cáo ưu tiên citation grounding và faithfulness có thể kiểm tra lại trên context; các metric ngôn ngữ vẫn hữu ích như tín hiệu phụ.
Trong lượt chạy này, Recall/Hit là `N/A` do 0/30 nhãn văn bản có trong corpus; không suy diễn chất lượng retrieval từ fixture chưa có coverage.
