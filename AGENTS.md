# AGENTS.md · M33 BDD100K Semantic Segmentation v3

## Nguyên tắc bất biến
1. **Không sửa thư mục cũ** `D:\VisualCode\m33-bdd100k-segmentation` (chỉ đọc dữ liệu `data/bdd100k` và `data/metadata/val10k_tags.csv`).
2. **Không push lên GitHub** khi chưa có yêu cầu rõ ràng.
3. **Chống rò rỉ dữ liệu 3 lớp (`verify_zero_leakage`)**: luôn kiểm tra không trùng `Image ID`, `image_sha256` và `clip_id` (`id.split('-')[0]`) giữa `train` và `eval`.
4. **Không gian nhãn chuẩn**: `0..18` theo Cityscapes/BDD100K (`m33/core/labels.py`) và `255 = IGNORE`. Luôn dùng `normalize_image_id()` cho mask `_train_id.png`.
5. **Tương thích `D:\VisualCode\.venv`**: Python 3.10, PyTorch `2.5.1+cu121` (RTX 3060 12 GB), `transformers 4.57.6`, `safetensors 0.8.0`. Không gọi `cv2.imshow()`.
6. **Không nhảy sang GĐ 3+ (chọn mô hình / train)** trước khi người dùng duyệt kết quả GĐ 0–2 và chốt mô hình.
