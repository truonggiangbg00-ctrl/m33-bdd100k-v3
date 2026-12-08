# Thư Mục Mask Học Viên (`data/student_masks/`)

Xem hồ sơ dữ liệu, kết quả EDA 10K và báo cáo đối chiếu đầy đủ 9 biểu đồ tại [../README.md](../README.md).

## Bộ dữ liệu đang sử dụng chính thức (`v6`)
- **Nhãn CVAT 1.1 (`1.245` mask, đủ `19/19` lớp)**: `student_masks/student_curated_v6_1250_cvat/`
- **Ảnh bổ sung (`165` ảnh = `150` Smart Copy-Paste + `15` cảnh tàu `100k/train`)**: `student_masks/v6_extra_images/`

## Định dạng hỗ trợ khi nạp bộ mask mới
1. **CVAT Segmentation Mask 1.1 `.zip`** (chứa `labelmap.txt` và `SegmentationClass/*.png`).
2. **Thư mục CVAT đã giải nén** (chứa `labelmap.txt` và `SegmentationClass/`).
3. **Thư mục PNG trực tiếp** (8-bit 1 kênh `0..18` & `255=IGNORE`, hoặc RGB theo bảng màu chuẩn Cityscapes/BDD100K).

## Lệnh kiểm toán QC nhanh
```powershell
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\audit_masks.py
```
