# M33 · BDD100K Semantic Segmentation (v3 Clean Rebuild)

Dự án làm lại hoàn chỉnh từ đầu theo quy trình 8 giai đoạn chuẩn module hóa cho đề tài **M33 — Fine-tune Semantic Segmentation (19 lớp giao thông) trên BDD100K 10K (`sem_seg`)**, tối ưu trên **NVIDIA GeForce RTX 3060 (12 GB VRAM · Ampere `bfloat16`)**, tuân thủ tuyệt đối chống rò rỉ dữ liệu 3 lớp (**`0` Image ID · `0` SHA-256 · `0` Video Clip ID**).

## Thành tích chốt cuối (Full `998` ảnh BDD100K 10K Val khóa · `0%` dùng nhãn GT BDD100K)

| Giai đoạn / Mô hình | Tham số | Độ phân giải | mIoU 19 lớp | Δ vs Base | mIoU 18 lớp | FW-IoU | Pixel Acc | BF1 @4px | Canon 798 |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Baseline (`SegFormer-B5` 0-shot)** | `84,6M` | `704×1280` | `56,16%` | — | `59,18%` | `85,02%` | `91,44%` | `50,51%` | `56,67%` |
| **V1 · `Pilot-869` (Mask HV `v6` cắt)** · TTA | `84,6M` | `704×1280` | `64,54%` | `+8,38 đpt` | `68,12%` | `88,91%` | `93,81%` | `59,97%` | `64,94%` |
| **V1 · `Control-869` (GT BDD100K gốc)** · TTA | `84,6M` | `704×1280` | `65,36%` | `+9,20 đpt` | `68,94%` | `89,09%` | `93,94%` | `61,06%` | `65,51%` |
| **V1 · `SegFormer-B5 HD (Pilot-1245 Full v6)`** · TTA | `84,6M` | `704×1280` | `65,66%` | `+9,51 đpt` | `68,99%` | `89,08%` | `93,92%` | `61,83%` | `66,03%` |
| **V2 · `ConvNeXt-Large UPerNet HD`** · TTA | `234,9M` | `640×1152` | `65,19%` | `+9,03 đpt` | `68,68%` | `89,35%` | `94,07%` | `60,37%` | `65,63%` |
| **V2 · `DINOv2-Large UPerNet Native-HD`** · TTA | `338,7M` | `700×1260` | `66,32%` | `+10,17 đpt` | `69,92%` | `89,72%` | `94,30%` | `62,26%` | `66,98%` |
| **V2 · 🏆 `Tri-Arch 658M Ensemble` · Single** | **`658,2M`** | **`704×1280`** | **`66,93%`** | **`+10,77 đpt`** | **`70,53%`** | **`89,79%`** | **`94,35%`** | **`62,97%`** | **`67,54%`** |
| **V2 · 🏆 `Tri-Arch 658M Ensemble` + Adaptive MS-TTA** | **`658,2M`** | **`704×1280`** | **`67,79%`** | **`+11,64 đpt`** | **`71,15%`** | **`89,96%`** | **`94,46%`** | **`64,43%`** | **`68,42%`** |

![So sánh IoU 19 lớp & Điều kiện Vòng 2](reports/studies/round2-tri-arch-658m/per_class_comparison.png)

## Tài liệu chi tiết theo giai đoạn
- **Giai đoạn 0–2 (Dữ liệu, EDA 10K, Đối chiếu `v6` 1.245 ảnh & 9 biểu đồ)**: [data/README.md](data/README.md)
- **Giai đoạn 3–7 (Lựa chọn mô hình, Kỳ vọng & Lộ trình `SegFormer-B5` 4 nhánh × 2 pha HD)**: [m33/models/README.md](m33/models/README.md)
- **Báo cáo đánh giá Vòng 1 & Quyết định chốt nhánh `Pilot-1245`**: [reports/studies/segformer-b5-v3/ROUND1_EVALUATION_REPORT.md](reports/studies/segformer-b5-v3/ROUND1_EVALUATION_REPORT.md)
- **Báo cáo tổng kết Vòng 2 & Toàn dự án (`Tri-Arch 658M Native-HD Ensemble`)**: [reports/studies/round2-tri-arch-658m/ROUND2_FINAL_REPORT.md](reports/studies/round2-tri-arch-658m/ROUND2_FINAL_REPORT.md)

## Cấu trúc thư mục chính
- `m33/`: Mã nguồn module hóa (`core/`, `data/`, `models/`, `training/`, `evaluation/`, `inference/`, `ui/`).
- `configs/`: Cấu hình huấn luyện 2 pha Vòng 1 (`512×896 → 704×1280`) & Vòng 2 (`DINOv2-Large`, `ConvNeXt-Large`).
- `scripts/`: CLI đầy đủ từ EDA, khóa split, chấm Baseline, huấn luyện Vòng 1 & Vòng 2, suy luận ảnh/video, xuất ONNX đến khởi chạy GUI.
- `portable_app/`: Đóng gói ứng dụng Desktop Windows `.exe` chạy thuần ONNXRuntime (không cần cài Python/PyTorch/GPU trên máy người test).
- `tests/`: Bộ kiểm thử tự động **26/26 unit tests PASS** phủ trọn Giai đoạn 0–8.
- `reports/`: Toàn bộ kết quả EDA, đối chiếu `v6`, Baseline, báo cáo Vòng 1–2, biểu đồ, ma trận nhầm lẫn `19×19` và ảnh đối chiếu trực quan.

> **Lưu ý dữ liệu & trọng số lớn**: Thư mục ảnh gốc `data/bdd100k/`, các tệp trọng số `.safetensors`/`.onnx` (>100 MB) và gói `.exe`/`.zip` được loại khỏi Git theo giới hạn của GitHub (xem `.gitignore`). Đặt bộ BDD100K 10K vào `data/bdd100k/` trước khi tái huấn luyện.

## Lệnh chạy nhanh (hoặc VS Code **Terminal → Run Task…**)
```powershell
# 0. Chạy toàn bộ 26 Unit Tests (Giai đoạn 0–8)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -p "test_*.py" -v

# 1. Chạy EDA 10K + đối chiếu bộ student_curated_v6_1250_cvat
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_eda.py

# 2. Chấm Zero-Shot Baseline SegFormer-B5 trên Full 998 Val (+ Canonical 798)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_baseline.py

# 3. Vòng 1 · 4 nhánh đối chứng SegFormer-B5 (2 pha 512x896 -> 704x1280 bf16 + Adaptive MS-TTA)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_experiment.py --study segformer-b5-v3 --eval-tta

# 4. Vòng 2 · DINOv2-Large + ConvNeXt-Large + Tri-Arch 658M Native-HD Ensemble (trên nhánh thắng pilot_1245)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_round2.py --study round2-tri-arch-658m --branch pilot_1245 --eval-tta

# 5. Mở ứng dụng Desktop M33 v3 SegVision Studio (Ảnh, Video Temporal EMA, Báo cáo, Xuất ONNX)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B scripts\launch_demo.py

# 6. CLI Suy luận ảnh đơn / thư mục ảnh / video MP4
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B scripts\predict.py --input data\bdd100k\images\10k\val\7d128593-0ccfea4c.jpg --model tri_arch_658m --compare-baseline --output outputs\demo

# 7. Xuất ONNX & đóng gói Portable Windows .exe (M33_SegVision_v3_Demo_Portable.zip)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B scripts\export_onnx.py
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B portable_app\build_portable_app.py
```
