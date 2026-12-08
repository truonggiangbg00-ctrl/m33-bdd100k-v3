# BẢNG PHÂN CÔNG NHIỆM VỤ NHÓM — DỰ ÁN M33 BDD100K v3

- **Đề tài**: Phân vùng ngữ nghĩa 19 lớp ảnh giao thông trên tập dữ liệu **BDD100K 10K** (*Semantic Segmentation — Data-Centric & Multi-Architecture Native-HD Ensemble*)
- **Kho mã nguồn**: `https://github.com/truonggiangbg00-ctrl/m33-bdd100k-v3`
- **Nguyên tắc phân công**: Mỗi thành viên phụ trách trọn gói một mảng kỹ thuật (**20% khối lượng**) theo nguyên tắc **"Ai làm phần nào — Tự viết báo cáo, tài liệu và thuyết trình phần đó"**.
- **Kết quả đạt được**: **67,79% mIoU (19 lớp)** · **71,15% mIoU (18 lớp)** · **89,96% FW-IoU** · **94,46% Pixel Accuracy** · **64,43% Boundary F1 (@4 px)** · **0% rò rỉ tập Val** · **27/27 Unit Test PASS** · Hoàn thiện **Desktop Studio & Portable Windows `.exe`**.

---

## 1. Bảng tổng hợp phân công 5 thành viên

| STT | Họ và tên | MSSV | Mảng kỹ thuật phụ trách | Phần báo cáo đảm nhận | Tỷ trọng |
| :-: | :--- | :---: | :--- | :--- | :-: |
| 1 | **Nguyễn Trường Giang** | `2A202603073` | **Huấn luyện Mô hình & Kiến trúc** *(Vòng 1 & Vòng 2 Tri-Arch 658M)* | Chương Kiến trúc, Chiến lược huấn luyện, Tối ưu phần cứng & Ensemble | **20%** |
| 2 | **Nguyễn Ngọc Đồng** | `2A202603291` | **Kỹ thuật Dữ liệu & Kiểm định Nhãn** *(EDA 10K, Mask v6, Zero-Leakage)* | Chương Dữ liệu BDD100K, EDA, Kiểm định nhãn v6 & Chống rò rỉ 3 lớp | **20%** |
| 3 | **Hà Khánh** | `2A202603221` | **Đánh giá Định lượng, Phân tích Lỗi & Kiểm thử Hệ thống** *(Metrics, Biểu đồ, Unit Tests)* | Chương Phương pháp đánh giá, Kết quả thực nghiệm R1/R2 & Phân tích lỗi | **20%** |
| 4 | **Lê Tuấn Khôi** | `2A202603024` | **Hệ thống Suy luận, Video EMA, Bộ lọc Ẩn mũi xe & CLI** | Chương Pipeline suy luận, Làm mượt Video EMA, Auto Ego-Hood & CLI | **20%** |
| 5 | **Nguyễn Viết Quang** | `2A202603056` | **Ứng dụng Desktop Studio, Chuyển đổi ONNX & Đóng gói Portable `.exe`** | Chương Thiết kế Giao diện, Tối ưu ONNX, Đóng gói `.exe` & Hướng dẫn Demo | **20%** |

---

## 2. Chi tiết nhiệm vụ & phần báo cáo từng thành viên

### 2.1. Nguyễn Trường Giang — `2A202603073` *(Huấn luyện Mô hình & Kiến trúc — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Nghiên cứu, lựa chọn và tích hợp 3 họ kiến trúc bổ trợ lẫn nhau: **SegFormer-B5 (84,6M)**, **DINOv2-Large UPerNet (340,7M)** và **ConvNeXt-Large UPerNet (232,7M)**.
  2. Xây dựng bộ tải mô hình hợp nhất kèm kỹ thuật **Custom Gradient Checkpointing (`use_reentrant=False`)** tối ưu cho GPU **RTX 3060 12 GB (`bfloat16`)**, giảm đỉnh VRAM xuống `6,1–7,6 GB` và tăng tốc huấn luyện UPerNet lên `11,2×`.
  3. Cài đặt vòng lặp huấn luyện chuẩn: **Composite Loss** (Focal-CE + OHEM + Dice + Lovász-Softmax + Boundary Ignore Band), **Model EMA**, **AdamW 4 nhóm tham số** (Layer-wise LR Decay, không weight decay cho bias/norm), Cosine Annealing Warmup & Early Stopping.
  4. Thực thi huấn luyện toàn bộ **Vòng 1** (4 nhánh đối chứng × 2 pha `512×896 → 704×1280`: `Baseline`, `Pilot-869`, `Control-869`, `Pilot-1245`) và **Vòng 2** (`DINOv2-Large`, `ConvNeXt-Large`).
  5. Triển khai **Adaptive Multi-Scale TTA** và tối ưu trọng số **Tri-Arch 658M Ensemble** trên tập `dev` (`0,40 SegFormer-B5 + 0,50 DINOv2-Large + 0,10 ConvNeXt-Large`, đạt **67,79% mIoU**).
- **Nhiệm vụ viết báo cáo**:
  - Viết tài liệu lựa chọn mô hình & lộ trình huấn luyện (`m33/models/README.md`).
  - Viết chương **Thiết kế Kiến trúc & Quy trình Huấn luyện** trong báo cáo đề tài: lý do chọn 3 kiến trúc, thiết kế hàm mất mát, cấu hình siêu tham số 2 pha Native-HD, các lỗi VRAM/BatchNorm đã khắc phục, đường cong hội tụ Loss/Dev mIoU và cách tối ưu trọng số Ensemble không rò rỉ Val.
- **Tệp mã nguồn & tài liệu phụ trách**:
  - `m33/models/loader.py`, `m33/models/tta.py`, `m33/models/README.md`
  - `m33/training/trainer.py`, `m33/training/losses.py`, `m33/training/ema.py`
  - `configs/*.json`, `scripts/run_baseline.py`, `scripts/run_experiment.py`, `scripts/run_round2.py`

---

### 2.2. Nguyễn Ngọc Đồng — `2A202603291` *(Kỹ thuật Dữ liệu & Kiểm định Nhãn — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Khám phá dữ liệu (**EDA 10K**) toàn diện trên `7.000` ảnh train và `1.000` ảnh val BDD100K (phân bố 19 lớp mất cân bằng, biên độ độ sáng, tỷ lệ nhãn `IGNORE = 255`).
  2. Gắn thẻ phân tầng điều kiện cho tập Val (`day`, `night`, `rainy`, `snowy`, `other`, `surface` tại `data/metadata/val10k_tags.csv`).
  3. Xây dựng công cụ nhập nhãn CVAT (`student_curated_v6_1250_cvat`), chuẩn hóa ID lớp `0..18` / `255` và kiểm định chất lượng đối chiếu `869` mask học viên với nhãn thật BDD100K (`92,32%` PixAcc, `94,8%` trung vị khớp GT, `63,33%` Boundary F1).
  4. Triển khai khóa chống rò rỉ dữ liệu **3 lớp (`Zero-Leakage`)**: `0` trùng Image ID, `0` trùng SHA-256, `0` trùng Video Clip ID — chốt cứng tập `data/splits/bdd10k_val_locked.json` (`200 dev + 798 eval = 998` ảnh).
  5. Xây dựng `Dataset` PyTorch, bộ **Augmentations** (Multi-scale Random Crop, Photometric Jitter, **Rare-Class Copy-Paste** cho các lớp hiếm) và bộ lọc tuyển chọn `200` ảnh ứng viên gán nhãn mới.
- **Nhiệm vụ viết báo cáo**:
  - Viết tài liệu mô tả dữ liệu (`data/README.md`) và báo cáo EDA (`reports/eda/eda_report.md`).
  - Viết chương **Dữ liệu, Kiểm định Nhãn & Chống Rò rỉ** trong báo cáo đề tài: đặc trưng BDD100K 10K, nguồn gốc và độ chính xác bộ nhãn học viên v6 (`1.245` ảnh), bằng chứng `0%` rò rỉ Val và chiến lược tăng cường dữ liệu cho lớp hiếm.
- **Tệp mã nguồn & tài liệu phụ trách**:
  - `m33/data/dataset.py`, `m33/data/eda.py`, `m33/data/importer.py`, `m33/data/splits.py`, `m33/data/student_comparison.py`, `m33/data/tags.py`, `m33/data/augmentations.py`, `m33/core/labels.py`
  - `scripts/run_eda.py`, `scripts/build_locked_split.py`, `scripts/audit_masks.py`, `scripts/select_annotation_candidates.py`
  - `data/README.md`, `data/splits/`, `data/metadata/`, `reports/eda/`

---

### 2.3. Hà Khánh — `2A202603221` *(Đánh giá Định lượng, Phân tích Lỗi & Kiểm thử Hệ thống — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Cài đặt bộ chỉ số đánh giá chuẩn học thuật: **mIoU 19 lớp**, **mIoU 18 lớp (loại `train`)**, **FW-IoU**, **Pixel Accuracy**, **Boundary F1 (`@4 px`)** và **Ma trận nhầm lẫn `19×19`** bỏ qua đúng `IGNORE = 255`.
  2. Xây dựng mô-đun xuất biểu đồ tự động (`reporting.py`): biểu đồ so sánh IoU 19 lớp & 5 điều kiện ánh sáng/thời tiết, đường cong huấn luyện, ma trận nhầm lẫn chuẩn hóa và ảnh đối chiếu đa mô hình.
  3. Phân tích sâu kết quả thực nghiệm **Vòng 1** (`Pilot-1245` vượt `Control-869` trên `Canonical 798` và `BF1`) và **Vòng 2** (`Tri-Arch 658M`: `67,79%` mIoU, `+11,64 đpt` vs Baseline), mổ xẻ các nhóm lỗi chính (lớp hiếm `train`/`motorcycle`/`wall`, bối cảnh đêm/mưa và nguyên nhân vùng mũi xe `IGNORE = 255`).
  4. Xây dựng và chạy bộ kiểm thử tự động lõi cho các giai đoạn 0–6 (**22 unit tests** trong `test_stage0_2.py`, `test_stage3_6.py`, `test_round2.py`) bảo đảm tính tái lập (`seed`, `config`, zero-leakage, metrics).
- **Nhiệm vụ viết báo cáo**:
  - Viết phần **Phương pháp Đánh giá, Kết quả Thực nghiệm & Phân tích Lỗi** trong báo cáo Vòng 1 (`ROUND1_EVALUATION_REPORT.md`), báo cáo Vòng 2 (`ROUND2_FINAL_REPORT.md`) và báo cáo tổng hợp đề tài (bảng chỉ số, biểu đồ, phân tích ưu/nhược điểm và đề xuất hướng cải tiến).
- **Tệp mã nguồn & tài liệu phụ trách**:
  - `m33/evaluation/metrics.py`, `m33/evaluation/reporting.py`, `m33/core/config.py`, `m33/core/seed.py`
  - `tests/test_stage0_2.py`, `tests/test_stage3_6.py`, `tests/test_round2.py`
  - `reports/studies/segformer-b5-v3/`, `reports/studies/round2-tri-arch-658m/`

---

### 2.4. Lê Tuấn Khôi — `2A202603024` *(Hệ thống Suy luận, Video EMA, Bộ lọc Ẩn mũi xe & CLI — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Xây dựng `InferenceEngine` thống nhất cho 5 cấu hình mô hình (hỗ trợ `single / flip / ms / adaptive_ms`, cache mô hình, đo độ trễ ms/FPS/VRAM) và bộ kết xuất hình ảnh đối chiếu (`Overlay`, `Mask màu 19 lớp`, `Lỗi GT`, `Khác biệt A→B`, `Comparison Panel`).
  2. Xây dựng pipeline xử lý **Video & Webcam thời gian thực** với bộ lọc chống nhấp nháy **Temporal EMA Smoothing** (`P_t^smooth = (1 - α)P_t + αP_{t-1}^smooth`), tích hợp phát hiện chuyển cảnh tự động reset EMA không bị bóng ma và trình ghi MP4 đa codec + HUD.
  3. Thiết kế bộ lọc hậu xử lý **Ẩn mũi xe/táp-lô (`Ego-Vehicle Hood Filter`: `Tắt | Tự động | Cắt đáy %`)** thuần NumPy/OpenCV (~2 ms/khung) dựa trên chuẩn hóa độ sáng + Sobel-Y + truy vết parabol (DP) và ổn định theo thời gian (`EgoHoodTemporalTracker`).
  4. Hoàn thiện công cụ dòng lệnh **CLI** (`scripts/predict.py`) xử lý ảnh đơn, thư mục ảnh, video MP4 kèm cờ `--compare-baseline` và `--ego-hood`, cùng bộ kiểm thử giai đoạn suy luận/video/ego-hood (`tests/test_stage8.py`).
- **Nhiệm vụ viết báo cáo**:
  - Viết chương **Hệ thống Suy luận, Xử lý Video Thời gian thực & Bộ lọc Hậu xử lý** trong báo cáo đề tài: sơ đồ luồng suy luận, nguyên lý toán học Temporal EMA & xử lý chuyển cảnh, giải pháp khắc phục lỗi vùng mũi xe/táp-lô kèm ảnh minh họa trước–sau, benchmark FPS và hướng dẫn dùng CLI.
- **Tệp mã nguồn & tài liệu phụ trách**:
  - `m33/inference/engine.py`, `m33/inference/video.py`
  - `m33/core/ego_filter.py`, `m33/core/bootstrap.py`
  - `scripts/predict.py`, `tests/test_stage8.py`

---

### 2.5. Nguyễn Viết Quang — `2A202603056` *(Ứng dụng Desktop Studio, Chuyển đổi ONNX & Đóng gói `.exe` — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Thiết kế & lập trình ứng dụng **M33 v3 SegVision Studio** (CustomTkinter) với 4 tab chức năng (*Soi ảnh & Đối chiếu*, *Video & Webcam EMA*, *Báo cáo Vòng 1–2 & EDA*, *Cài đặt & Mô hình*), chế độ Sáng/Tối, xử lý đa luồng an toàn (`thread-safe`) và tối ưu bố cục giao diện không bị tràn/cắt nút.
  2. Xây dựng quy trình chuyển đổi mô hình sang chuẩn **ONNX (Opset 17)** và kiểm định tương đương trên `onnxruntime` (xác nhận **100,0% argmax parity** với PyTorch, sai số logit `≤ 5e-5`).
  3. Phát triển phiên bản **Portable ONNX App** (`portable_app/`) loại bỏ hoàn toàn phụ thuộc PyTorch/CUDA để chạy độc lập trên mọi máy Windows phổ thông, tích hợp sẵn 2 mô hình ONNX, 20 ảnh mẫu Val kèm GT, video mẫu và bộ lọc Ẩn mũi xe.
  4. Viết kịch bản đóng gói **PyInstaller** (`build_portable_app.py`), chạy kiểm thử tự động trực tiếp trên tệp `.exe` (`--smoke-test`) và đóng gói bản gửi test `M33_SegVision_v3_Demo_Portable.zip`.
- **Nhiệm vụ viết báo cáo**:
  - Viết chương **Ứng dụng Demo, Tối ưu Triển khai ONNX & Đóng gói Sản phẩm** trong báo cáo đề tài: kiến trúc giao diện 4 tab (kèm ảnh chụp màn hình sử dụng thực tế), kết quả kiểm định độ chính xác ONNX vs PyTorch, kiến trúc Zero-PyTorch Portable `.exe`, soạn `README.md` (mục cài đặt & vận hành) và `HUONG_DAN_TEST_DEMO.txt`.
- **Tệp mã nguồn & tài liệu phụ trách**:
  - `m33/ui/app.py`, `m33/ui/inspect_page.py`, `m33/ui/video_page.py`, `m33/ui/analytics_page.py`, `m33/ui/settings_page.py`, `m33/ui/theme.py`
  - `m33/inference/onnx_export.py`, `scripts/export_onnx.py`, `scripts/launch_demo.py`
  - `portable_app/onnx_runtime_core.py`, `portable_app/demo_lite_main.py`, `portable_app/build_portable_app.py`
  - `README.md` *(phần cài đặt & sử dụng)*, `HUONG_DAN_TEST_DEMO.txt`

---

## 3. Phân chia cấu trúc Báo cáo cuối kỳ (Ai làm phần nào — Viết phần đó)

| Chương báo cáo | Nội dung chính | Người phụ trách viết |
| :--- | :--- | :--- |
| **Chương 1 · Tổng quan & Mục tiêu bài toán** | Bối cảnh bài toán Semantic Segmentation 19 lớp, mục tiêu dự án & kiến trúc tổng thể hệ thống | Cả nhóm đóng góp ý chính *(Nguyễn Trường Giang & Hà Khánh ghép hoàn thiện)* |
| **Chương 2 · Dữ liệu, EDA & Kiểm định nhãn v6** | Thống kê BDD100K 10K, đối chiếu bộ nhãn học viên CVAT v6, khóa Zero-Leakage 3 lớp, Copy-Paste Augmentation | **Nguyễn Ngọc Đồng** |
| **Chương 3 · Thiết kế Kiến trúc & Huấn luyện mô hình** | SegFormer-B5, DINOv2-Large, ConvNeXt-Large, Composite Loss, Gradient Checkpointing, quy trình Vòng 1–2 & Ensemble | **Nguyễn Trường Giang** |
| **Chương 4 · Đánh giá Định lượng & Phân tích lỗi** | Bộ chỉ số mIoU/FW-IoU/PixAcc/BF1, bảng so sánh Vòng 1–2, phân tầng Ngày/Đêm/Mưa/Tuyết, ma trận nhầm lẫn & phân tích lỗi | **Hà Khánh** |
| **Chương 5 · Hệ thống Suy luận, Video EMA & Lọc mũi xe** | InferenceEngine, làm mượt Temporal EMA + reset chuyển cảnh, bộ lọc Auto Ego-Hood, benchmark FPS & CLI | **Lê Tuấn Khôi** |
| **Chương 6 · Ứng dụng Desktop Studio, ONNX & Đóng gói `.exe`** | Giao diện 4 tab SegVision Studio, kiểm chứng chuyển đổi ONNX 100% parity, đóng gói Portable `.exe` & kịch bản demo | **Nguyễn Viết Quang** |

---

## 4. Luồng phối hợp & Ma trận trách nhiệm (RACI)

```mermaid
flowchart LR
    D["Nguyễn Ngọc Đồng - Dữ liệu, EDA & Báo cáo Ch.2"] --> G["Nguyễn Trường Giang - Huấn luyện R1-R2 & Báo cáo Ch.3"]
    G --> K["Hà Khánh - Đánh giá, Phân tích lỗi & Báo cáo Ch.4"]
    G --> Kh["Lê Tuấn Khôi - Inference, Video EMA, Ego-Hood & Báo cáo Ch.5"]
    K --> Q["Nguyễn Viết Quang - Desktop UI, ONNX, .exe & Báo cáo Ch.6"]
    Kh --> Q
```

| Giai đoạn triển khai | Nguyễn Ngọc Đồng | Nguyễn Trường Giang | Hà Khánh | Lê Tuấn Khôi | Nguyễn Viết Quang |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Giai đoạn 0–2**: Dữ liệu, EDA 10K, Mask v6, Zero-Leakage + *Report Ch.2* | **R / A** | C | C *(Test)* | I | I |
| **Giai đoạn 3–6**: Kiến trúc, Loss/EMA, Train R1 & R2 658M + *Report Ch.3* | C | **R / A** | C *(Test)* | I | I |
| **Giai đoạn 7**: Metrics, Biểu đồ, Phân tích lỗi & Unit Tests lõi + *Report Ch.4* | C | C | **R / A** | C | I |
| **Giai đoạn 8A**: Inference Engine, Video EMA, Auto Ego-Hood, CLI + *Report Ch.5* | I | C | I | **R / A** | C |
| **Giai đoạn 8B**: Desktop Studio UI, ONNX, Portable `.exe` + *Report Ch.6* | I | C | I | C | **R / A** |

> *Chú thích RACI*: **R** (Responsible — Trực tiếp thực hiện & viết báo cáo phần mình), **A** (Accountable — Chịu trách nhiệm nghiệm thu chính), **C** (Consulted — Phối hợp phản biện/tích hợp), **I** (Informed — Cập nhật tiến độ).
