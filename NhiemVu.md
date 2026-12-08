# BẢNG PHÂN CÔNG NHIỆM VỤ NHÓM — DỰ ÁN M33 BDD100K v3

- **Đề tài**: Phân vùng ngữ nghĩa 19 lớp ảnh giao thông trên tập dữ liệu **BDD100K 10K** (*Semantic Segmentation — Data-Centric & Multi-Architecture Native-HD Ensemble*)
- **Kho mã nguồn**: `https://github.com/truonggiangbg00-ctrl/m33-bdd100k-v3`
- **Nguyên tắc phân công**: Chia đều **20% khối lượng** cho 5 thành viên theo đúng nguyên tắc **"Ai phụ trách mảng nào — Tự viết các tệp `README` và `Report` tương ứng của mảng đó trong kho mã nguồn"**.
- **Kết quả đạt được**: **67,79% mIoU (19 lớp)** · **71,15% mIoU (18 lớp)** · **89,96% FW-IoU** · **94,46% Pixel Accuracy** · **64,43% Boundary F1 (@4 px)** · **0% rò rỉ tập Val** · **27/27 Unit Test PASS** · Hoàn thiện **Desktop Studio & Portable Windows `.exe`**.

---

## 1. Bảng tổng hợp phân công 5 thành viên

| STT | Họ và tên | MSSV | Mảng kỹ thuật phụ trách | Tệp Report & README phụ trách | Tỷ trọng |
| :-: | :--- | :---: | :--- | :--- | :-: |
| 1 | **Nguyễn Trường Giang** | `2A202603073` | **Huấn luyện Mô hình & Kiến trúc** *(Vòng 1 & Vòng 2 Tri-Arch 658,2M)* | `m33/models/README.md`, `ROUND1_EVALUATION_REPORT.md`, `ROUND2_FINAL_REPORT.md`, `study_report.md` | **20%** |
| 2 | **Nguyễn Ngọc Đồng** | `2A202603291` | **Kỹ thuật Dữ liệu & Kiểm định Nhãn** *(EDA 10K, Mask v6, Zero-Leakage)* | `data/README.md`, `README_DROP_HERE.md`, `eda_report.md`, `student_vs_bdd100k_report.md` | **20%** |
| 3 | **Hà Khánh** | `2A202603221` | **Đánh giá Định lượng, Biểu đồ & Kiểm thử lõi** *(Metrics, Reporting, 22 Unit Tests)* | `AGENTS.md`, mục Bảng kết quả/Biểu đồ trong `README.md`, bộ `summary.json` & biểu đồ R1/R2 | **20%** |
| 4 | **Lê Tuấn Khôi** | `2A202603024` | **Hệ thống Suy luận, Video EMA, Bộ lọc Ẩn mũi xe & CLI** *(Engine, Video, Ego-Hood)* | Mục CLI `predict.py`, Video EMA & Ẩn mũi xe trong `README.md`, `predict_summary.json` | **20%** |
| 5 | **Nguyễn Viết Quang** | `2A202603056` | **Ứng dụng Desktop Studio, Chuyển đổi ONNX & Đóng gói Portable `.exe`** | Mục Cài đặt/Studio/ONNX/`.exe` trong `README.md`, `HUONG_DAN_TEST_DEMO.txt`, báo cáo parity `exports/*.json` | **20%** |

---

## 2. Chi tiết nhiệm vụ kỹ thuật & tệp Report/README từng thành viên

### 2.1. Nguyễn Trường Giang — `2A202603073` *(Huấn luyện Mô hình & Kiến trúc — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Nghiên cứu, lựa chọn và tích hợp 3 họ kiến trúc bổ trợ lẫn nhau: **SegFormer-B5 (84,6M)**, **ConvNeXt-Large UPerNet (234,9M)** và **DINOv2-Large UPerNet (338,7M)**.
  2. Xây dựng bộ tải mô hình hợp nhất kèm **Custom Gradient Checkpointing (`use_reentrant=False`)** tối ưu cho GPU **RTX 3060 12 GB (`bfloat16`)**, giảm đỉnh VRAM xuống `6,1–7,6 GB` và tăng tốc huấn luyện UPerNet lên `11,2×`.
  3. Cài đặt vòng lặp huấn luyện chuẩn: **Composite Loss** (Focal-CE + OHEM + Dice + Lovász-Softmax + Boundary Ignore Band), **Model EMA**, **AdamW 4 nhóm tham số** (Layer-wise LR Decay, không weight decay cho bias/norm), Cosine Annealing Warmup & Early Stopping.
  4. Trực tiếp huấn luyện toàn bộ **Vòng 1** (4 nhánh đối chứng × 2 pha `512×896 → 704×1280`: `Baseline`, `Pilot-869`, `Control-869`, `Pilot-1245`) và **Vòng 2** (`DINOv2-Large`, `ConvNeXt-Large`).
  5. Triển khai **Adaptive Multi-Scale TTA** và tối ưu trọng số tổ hợp **Tri-Arch 658,2M Ensemble** chỉ trên tập `dev` (`0,40 SegFormer-B5 + 0,50 DINOv2-Large + 0,10 ConvNeXt-Large`, đạt **67,79% mIoU**).
- **Tệp Report & README trực tiếp viết**:
  - `m33/models/README.md` *(phân tích lựa chọn mô hình, kỳ vọng đặt ra và lộ trình huấn luyện Vòng 1 & Vòng 2)*
  - `reports/studies/segformer-b5-v3/ROUND1_EVALUATION_REPORT.md` & `study_report.md` *(báo cáo kết quả huấn luyện 4 nhánh Vòng 1 & quyết định chốt nhánh `Pilot-1245`)*
  - `reports/studies/round2-tri-arch-658m/ROUND2_FINAL_REPORT.md` & `study_report.md` *(báo cáo huấn luyện Vòng 2 đa kiến trúc & tổng kết `Tri-Arch 658,2M Ensemble`)*
- **Mã nguồn & cấu hình phụ trách**:
  - `m33/models/loader.py`, `m33/models/tta.py`
  - `m33/training/trainer.py`, `m33/training/losses.py`, `m33/training/ema.py`
  - `configs/*.json`, `scripts/run_baseline.py`, `scripts/run_experiment.py`, `scripts/run_round2.py`

---

### 2.2. Nguyễn Ngọc Đồng — `2A202603291` *(Kỹ thuật Dữ liệu & Kiểm định Nhãn — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Khám phá dữ liệu (**EDA 10K**) toàn diện trên `7.000` ảnh train và `1.000` ảnh val BDD100K (phân bố 19 lớp mất cân bằng, biên độ sáng tối, tỷ lệ nhãn `IGNORE = 255`).
  2. Gắn thẻ phân tầng điều kiện cho tập Val (`day`, `night`, `rainy`, `snowy`, `other`, `surface` tại `data/metadata/val10k_tags.csv`).
  3. Xây dựng công cụ nhập nhãn từ CVAT (`student_curated_v6_1250_cvat`), chuẩn hóa ID lớp `0..18` / `255` và kiểm định đối chiếu `869` mask học viên với nhãn thật BDD100K (`92,32%` PixAcc, `94,8%` trung vị khớp GT, `63,33%` Boundary F1).
  4. Triển khai bộ khóa chống rò rỉ dữ liệu **3 lớp (`Zero-Leakage`)**: `0` trùng Image ID, `0` trùng SHA-256, `0` trùng Video Clip ID — chốt cứng `data/splits/bdd10k_val_locked.json` (`200 dev + 798 eval = 998` ảnh).
  5. Thiết kế `Dataset` PyTorch, chuỗi **Augmentations** (Multi-scale Random Crop, Photometric Jitter, **Rare-Class Copy-Paste** cho lớp hiếm) và sàng lọc `200` ảnh ứng viên ưu tiên gán nhãn mới (`annotation_candidates_200`).
- **Tệp Report & README trực tiếp viết**:
  - `data/README.md` *(tài liệu dữ liệu, phân tầng điều kiện, bộ nhãn v6 `1.245` ảnh & chứng minh 0% rò rỉ Val)*
  - `data/student_masks/README_DROP_HERE.md` *(hướng dẫn quy cách thư mục và nhập gói mask CVAT)*
  - `reports/eda/eda_report.md` *(báo cáo EDA tập BDD100K 10K kèm biểu đồ phân bố lớp & ánh sáng)*
  - `reports/eda/student_vs_bdd100k/student_vs_bdd100k_report.md` *(báo cáo đối chiếu chi tiết chất lượng bộ nhãn học viên v6 so với GT BDD100K)*
- **Mã nguồn & dữ liệu phụ trách**:
  - `m33/data/dataset.py`, `m33/data/eda.py`, `m33/data/importer.py`, `m33/data/splits.py`, `m33/data/student_comparison.py`, `m33/data/tags.py`, `m33/data/augmentations.py`, `m33/core/labels.py`
  - `scripts/run_eda.py`, `scripts/build_locked_split.py`, `scripts/audit_masks.py`, `scripts/select_annotation_candidates.py`
  - `data/splits/`, `data/metadata/`, `reports/eda/`

---

### 2.3. Hà Khánh — `2A202603221` *(Đánh giá Định lượng, Biểu đồ & Kiểm thử lõi — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Cài đặt bộ chỉ số đánh giá chuẩn học thuật: **mIoU 19 lớp**, **mIoU 18 lớp (loại `train`)**, **FW-IoU**, **Pixel Accuracy**, **Boundary F1 (`@4 px`)** và **Ma trận nhầm lẫn `19×19`** xử lý chuẩn nhãn `IGNORE = 255`.
  2. Xây dựng hệ thống tự động xuất biểu đồ và khung báo cáo (`reporting.py`): biểu đồ so sánh IoU 19 lớp & 5 điều kiện ánh sáng/thời tiết, đường cong hội tụ Loss & Dev mIoU, ma trận nhầm lẫn chuẩn hóa và ảnh đối chiếu đa kiến trúc.
  3. Xây dựng và chạy toàn bộ bộ **Unit Test lõi (22 tests)** cho các giai đoạn 0–6 (`test_stage0_2.py`, `test_stage3_6.py`, `test_round2.py`) bảo đảm tính tái lập (`seed`, `config`), chống rò rỉ và độ chính xác chỉ số.
  4. Rà soát tính nhất quán số liệu giữa `summary.json`, biểu đồ và các báo cáo Vòng 1–Vòng 2, đồng thời phân tích lỗi vùng mũi xe/táp-lô (`IGNORE = 255` trên BDD100K GT).
- **Tệp Report & README trực tiếp viết / quản trị**:
  - `AGENTS.md` *(quy chuẩn kỹ thuật dự án, hợp đồng dữ liệu/metrics & checklist kiểm định toàn dự án)*
  - `README.md` *(phần Bảng thành tích chốt cuối trên `998` ảnh Val, biểu đồ `per_class_comparison.png` & lệnh kiểm thử Unit Tests)*
  - Các bộ kết quả và biểu đồ chuẩn trong `reports/baseline/`, `reports/studies/*/summary.json`, `per_class_comparison.png`, `training_curves.png`, `confusion_matrix_best.png`
- **Mã nguồn & kiểm thử phụ trách**:
  - `m33/evaluation/metrics.py`, `m33/evaluation/reporting.py`, `m33/core/config.py`, `m33/core/seed.py`
  - `tests/test_stage0_2.py`, `tests/test_stage3_6.py`, `tests/test_round2.py`

---

### 2.4. Lê Tuấn Khôi — `2A202603024` *(Hệ thống Suy luận, Video EMA, Bộ lọc Ẩn mũi xe & CLI — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Xây dựng `InferenceEngine` thống nhất cho 5 biến thể mô hình (`Tri-Arch 658M`, `DINOv2-Large`, `ConvNeXt-Large`, `SegFormer-B5 Pilot-1245`, `Baseline 0-shot`), hỗ trợ `single / flip / ms / adaptive_ms`, cache mô hình và đo độ trễ/FPS/VRAM.
  2. Cài đặt bộ kết xuất hình ảnh đối chiếu: `render_overlay`, `render_color_mask`, `render_error_map`, `render_diff_map` và `compose_comparison_panel`.
  3. Xây dựng pipeline xử lý **Video & Webcam thời gian thực** với bộ lọc chống nhấp nháy **Temporal EMA Smoothing** (`P_t^smooth = (1 - α)P_t + αP_{t-1}^smooth`), tích hợp phát hiện chuyển cảnh tự động reset EMA không bị bóng ma và trình ghi MP4 đa codec + HUD.
  4. Phát triển bộ lọc hậu xử lý **Ẩn mũi xe/táp-lô (`Ego-Vehicle Hood Filter`: `Tắt | Tự động | Cắt đáy %`)** thuần NumPy/OpenCV (~2 ms/khung) và bộ theo dõi ổn định theo thời gian `EgoHoodTemporalTracker`.
  5. Hoàn thiện công cụ dòng lệnh **CLI** (`scripts/predict.py`) kèm kiểm thử tự động giai đoạn 8 (`tests/test_stage8.py` — 5 unit tests).
- **Tệp Report & README trực tiếp viết**:
  - `README.md` *(mục hướng dẫn chạy CLI `scripts/predict.py` cho ảnh/thư mục/video, tùy chọn `--compare-baseline`, `--temporal-ema` và bộ lọc `--ego-hood`)*
  - Bộ bằng chứng suy luận & kiểm chứng trước–sau lọc mũi xe (`outputs/demo_verify/predict_summary.json`, `outputs/ego_verify/`)
- **Mã nguồn & kiểm thử phụ trách**:
  - `m33/inference/engine.py`, `m33/inference/video.py`
  - `m33/core/ego_filter.py`, `m33/core/bootstrap.py`
  - `scripts/predict.py`, `tests/test_stage8.py`

---

### 2.5. Nguyễn Viết Quang — `2A202603056` *(Ứng dụng Desktop Studio, Chuyển đổi ONNX & Đóng gói `.exe` — 20%)*

- **Nhiệm vụ kỹ thuật**:
  1. Thiết kế & phát triển ứng dụng **M33 v3 SegVision Studio** (CustomTkinter) gồm 4 tab chức năng (*Soi ảnh & Đối chiếu*, *Video & Webcam EMA*, *Báo cáo Vòng 1–2 & EDA*, *Cài đặt & Mô hình*), chế độ Light/Dark, đa luồng an toàn (`thread-safe`) và kiểm chuẩn bố cục toolbar không cắt nút.
  2. Xây dựng quy trình chuyển đổi mô hình PyTorch sang **ONNX (Opset 17)** và kiểm định độ tương đương trên `onnxruntime` (**100,0% argmax parity**, sai số logit `≤ 5e-5`).
  3. Phát triển phiên bản **Portable ONNX App** (`portable_app/`) loại bỏ hoàn toàn phụ thuộc PyTorch/CUDA để chạy độc lập trên mọi máy Windows, tích hợp sẵn 2 mô hình ONNX, 20 ảnh mẫu Val kèm GT, video mẫu và bộ lọc Ẩn mũi xe.
  4. Viết kịch bản đóng gói **PyInstaller** (`build_portable_app.py`), chạy kiểm thử tự động trực tiếp trên `.exe` (`--smoke-test`) và đóng gói bản gửi test `M33_SegVision_v3_Demo_Portable.zip`.
- **Tệp Report & README trực tiếp viết**:
  - `README.md` *(mục Cấu trúc thư mục, cài đặt môi trường `requirements.txt`, lệnh mở GUI `launch_demo.py`, xuất ONNX & đóng gói Portable `.exe`)*
  - `HUONG_DAN_TEST_DEMO.txt` *(tệp hướng dẫn người dùng cuối test đủ 4 tab ứng dụng `.exe`, được đóng gói kèm trong `M33_SegVision_v3_Demo_Portable.zip`)*
  - Báo cáo kiểm định tương đương ONNX vs PyTorch (`exports/segformer_b5_pilot1245_512x896.json`, `exports/baseline_segformer_b5_512x896.json`)
- **Mã nguồn phụ trách**:
  - `m33/ui/app.py`, `m33/ui/inspect_page.py`, `m33/ui/video_page.py`, `m33/ui/analytics_page.py`, `m33/ui/settings_page.py`, `m33/ui/theme.py`
  - `m33/inference/onnx_export.py`, `scripts/export_onnx.py`, `scripts/launch_demo.py`
  - `portable_app/onnx_runtime_core.py`, `portable_app/demo_lite_main.py`, `portable_app/build_portable_app.py`

---

## 3. Bảng đối chiếu các tệp Report & README thực tế trong kho mã nguồn

| Tệp Report / README trong repo | Mục đích & Nội dung chính | Người chịu trách nhiệm |
| :--- | :--- | :--- |
| `data/README.md` | Mô tả dữ liệu BDD100K 10K, đối chiếu bộ nhãn học viên v6 & chứng minh `Zero-Leakage` 3 lớp | **Nguyễn Ngọc Đồng** |
| `data/student_masks/README_DROP_HERE.md` | Quy cách tổ chức & nhập gói mask CVAT mới | **Nguyễn Ngọc Đồng** |
| `reports/eda/eda_report.md` | Báo cáo EDA tập BDD100K 10K (phân bố 19 lớp, ánh sáng, điều kiện Val) | **Nguyễn Ngọc Đồng** |
| `reports/eda/student_vs_bdd100k/student_vs_bdd100k_report.md` | Báo cáo kiểm định chất lượng bộ `student_curated_v6_1250_cvat` so với GT BDD100K | **Nguyễn Ngọc Đồng** |
| `m33/models/README.md` | Phân tích lựa chọn kiến trúc, kỳ vọng & lộ trình huấn luyện Vòng 1–2 | **Nguyễn Trường Giang** |
| `reports/studies/segformer-b5-v3/ROUND1_EVALUATION_REPORT.md` (+ `study_report.md`) | Báo cáo kết quả huấn luyện 4 nhánh Vòng 1 & chốt nhánh thắng `Pilot-1245` | **Nguyễn Trường Giang** |
| `reports/studies/round2-tri-arch-658m/ROUND2_FINAL_REPORT.md` (+ `study_report.md`) | Báo cáo huấn luyện đa kiến trúc Vòng 2 & tổng kết `Tri-Arch 658,2M` (`67,79%` mIoU) | **Nguyễn Trường Giang** |
| `AGENTS.md` | Quy chuẩn kỹ thuật, hợp đồng dữ liệu/metrics & checklist kiểm định dự án | **Hà Khánh** |
| `README.md` *(Bảng thành tích & Test)* | Bảng tổng hợp kết quả 998 Val, biểu đồ tổng quan & lệnh chạy Unit Tests | **Hà Khánh** |
| `README.md` *(Mục CLI & Video/Ego-Hood)* | Hướng dẫn suy luận `scripts/predict.py`, Temporal EMA & bộ lọc Ẩn mũi xe | **Lê Tuấn Khôi** |
| `README.md` *(Mục GUI, ONNX & Đóng gói)* | Cấu trúc thư mục, cài đặt, khởi chạy Studio GUI, xuất ONNX & build Portable `.exe` | **Nguyễn Viết Quang** |
| `HUONG_DAN_TEST_DEMO.txt` *(trong bản `.exe`/`.zip`)* | Hướng dẫn test nhanh 4 chức năng cho người dùng cuối chạy bản Portable `.exe` | **Nguyễn Viết Quang** |
| `exports/*_512x896.json` | Biên bản kiểm định tương đương ONNX vs PyTorch (`100,0%` argmax parity) | **Nguyễn Viết Quang** |

---

## 4. Luồng phối hợp & Ma trận trách nhiệm (RACI)

```mermaid
flowchart LR
    D["Nguyễn Ngọc Đồng - Data + data/README & EDA Reports"] --> G["Nguyễn Trường Giang - Train R1-R2 + models/README & R1/R2 Reports"]
    G --> K["Hà Khánh - Metrics, Charts, Core Tests + AGENTS.md"]
    G --> Kh["Lê Tuấn Khôi - Engine, Video EMA, Ego-Hood + README CLI"]
    K --> Q["Nguyễn Viết Quang - Studio UI, ONNX, .exe + README & Demo Guide"]
    Kh --> Q
```

| Giai đoạn triển khai | Nguyễn Ngọc Đồng | Nguyễn Trường Giang | Hà Khánh | Lê Tuấn Khôi | Nguyễn Viết Quang |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Giai đoạn 0–2**: Data, EDA, Mask v6, Zero-Leakage + `data/README`, `eda_report` | **R / A** | C | C *(Test)* | I | I |
| **Giai đoạn 3–6**: Train R1 & R2 658,2M + `models/README`, `ROUND1/ROUND2` Reports | C | **R / A** | C *(Metrics)* | I | I |
| **Giai đoạn 7**: Metrics, Biểu đồ, 22 Unit Tests lõi + `AGENTS.md` & Bảng `README` | C | C | **R / A** | C | I |
| **Giai đoạn 8A**: Inference Engine, Video EMA, Auto Ego-Hood, CLI + mục CLI `README` | I | C | I | **R / A** | C |
| **Giai đoạn 8B**: Desktop Studio UI, ONNX, `.exe` + mục GUI/Build `README` & `HUONG_DAN` | I | C | I | C | **R / A** |

> *Chú thích RACI*: **R** (Responsible — Trực tiếp triển khai mã nguồn & viết report/README phần mình), **A** (Accountable — Chịu trách nhiệm nghiệm thu chính), **C** (Consulted — Phối hợp tích hợp/đối chiếu), **I** (Informed — Cập nhật tiến độ).
