# M33 v3 · Lựa Chọn Mô Hình, Kỳ Vọng & Lộ Trình Huấn Luyện (`m33/models/`)

> Tài liệu chốt **Giai đoạn 3–7** của dự án `m33-bdd100k-v3`: phân tích lựa chọn kiến trúc trên **NVIDIA GeForce RTX 3060 (12 GB VRAM · Ampere `bfloat16`)**, đặt kỳ vọng chỉ số khoa học trung thực cho bài toán **BDD100K 10K Semantic Segmentation (19 lớp)**, chốt mô hình chính & lộ trình huấn luyện **4 nhánh đối chứng × 2 pha tăng độ phân giải**.

---

## 1. Bối Cảnh Đầu Vào Từ Giai Đoạn 0–2

- **Phần cứng huấn luyện**: `NVIDIA GeForce RTX 3060 · 12 GB VRAM` (hỗ trợ phần cứng **`bfloat16`** ổn định số học, không tràn gradient khi train Transformer/CNN lớn ở độ phân giải HD).
- **Dữ liệu đã kiểm toán** ([data/README.md](../../data/README.md)):
  - Bộ nhãn học viên chính thức **`student_curated_v6_1250_cvat` + `v6_extra_images`**: **`1.245` ảnh** (`869` `10k/train` có GT gốc + `211` `10k/test` + `15` cảnh tàu `100k/train` + `150` ảnh ghép Smart Copy-Paste `aug_cp_*`), đủ **`19 / 19` lớp (`>= 78` ảnh/lớp)**, độ phủ **`89,01%`**, trung vị khớp GT **`94,8%`**, **`mIoU vùng vẽ = 62,57%`**, **`Boundary F1 (@4 px) = 63,33%` Mean / `74,72%` Micro**.
  - **Chống rò rỉ 3 lớp**: **`0` ID · `0` SHA-256 · `0` Video Clip ID** trùng sang `998` ảnh tập Val khóa.
  - **Ràng buộc học thuật quan trọng**: Bộ nhãn `v6` được tạo với sự hỗ trợ của cặp Teacher **`Mask2Former-Swin-Large`** (`Cityscapes × Mapillary`) + duyệt mắt QA → **mô hình huấn luyện chính phải thuộc họ kiến trúc độc lập** để loại trừ nguy cơ tự khớp bias của cùng một họ kiến trúc.

---

## 2. So Sánh Ứng Viên & Quyết Định Chọn Mô Hình Cuối Cùng

### 2.1. Bảng so sánh định lượng các kiến trúc trên RTX 3060 12 GB (`bfloat16`)

| Ứng viên kiến trúc | Họ kiến trúc | Tham số | Pretrained 19 lớp Cityscapes (0-shot Baseline?) | Độ phân giải trên RTX 3060 12 GB | Độc lập với Teacher `Mask2Former-Swin` | Tốc độ train ước tính (`~1.135` ảnh) | Đánh giá tổng thể |
|---|---|---:|:---:|---|:---:|---|---|
| **`SegFormer-B5`** (`nvidia/segformer-b5-finetuned-cityscapes-1024-1024`) | Hierarchical MiT-ViT + All-MLP | `84,6M` | **Có (`1024×1024`)** | **`512×896` → `704×1280`** | **Độc lập 100%** | `~1,5–2,0 giờ` / nhánh | **Tối ưu nhất làm mô hình chính**: có Zero-Shot Baseline 19 lớp thực thụ, hội tụ ổn định, mạnh vật nhỏ & biên, chạy mượt cả Demo Video |
| **`SegFormer-B2`** (`nvidia/segformer-b2-finetuned-cityscapes-1024-1024`) | Hierarchical MiT-ViT + All-MLP | `27,4M` | **Có (`1024×1024`)** | `512×896` → `704×1280` | **Độc lập 100%** | `~45–60 phút` | Nhanh nhưng trần mIoU thấp hơn `B5` khoảng `~2,5–3,5 đpt` trên bộ `1.245` ảnh |
| **`DINOv2-Large + UPerNet`** (`facebook/dinov2-large`) | Self-Supervised Foundation ViT | `338,7M` | Không *(head khởi tạo mới)* | `700×1260` (unfreeze 12 tầng cuối) | **Độc lập 100%** | `~2,5–3,0 giờ` | Xuất sắc ở ban đêm/mưa/tuyết & lớp hiếm; không có 0-shot Baseline → **lý tưởng cho Vòng 2 Ensemble** |
| **`ConvNeXt-Large + UPerNet`** | Pure Modern CNN (`7×7` depthwise) | `234,0M` | Không *(head khởi tạo mới / ADE20K)* | `640×1152` | **Độc lập 100%** | `~2,0–2,5 giờ` | Bắt `fence`, `wall`, `pole` sắc hơn ViT; bổ trợ cực mạnh khi ghép Transformer → **lý tưởng cho Vòng 2 Ensemble** |
| **`Mask2Former-Swin-B/L`** | Masked-Attention Swin | `107M–216M` | Có | `640×1152` | **KHÔNG độc lập** *(trùng họ Teacher `v6`)* | `~2,5–3,5 giờ` | **Loại khỏi mô hình chính** để đảm bảo tính minh bạch học thuật |

### 2.2. Chốt mô hình cuối cùng
1. **Mô hình chính (Vòng 1 — Bắt buộc, chạy trọn bộ 4 nhánh đối chứng)**:
   - **`SegFormer-B5`** (`nvidia/segformer-b5-finetuned-cityscapes-1024-1024`, **`84,6M`** tham số) huấn luyện **2 pha tăng độ phân giải (`512×896` → Native-HD `704×1280`, `bfloat16`)**.
   - Đây là kiến trúc duy nhất hội tụ đủ 5 tiêu chí: *(1) có Zero-Shot Baseline 19 lớp chuẩn Cityscapes `1024×1024`*, *(2) độc lập hoàn toàn với Teacher*, *(3) chạy vừa khít Native-HD `704×1280` trên RTX 3060 12 GB*, *(4) hội tụ cực ổn định ở quy mô 869–1.245 ảnh*, *(5) tốc độ đủ nhanh để chạy hết cả 4 nhánh đối chứng và tinh chỉnh nhiều pha*.
2. **Mở rộng đẩy trần SOTA (Vòng 2 — Sau khi chốt nhánh thắng ở Vòng 1)**:
   - Bổ sung **`DINOv2-Large + UPerNet` (`338,7M`, `700×1260`)** và **`ConvNeXt-Large + UPerNet` (`234,0M`, `640×1152`)** trên nhánh thắng `Pilot-Full-1245`, rồi tối ưu trọng số trên tập `dev` (0% chạm tập chấm `eval`) thành **Tri-Architecture Native-HD Ensemble (`658M`)**.

---

## 3. Kỳ Vọng Chỉ Số Đánh Giá (Thực Tế Khoa Học vs Trần SOTA BDD100K 10K)

> **Minh bạch học thuật về trần `mIoU` 19 lớp trên BDD100K 10K**:
> Trên tập chấm chuẩn `998` ảnh BDD100K 10K Val nguyên bản (0% rò rỉ), do độ khó thực tế (ban đêm, mưa, tuyết), lớp `train` siêu thưa (`7/1.000` ảnh Val) và lỗi crowdsourcing nội tại ngay trong nhãn gốc UC Berkeley (đã chứng minh ở [data/README.md](../../data/README.md#55-kiểm-chứng-trực-quan-4-cột-phát-hiện-lỗi-nhãn-gốc-crowdsourcing-của-uc-berkeley)), **trần SOTA quốc tế của `mIoU` đều 19 lớp nằm ở vùng `66% – 70%`** (không thể đạt `80%` ở chỉ số mIoU đều 19 lớp nếu không rò rỉ hoặc không gộp lớp). Tuy nhiên các chỉ số **FW-IoU** và **Pixel Accuracy** vượt xa mốc `80%` (`~89–95%`).

### Bảng mục tiêu kỳ vọng theo từng cột mốc (Chấm trên Full `998` Val + song song `798` Canonical)

| Cột mốc / Nhánh | mIoU 19 lớp (Đơn lượt) | mIoU 19 lớp (+ Adaptive MS-TTA) | mIoU 18 lớp *(bỏ `train`)* | FW-IoU | Pixel Acc | Boundary F1 (@4 px) |
|---|---:|---:|---:|---:|---:|---:|
| **0. Baseline (`SegFormer-B5` 0-shot — ĐÃ ĐO THỰC TẾ)** | **`56,16%`** *(798 Canon: `56,67%`)* | `~57%` | **`59,18%`** | **`85,02%`** | **`91,44%`** | **`50,51%`** |
| **1. `Control-869` (`SegFormer-B5` · GT BDD100K)** | `~60% – 62%` | `~61% – 63%` | `~63% – 66%` | `~87,5%` | `~93,0%` | `~60% – 63%` |
| **2. `Pilot-869` (`SegFormer-B5` · Mask HV `v6`)** | `~61% – 63%` | `~62% – 64%` | `~65% – 67%` | `~88,0%` | `~93,3%` | `~62% – 65%` |
| **3. `Pilot-Full-1245` (`SegFormer-B5` 2-pha HD)** | **`~63,5% – 65,5%`** | **`~64,5% – 66,5%`** | **`~68,0% – 70,0%`** | **`~89,0%`** | **`~93,8%`** | **`~65% – 68%`** |
| **4. Vòng 2 · Tri-Arch Ensemble (`658M` HD)** | **`~66,0% – 68,0%`** | **`~67,0% – 70,0%`** | **`~70,5% – 73,0%`** | **`~89,8% – 90,5%`** | **`~94,3%+`** | **`~68% – 71%`** |

### Tiêu chí thành công (Exit Criteria cho Vòng 1)
1. **Chứng minh giá trị chất lượng nhãn (`Pilot-869` vs `Control-869`)**: trên đúng cùng `869` ảnh `10k/train`, `Pilot-869` đạt **ngang bằng hoặc vượt `Control-869`** cả về `mIoU` lẫn `Boundary F1 (@4 px)`.
2. **Chứng minh giá trị tăng cường dữ liệu (`Pilot-Full-1245` vs `Pilot-869`)**: bổ sung `376` ảnh (`211` test + `15` extra + `150` Copy-Paste) kéo tăng rõ rệt nhóm lớp `Tail` (`train`, `rider`, `motorcycle`, `bicycle`) và điều kiện khó (`night`, `rainy`, `snowy`).
3. **Vượt xa mốc `v2` (`49,15%` / `51,04%`)** tối thiểu **`+13 đến +15 đpt`** ngay ở mô hình đơn `SegFormer-B5`.

---

## 4. Thiết Kế Thực Nghiệm 4 Nhánh & Cơ Chế Chia Tập Không Rò Rỉ

Toàn bộ các nhánh dùng **đúng cùng 1 Baseline `SegFormer-B5`**, **đúng cùng tập đánh giá khóa `Full 998 Val`** (đồng thời ghi nhận song song điểm trên tập con **`Canonical 798 Eval`** để đối chiếu trực tiếp với `v1/v2`):

```mermaid
flowchart TD
    BASE["Baseline: SegFormer-B5 Cityscapes-1024 (0 ảnh BDD100K)"] --> B0["Chấm Zero-Shot trên 998 Val + 798 Canonical"]
    BASE --> C869["Nhánh 1: Control-869\n869 ảnh 10k/train · Mask gốc BDD100K\n(782 train / 87 dev)"]
    BASE --> P869["Nhánh 2: Pilot-869\nĐúng cùng 869 ảnh 10k/train · Mask học viên v6\n(Đúng cùng 782 train / 87 dev)"]
    BASE --> P1245["Nhánh 3: Pilot-Full-1245\nTrọn bộ 1.245 ảnh v6\n(985 real + 150 aug_cp train / 110 real_dev)"]

    C869 --> EVAL["Đánh giá thống nhất trên 998 Val khóa\n19 lớp · 18 lớp · FW-IoU · PixAcc · BF1 @4px\nNgày/Đêm · Khô/Ướt · Thời tiết · Adaptive MS-TTA"]
    P869 --> EVAL
    P1245 --> EVAL
    B0 --> EVAL
```

- **Đảm bảo `0%` rò rỉ giữa `train`, `dev` và `eval`**:
  - Nhánh `Control-869` và `Pilot-869` dùng **cùng một danh sách ID `train_869` / `dev_869`** phân tầng theo lớp hiếm nhất (`seed = 33`), `0` trùng ID/SHA-256/Clip với `998` Val.
  - Nhánh `Pilot-Full-1245` phân tầng `10%` (`110` ảnh) làm `real_dev` **chỉ trên `1.095` ảnh thực** (`seed = 33`, khớp đúng quy tắc donor-safe của `v6`), toàn bộ `150` ảnh `aug_cp_*` nằm tuyệt đối trong `train` (`1.135` train / `110` dev / `998` eval).

---

## 5. Lộ Trình Huấn Luyện 2 Pha (Progressive Resolution Native-HD) & Siêu Tham Số

Mỗi nhánh fine-tune đi qua **2 pha liên tiếp** để vừa hội tụ ngữ cảnh sâu vừa đạt độ sắc biên HD tối đa trên **RTX 3060 12 GB**:

| Thông số | **Pha 1 · Hội tụ ngữ cảnh (`512×896`)** | **Pha 2 · Tinh chỉnh Native-HD (`704×1280`)** |
|---|---|---|
| **Trọng số khởi tạo** | `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` | **Best checkpoint từ Pha 1** (`--init-checkpoint`) |
| **Độ phân giải (`H × W`)** | `512 × 896` *(16:9, bội số 32)* | **`704 × 1280`** *(Native-HD 720p, bội số 32)* |
| **Precision & Batch** | `bfloat16` · `batch=2 × grad_accum=4` (eff = `8`), `grad_ckpt=False` · **Peak VRAM đo thực tế: `8,95 GB`** (`317 ms/ảnh`) | `bfloat16` · `batch=2 × grad_accum=4` (eff = `8`), **`grad_ckpt=True`** *(custom encoder ckpt)* · **Peak VRAM đo thực tế: `5,59 GB`** (`698 ms/ảnh`) |
| **Epochs / Patience** | `24` / `7` | `12` / `5` |
| **Optimizer** | `AdamW` **4 nhóm** (`backbone/head` × `decay 0.01 / no_decay 0.0` cho `bias` & `LayerNorm`) | `AdamW` **4 nhóm** (`no_decay` cho `bias` & `LayerNorm`) |
| **Learning Rate** | `4.0e-5` (`decode_head × 3.5`), Warmup `8%` → Cosine `5%` | `1.5e-5` (`decode_head × 2.5`), Warmup `10%` → Cosine `5%` |
| **Hàm mất mát** | `CE (LS=0.02)` + **`0.40 × OHEM-CE (top 25% hard pixels)`** + **`0.30 × SoftDice`** (`ignore=255`) | `CE (LS=0.01)` + **`0.35 × OHEM-CE (top 25%)`** + **`0.30 × SoftDice`** (`ignore=255`) |
| **Tăng cường dữ liệu** | HFlip `0.5`, Multi-Scale Crop `[0.75, 1.30]`, ColorJitter `0.20`, Night `0.15`, Rain `0.12`, Snow `0.08` | HFlip `0.5`, Scale Crop nhẹ `[0.88, 1.15]`, ColorJitter `0.12`, Night `0.10`, Rain `0.08`, Snow `0.05` |
| **Chọn checkpoint** | **Chấm song song `Raw` vs `EMA (0.98)`** trên `dev` mỗi epoch → lưu mô hình cao hơn | **Chấm song song `Raw` vs `EMA (0.985)`** trên `dev` mỗi epoch → lưu mô hình cao hơn |
| **Đánh giá cuối** | Single-Pass trên `998 Val` + `798 Canonical` | **Single-Pass + Adaptive MS-TTA** (tự tắt scale `1.25×` khi ảnh đêm `luma < 65`) |

---

## 6. Thứ Tự Triển Khai & Giám Sát

1. **Bước 3.1**: Tải & khóa cache offline `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` (định dạng `safetensors` an toàn cho `PyTorch 2.5.1`).
2. **Bước 3.2**: Chạy Smoke Test 1 batch `bfloat16` ở cả `512×896` và `704×1280` trên RTX 3060 12 GB (xác minh VRAM `< 10 GB`, không NaN).
3. **Bước 3.3**: Chạy **Zero-Shot Baseline** (`scripts/run_baseline.py`) trên `998 Val` + `798 Canonical`.
4. **Bước 3.4**: Chạy trọn bộ **3 nhánh fine-tune 2 pha** (`scripts/run_experiment.py`):
   - `control_869` (Mask BDD100K gốc trên `869` ảnh) → Pha 1 (`512×896`) → Pha 2 (`704×1280`)
   - `pilot_869` (Mask học viên `v6` trên đúng cùng `869` ảnh) → Pha 1 → Pha 2
   - `pilot_1245` (Trọn bộ `1.245` ảnh `v6`) → Pha 1 → Pha 2
5. **Bước 3.5**: Xuất báo cáo so sánh tổng hợp 4 nhánh (`reports/studies/segformer-b5-v3/`): bảng 19 lớp + 18 lớp + FW-IoU + Boundary F1 + biểu đồ đường cong + ma trận nhầm lẫn + ảnh đối chiếu 5 cột.
6. **Bước 3.6 *(Vòng 2 — tùy chọn sau khi duyệt kết quả Vòng 1)***: Mở rộng sang `DINOv2-Large UPerNet` + `ConvNeXt-Large UPerNet` → hợp nhất **Tri-Arch Native-HD Ensemble**.
