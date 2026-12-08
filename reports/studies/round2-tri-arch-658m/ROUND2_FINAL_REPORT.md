# M33 v3 · Báo Cáo Tổng Kết Vòng 2 & Toàn Dự Án (`round2-tri-arch-658m`)

> **Thành tích chốt cuối toàn dự án (0% rò rỉ Val · Full `998` ảnh BDD100K 10K Val · `0%` dùng nhãn GT BDD100K)**:
> - 🏆 **`Tri-Arch 658M Native-HD Ensemble + Adaptive MS-TTA`** (`0,40 SegFormer-B5 + 0,50 DINOv2-Large + 0,10 ConvNeXt-Large`, tối ưu trọng số 100% trên `110` ảnh `dev` = `73,33%`):
>   - **Full `998` Val mIoU (19 lớp)**: **`67,79%`** (**`+11,64 đpt`** vs Baseline `56,16%` · **`+2,13 đpt`** vs Vòng 1 `SegFormer-B5` `65,66%`)
>   - **Canonical `798` Eval mIoU**: **`68,42%`** (**`+11,75 đpt`** vs Baseline `56,67%` · **`+19,27 đpt`** vs `v2` `49,15%`)
>   - **mIoU 18 lớp *(bỏ `train`)***: **`71,15%`** (**`+11,97 đpt`** vs Baseline `59,18%`)
>   - **FW-IoU / Pixel Accuracy**: **`89,96%` / `94,46%`**
>   - **Boundary F1 (@4 px)**: **`64,43%`** (**`+13,92 đpt`** vs Baseline `50,51%`)
> - **Chế độ Đơn lượt tốc độ cao (`Tri-Arch 658M Single-Pass`)**: **`66,93%` mIoU** (`70,53%` 18 lớp · `89,79%` FW-IoU · `94,35%` PixAcc · `62,97%` BF1 · `67,54%` Canon `798`).

---

## 1. Bảng Xếp Hạng Tổng Hợp Toàn Dự Án (Vòng 1 + Vòng 2 · Full `998` Val & `798` Canonical)

| Giai đoạn / Mô hình | Tham số | Độ phân giải | mIoU 19 lớp | Δ vs Base | mIoU 18 lớp | FW-IoU | Pixel Acc | BF1 @4px | Canon 798 | ms/ảnh |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Baseline (`SegFormer-B5` 0-shot)** | `84,6M` | `704×1280` | `56,16%` | — | `59,18%` | `85,02%` | `91,44%` | `50,51%` | `56,67%` | `442,9` |
| **V1 · `Pilot-869` (Mask HV `v6` cắt)** · TTA | `84,6M` | `704×1280` | `64,54%` | `+8,38 đpt` | `68,12%` | `88,91%` | `93,81%` | `59,97%` | `64,94%` | `1449,0` |
| **V1 · `Control-869` (GT gốc BDD100K)** · TTA | `84,6M` | `704×1280` | `65,36%` | `+9,20 đpt` | `68,94%` | `89,09%` | `93,94%` | `61,06%` | `65,51%` | `1620,5` |
| **V1 · `SegFormer-B5 HD (pilot_1245)`** · Single | `84,6M` | `704×1280` | `64,77%` | `+8,62 đpt` | `68,23%` | `88,88%` | `93,78%` | `60,36%` | `65,25%` | `394,6` |
| **V1 · `SegFormer-B5 HD (pilot_1245)`** · TTA | `84,6M` | `704×1280` | `65,66%` | `+9,51 đpt` | `68,99%` | `89,08%` | `93,92%` | `61,83%` | `66,03%` | `1452,9` |
| **V2 · `ConvNeXt-Large UPerNet`** · Single | `234,9M` | `640×1152` | `64,49%` | `+8,34 đpt` | `67,99%` | `89,17%` | `93,97%` | `58,75%` | `64,78%` | `370,6` |
| **V2 · `ConvNeXt-Large UPerNet`** · TTA | `234,9M` | `640×1152` | `65,19%` | `+9,03 đpt` | `68,68%` | `89,35%` | `94,07%` | `60,37%` | `65,63%` | `1018,5` |
| **V2 · `DINOv2-Large UPerNet`** · Single | `338,7M` | `700×1260` | `65,28%` | `+9,13 đpt` | `68,81%` | `89,41%` | `94,10%` | `60,60%` | `65,93%` | `470,8` |
| **V2 · `DINOv2-Large UPerNet`** · TTA | `338,7M` | `700×1260` | **`66,32%`** | **`+10,17 đpt`** | `69,92%` | `89,72%` | `94,30%` | `62,26%` | `66,98%` | `1636,0` |
| **V2 · 🏆 `Tri-Arch 658M Ensemble` · Single** | **`658,2M`** | **`704×1280`** | **`66,93%`** | **`+10,77 đpt`** | **`70,53%`** | **`89,79%`** | **`94,35%`** | **`62,97%`** | **`67,54%`** | `1125,0` |
| **V2 · 🏆 `Tri-Arch 658M Ensemble` + Adaptive MS-TTA** | **`658,2M`** | **`704×1280`** | **`67,79%`** | **`+11,64 đpt`** | **`71,15%`** | **`89,96%`** | **`94,46%`** | **`64,43%`** | **`68,42%`** | `5079,3` |

---

## 2. Cơ Chế Cộng Hưởng Đa Kiến Trúc (Bằng Chứng Thực Nghiệm 3 Họ Độc Lập)

Ba kiến trúc được chọn độc lập hoàn toàn với Teacher `Mask2Former-Swin-Large` và bổ trợ chéo cực rõ trên 19 lớp:

| Họ kiến trúc (`w` tối ưu trên `dev`) | Điểm mạnh độc bản *(so với 2 họ còn lại)* | Thành tích đơn lẻ (TTA) |
|---|---|---:|
| **1. `SegFormer-B5 Native-HD`** *(Hierarchical MixViT · `w = 0,40`)* | Dẫn đầu **`wall` (`35,17%`)**, **`pole` (`60,47%`)**, **`motorcycle` (`73,37%`)**, **`train` (`5,80%`)**, **`snowy` (`61,93%`)**, **`night` (`52,91%`)** | `65,66%` |
| **2. `DINOv2-Large UPerNet`** *(Self-Supervised Foundation ViT · `w = 0,50`)* | Mô hình đơn mạnh nhất — dẫn đầu **`fence` (`50,82%`, `+9,09 đpt`!)**, **`rider` (`60,75%`, `+5,83 đpt`!)**, **`bicycle` (`63,07%`, `+4,21 đpt`!)**, **`bus` (`86,41%`)**, **`truck` (`55,30%`)**, **`sidewalk` (`70,47%`)**, **`Hoàng hôn` (`65,22%`)** | **`66,32%`** |
| **3. `ConvNeXt-Large UPerNet`** *(Pure Modern `7×7` CNN · `w = 0,10`)* | Dẫn đầu **`person` (`78,61%`)**, **`traffic sign` (`64,22%`)**, **`sky` (`95,48%`)**, **`Trời mưa` (`61,14%`, `+4,67 đpt` vs SegFormer!)**, và **`Ban đêm` Single (`52,77%`)** | `65,19%` |

### Các bước nhảy cộng hưởng nổi bật của **`Tri-Arch 658M + Adaptive MS-TTA`** (vượt CẢ 3 thành viên đơn trên **15/19 lớp**):
- **`bicycle`**: `58,86% / 63,07% / 60,36%` → **`67,26%`** (**`+4,19 đpt`** vượt mô hình đơn tốt nhất!)
- **`rider`**: `54,92% / 60,75% / 48,49%` → **`62,39%`** (**`+1,64 đpt`** vượt mô hình đơn tốt nhất!)
- **`train`**: `5,80% / 1,54% / 2,31%` → **`7,36%`** (**`+1,56 đpt`** vượt mô hình đơn tốt nhất!)
- **`traffic light`**: `64,70% / 63,64% / 64,70%` → **`66,26%`** (**`+1,56 đpt`**)
- **`traffic sign`**: `63,51% / 63,47% / 64,22%` → **`65,75%`** (**`+1,53 đpt`**)
- **`pole`**: `60,47% / 56,78% / 59,49%` → **`61,31%`** (**`+0,84 đpt`**)
- **`sidewalk`**: `68,36% / 70,47% / 68,43%` → **`71,19%`** (**`+0,72 đpt`**)
- **`person`**: `77,84% / 77,49% / 78,61%` → **`79,20%`** (**`+0,59 đpt`**)
- **Boundary F1 (@4 px)**: `61,83% / 62,26% / 60,37%` → **`64,43%`** (**`+2,17 đpt`** vượt mô hình đơn tốt nhất!)
- **Điều kiện thực tế**: Ban ngày **`68,05%`**, Quang đãng **`68,69%`**, Âm u **`65,48%`**, Trời mưa **`61,42%`**, Ban đêm **`53,15%`** (Single) / `53,06%` (TTA).

---

## 3. Khuyến Nghị Sử Dụng Theo Ngữ Cảnh Triển Khai

| Kịch bản sử dụng | Mô hình khuyến nghị | mIoU 19 lớp | FW-IoU / PixAcc | Tốc độ (RTX 3060) | Đường dẫn checkpoint |
|---|---|---:|---:|---:|---|
| **Độ chính xác tối đa *(báo cáo / offline)*** | **`Tri-Arch 658M + Adaptive MS-TTA`** | **`67,79%`** *(Canon `68,42%`)* | `89,96% / 94,46%` | `5,08 s/ảnh` | `checkpoints/studies/round2-tri-arch-658m/ensemble_658m/best` |
| **Cân bằng SOTA / tốc độ** | **`Tri-Arch 658M` (Single-Pass)** | **`66,93%`** *(Canon `67,54%`)* | `89,79% / 94,35%` | `1,13 s/ảnh` | `checkpoints/studies/round2-tri-arch-658m/ensemble_658m/best` |
| **Mô hình đơn mạnh nhất** | **`DINOv2-Large UPerNet` (Single / TTA)** | **`65,28%` / `66,32%`** | `89,72% / 94,30%` | `0,47 s / 1,64 s` | `checkpoints/studies/round2-tri-arch-658m/dinov2_large/best` |
| **Nhẹ & nhanh nhất *(84,6M)*** | **`SegFormer-B5 HD [pilot_1245]`** | **`64,77%` / `65,66%`** | `89,08% / 93,92%` | `0,39 s / 1,45 s` | `checkpoints/studies/segformer-b5-v3/pilot_1245/phase2_704x1280/best` |

---

## 4. Biểu Đồ & Ma Trận Nhầm Lẫn Vòng 2

![So sánh 19 lớp và điều kiện Vòng 2](per_class_comparison.png)

![Đường cong hội tụ 3 kiến trúc Vòng 2](training_curves.png)

![Ma trận nhầm lẫn 19x19 Tri-Arch 658M + Adaptive MS-TTA](confusion_matrix_best.png)
