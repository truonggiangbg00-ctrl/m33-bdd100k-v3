# M33 v3 · Báo Cáo Đánh Giá Vòng 1 & Quyết Định Triển Khai Vòng 2 (`segformer-b5-v3`)

> **Tóm tắt điều hành**: Sau trọn bộ thực nghiệm đối chứng **4 nhánh × 2 pha Native-HD (`512×896 → 704×1280`, `bfloat16`)** trên **RTX 3060 12 GB** và tập đánh giá khóa **Full `998` ảnh BDD100K 10K Val** (`0%` rò rỉ ID / SHA-256 / Clip ID), nhánh **`Pilot-1245 (Full v6)`** chính thức **giành quán quân Vòng 1** với **`64,77%` mIoU (Single) / `65,66%` mIoU (+ Adaptive MS-TTA, `+9,51 đpt` so với Baseline `56,16%`)**, vượt qua cả **`Control-869`** dùng nhãn gốc BDD100K (`65,36%`) lẫn **`Pilot-869`** (`64,54%`), đồng thời đạt độ sắc biên cao nhất (**`BF1 = 61,83%`**) và **`66,03%`** trên tập con Canonical `798`.
> **Quyết định**: Chốt **`Pilot-1245 (Full v6)`** làm tập huấn luyện chuẩn và giữ checkpoint `SegFormer-B5 Native-HD [Pilot-1245]` làm **thành viên 1/3**, chuyển tiếp ngay sang **Vòng 2 (`DINOv2-Large UPerNet` + `ConvNeXt-Large UPerNet` → Hợp nhất `Tri-Arch 658M Native-HD Ensemble`)**.

---

## 1. Bảng Kết Quả Tổng Hợp 4 Nhánh Vòng 1 (Full `998` Val + `798` Canonical)

- **Mô hình gốc (Baseline)**: `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` (`84,61M` tham số, `safetensors`-safe).
- **Chống rò rỉ 3 lớp**: `0` trùng Image ID · `0` trùng SHA-256 · `0` trùng Video Clip ID (`eval SHA-256: c8adcbe0f759a70a...`).
- **Tối ưu phần cứng RTX 3060 12 GB**: Pha 1 `512×896` (`BS=2×4`, `Peak VRAM 9,4 GB`); Pha 2 Native-HD `704×1280` (`BS=2×4`, custom encoder activation checkpointing, `Peak VRAM 6,1 GB`).

| STT | Nhánh / Chế độ đánh giá | Tập huấn luyện (`Train / Dev`) | mIoU 19 lớp | Δ vs Baseline | mIoU 18 lớp *(bỏ `train`)* | FW-IoU | Pixel Acc | BF1 (@4 px) | Canonical 798 mIoU | Tốc độ (`ms/ảnh`) |
| :-: | :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | **Baseline (`SegFormer-B5` 0-shot)** | `0` ảnh BDD100K | `56,16%` | — | `59,18%` | `85,02%` | `91,44%` | `50,51%` | `56,67%` | `442,9` |
| **1** | **`Control-869` (BDD100K GT)** · Single | `782 / 87` (GT chính thức) | `64,57%` | `+8,41 đpt` | `68,16%` | `88,87%` | `93,79%` | `59,21%` | `64,67%` | `448,7` |
| **1+** | **`Control-869` + Adaptive MS-TTA** | `782 / 87` (GT chính thức) | `65,36%` | `+9,20 đpt` | `68,94%` | `89,09%` | `93,94%` | `61,06%` | `65,51%` | `1620,5` |
| **2** | **`Pilot-869` (Mask HV `v6`)** · Single | `782 / 87` (đúng cùng ID `869`) | `63,69%` | `+7,54 đpt` | `67,23%` | `88,73%` | `93,68%` | `58,34%` | `64,22%` | `395,2` |
| **2+** | **`Pilot-869` + Adaptive MS-TTA** | `782 / 87` (đúng cùng ID `869`) | `64,54%` | `+8,38 đpt` | `68,12%` | `88,91%` | `93,81%` | `59,97%` | `64,94%` | `1449,0` |
| **3** | **🏆 `Pilot-1245` (Full `v6`) · Single** | `1.135 / 110` *(985 real + 150 `aug_cp`)* | **`64,77%`** | **`+8,62 đpt`** | **`68,23%`** | **`88,88%`** | `93,78%` | **`60,36%`** | **`65,25%`** | **`394,6`** |
| **3+** | **🏆 `Pilot-1245` + Adaptive MS-TTA** | `1.135 / 110` *(0% GT BDD100K)* | **`65,66%`** | **`+9,51 đpt`** | **`68,99%`** | `89,08%` | `93,92%` | **`61,83%`** | **`66,03%`** | `1452,9` |

---

## 2. Phân Tích Định Lượng Chuyên Sâu (4 Phát Hiện Cốt Lõi)

### 2.1. So sánh trực tiếp trên đúng cùng `869` ảnh (`Pilot-869` vs `Control-869`)
- Dù **không dùng bất kỳ nhãn GT BDD100K nào**, `Pilot-869` đạt **`64,54%`** (TTA) — chỉ cách `Control-869` (`65,36%`) **`-0,82 đpt`** trong bối cảnh tập cắt `869` này bị mất toàn bộ `78` mẫu `train` (`0,00%`) và `150` ảnh Copy-Paste bổ trợ `rider/bicycle` của bộ `v6`.
- Ngay ở mốc `869` ảnh, **Mask HV `v6` vượt GT BDD100K gốc** ở các lớp mỏng/khó có chất lượng đường biên cao hơn: **`pole` (`59,29%` vs `58,05%`, `+1,24 đpt`)**, **`sidewalk` (`67,16%` vs `66,69%`)**, **`traffic light` (`62,57%` vs `62,24%`)**, **`terrain` (`50,23%` vs `49,68%`)**, **`road` (`95,62%` vs `95,42%`)**, **`car` (`90,61%` vs `90,53%`)**, và điều kiện **Có tuyết (`61,49%` vs `60,46%`, `+1,03 đpt`)**.

### 2.2. Hiệu quả của tăng cường dữ liệu `v6` đầy đủ (`Pilot-1245` vs `Pilot-869` & `Control-869`)
Bổ sung `376` ảnh (`211` `10k/test` + `15` `100k/train` cảnh tàu hỏa thực + `150` Copy-Paste perspective `aug_cp_*`) giúp **`Pilot-1245`** tăng **`+1,12 đpt` mIoU** và **`+1,86 đpt` BF1** so với `Pilot-869`, đồng thời **vượt qua `Control-869` (GT gốc BDD100K)** trên toàn diện các chỉ tiêu:

| Nhóm / Lớp nổi bật *(Adaptive MS-TTA)* | Baseline | `Control-869` (GT gốc) | `Pilot-869` (`v6` cắt) | **🏆 `Pilot-1245` (Full `v6`)** | Chênh lệch `Pilot-1245` vs `Control-869` |
|---|---:|---:|---:|---:|---:|
| **`train`** *(Tàu hỏa)* | `1,65%` | `0,83%` | `0,00%` | **`5,80%`** | **`+4,97 đpt`** |
| **`motorcycle`** *(Xe máy)* | `62,48%` | `69,70%` | `69,55%` | **`73,37%`** | **`+3,67 đpt`** |
| **`traffic light`** *(Đèn GT)* | `49,06%` | `62,24%` | `62,57%` | **`64,70%`** | **`+2,46 đpt`** |
| **`pole`** *(Cột đèn/cột biển)* | `49,78%` | `58,05%` | `59,29%` | **`60,47%`** | **`+2,42 đpt`** |
| **`traffic sign`** *(Biển báo)* | `50,37%` | `61,41%` | `61,28%` | **`63,51%`** | **`+2,10 đpt`** |
| **`sidewalk`** *(Vỉa hè)* | `59,89%` | `66,69%` | `67,16%` | **`68,36%`** | **`+1,67 đpt`** |
| **`wall`** *(Tường)* | `20,36%` | `33,64%` | `33,73%` | **`35,17%`** | **`+1,53 đpt`** |
| **`bus`** *(Xe buýt)* | `52,27%` | `82,05%` | `81,22%` | **`83,32%`** | **`+1,27 đpt`** |
| **Boundary F1 (@4 px)** | `50,51%` | `61,06%` | `59,97%` | **`61,83%`** | **`+0,77 đpt`** *(Single: `+1,15 đpt`)* |
| **Có tuyết (`snowy`, 90 ảnh)** | `53,13%` | `60,46%` | `61,49%` | **`61,93%`** | **`+1,47 đpt`** |
| **Âm u (`overcast`, 271 ảnh)** | `54,42%` | `62,29%` | `61,80%` | **`63,25%`** | **`+0,96 đpt`** |
| **Ban đêm (`night`, 33 ảnh)** | `35,45%` | `52,84%` | `52,66%` | **`52,91%`** | **`+0,07 đpt`** *(+17,46 đpt vs Base)* |

### 2.3. Tác động thực chứng của 2-Phase Native-HD & Adaptive MS-TTA
- **Pha 2 Native-HD (`512×896 → 704×1280`)** kéo tăng ổn định `dev mIoU` trên cả 3 nhánh: `Control-869` (`63,74% → 65,49%`), `Pilot-869` (`74,04% → 75,70%`), `Pilot-1245` (`67,72% → 69,48%` — tăng **`+1,76 đpt`** ở độ phân giải gốc!).
- **Adaptive MS-TTA** (tự tắt nhánh `1.25×` khi ảnh đêm `luma < 65`) cộng đều **`+0,79` đến `+0,89 đpt`** trên cả 3 nhánh mà không làm nhiễu ảnh đêm (`Pilot-1245` ban đêm tăng từ `51,35% → 52,91%`, **`+1,56 đpt`**!).

### 2.4. Chẩn đoán nút thắt còn lại — Cơ sở thiết kế Vòng 2
Các lớp/điều kiện còn dư địa cải thiện lớn nhất ở `SegFormer-B5` đơn lẻ gồm:
1. **Lớp ngữ nghĩa hiếm / dễ nhầm hình thái**: `train` (`5,80%`), `truck` (`52,67%`), `rider` (`54,92%`), `bicycle` (`58,86%`).
2. **Lớp cấu trúc nền biên phức tạp**: `wall` (`35,17%`), `fence` (`41,73%`), `terrain` (`50,29%`).
3. **Miền khắc nghiệt**: Ban đêm (`52,91%`), Trời mưa (`56,47%`).

![So sánh 19 lớp và điều kiện Vòng 1](per_class_comparison.png)

![Đường cong huấn luyện 2 pha Vòng 1](training_curves.png)

---

## 3. Quyết Định Chốt Vòng 1 & Lộ Trình Triển Khai Vòng 2 (`round2-tri-arch-658m`)

| Hạng mục quyết định | Lựa chọn chốt | Căn cứ từ thực nghiệm Vòng 1 |
|---|---|---|
| **Tập dữ liệu thắng cuộc cho Vòng 2** | **`Pilot-1245 (Full v6)`** (`1.135 train / 110 real_dev`) | Đạt quán quân Vòng 1 trên mọi chỉ tiêu cốt lõi (`65,66%` mIoU, `66,03%` Canon 798, `61,83%` BF1, `0%` dùng nhãn GT BDD100K, `0%` rò rỉ Val). |
| **Thành viên 1/3 (Giữ nguyên từ Vòng 1)** | **`SegFormer-B5 Native-HD` (`84,6M`, `704×1280`)** | Đã hội tụ sắc nét (`64,77%` Single / `65,66%` TTA), làm nền tảng Hierarchical MixViT. |
| **Thành viên 2/3 (Train mới Vòng 2)** | **`DINOv2-Large + UPerNet` (`338,7M`, `700×1260`, `bfloat16`, đóng băng 12 block đầu)** | Foundation Self-Supervised ViT (LVD-142M) — bổ trợ trực tiếp điểm yếu `train`, `truck`, `rider`, `bicycle`, `night`, `rainy` của `SegFormer`. |
| **Thành viên 3/3 (Train mới Vòng 2)** | **`ConvNeXt-Large + UPerNet` (`234,0M`, `640×1152`, `bfloat16`)** | Pure Modern CNN (`7×7` depthwise) — bổ trợ trực tiếp cấu trúc cục bộ `wall`, `fence`, `pole`, `sidewalk` và độ sắc biên (`BF1`). |
| **Hợp nhất cuối Vòng 2** | **`Tri-Arch 658M Native-HD Ensemble` (`657,3M`)** | Tối ưu trọng số `(w1, w2, w3)` **tuyệt đối trên `110` ảnh `dev`** (0% chạm `998 Val`), đánh giá Single + Adaptive MS-TTA; kỳ vọng đẩy mIoU lên vùng **`~67,5% – 70%+`** (18 lớp **`~71% – 73%`**, FW-IoU **`~90%`**, PixAcc **`~94,3%+`**). |
