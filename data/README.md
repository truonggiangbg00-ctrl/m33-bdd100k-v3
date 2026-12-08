# M33 v3 · Tài Liệu Quản Trị & Đánh Giá Dữ Liệu (`data/`)

> Tài liệu mô tả đầy đủ cấu trúc dữ liệu, hệ 19 lớp nhãn, kết quả **Phân tích Dữ liệu Khám phá (EDA)** trên toàn bộ **BDD100K 10K (`10.000` ảnh)**, **kiểm toán đối chiếu chuyên sâu bộ mask học viên `student_curated_v6_1250_cvat` (`1.245` ảnh) vs mask chính thức BDD100K**, cùng quy tắc khóa tập đánh giá **chống rò rỉ 3 lớp (`ID`, `SHA-256`, `Video Clip ID`)**.

---

## 1. Cấu Trúc Thư Mục `data/`

```text
data/
├── README.md                                  # (File này) Hồ sơ dữ liệu, EDA & kiểm toán đầy đủ
├── bdd100k/                                   # Bộ BDD100K 10K (sem_seg) gốc
│   ├── images/10k/
│   │   ├── train/                             # 7.000 ảnh RGB gốc (1280×720)
│   │   ├── val/                               # 1.000 ảnh RGB gốc (998 hợp lệ + 2 lỗi xoay)
│   │   └── test/                              # 2.000 ảnh RGB gốc (không có nhãn công khai)
│   └── labels/sem_seg/masks/
│       ├── train/                             # 7.000 mask chính thức (*_train_id.png, 0..18 & 255)
│       └── val/                               # 1.000 mask chính thức (*_train_id.png, dùng chấm điểm)
├── metadata/
│   └── val10k_tags.csv                        # 998 thẻ điều kiện Ngày/Đêm · Khô/Ướt · Thời tiết (kiểm duyệt trực quan 100%)
├── splits/
│   ├── bdd10k_val_locked.json                 # Tập Val khóa Canonical (200 dev + 798 eval, khớp SHA-256 v1/v2)
│   └── bdd10k_val_clip_safe.json              # Tập Val khóa Clip-Safe (199 dev + 799 eval, 0 clip trùng dev ∩ eval)
└── student_masks/
    ├── README_DROP_HERE.md                    # Hướng dẫn định dạng & lệnh QC nhanh cho bộ mask học viên
    └── student_masks/
        ├── student_curated_v6_1250_cvat/      # Bộ nhãn huấn luyện chính thức v6 (CVAT 1.1 · 1.245 mask)
        ├── student_curated_v6_1250_cvat.zip   # Bản nén gốc CVAT 1.1 của bộ v6
        └── v6_extra_images/                   # 165 ảnh bổ sung (150 ảnh Smart Copy-Paste + 15 ảnh 100k/train)
```

---

## 2. Không Gian Nhãn Chuẩn 19 Lớp (`m33/core/labels.py`)

Hệ thống tuân thủ nghiêm ngặt không gian nhãn **Cityscapes / BDD100K 19 lớp** (`0..18`) và **`255 = IGNORE (VOID)`**:

| ID | Lớp (EN) | Tên tiếng Việt | Tầng tần suất | Mã màu RGB | Ghi chú quy ước |
|---:|---|---|---|---|---|
| `0` | `road` | Mặt đường | `head` | `(128, 64, 128)` | Lòng đường xe chạy |
| `1` | `sidewalk` | Vỉa hè | `medium` | `(244, 35, 232)` | Tách rõ khỏi `road` tại mép bó vỉa |
| `2` | `building` | Công trình | `head` | `(70, 70, 70)` | Nhà cửa, cao ốc |
| `3` | `wall` | Tường | `medium` | `(102, 102, 156)` | Tường chắn, tường bao độc lập |
| `4` | `fence` | Hàng rào | `medium` | `(190, 153, 153)` | Hàng rào lưới/gỗ/sắt *(không gộp hộ lan cao tốc `255`)* |
| `5` | `pole` | Cột | `medium` | `(153, 153, 153)` | Cột đèn, cột biển báo, cột điện |
| `6` | `traffic light` | Đèn giao thông | `tail` | `(250, 170, 30)` | Vật thể nhỏ trọng yếu |
| `7` | `traffic sign` | Biển báo | `tail` | `(220, 220, 0)` | Gồm cả mặt trước & mặt sau biển báo |
| `8` | `vegetation` | Cây cối | `head` | `(107, 142, 35)` | Cây xanh, bụi rậm |
| `9` | `terrain` | Địa hình | `medium` | `(152, 251, 152)` | Bãi cỏ, đất ven đường |
| `10` | `sky` | Bầu trời | `head` | `(70, 130, 180)` | Bầu trời thoáng |
| `11` | `person` | Người đi bộ | `medium` | `(220, 20, 60)` | Người đi bộ, người đứng |
| `12` | `rider` | Người lái xe 2 bánh | `tail` | `(255, 0, 0)` | Người ngồi trên xe đạp/xe máy |
| `13` | `car` | Ô tô | `head` | `(0, 0, 142)` | Xe con, SUV, van |
| `14` | `truck` | Xe tải | `medium` | `(0, 0, 70)` | Hiệu chuẩn Mỹ: gồm xe tải, rơ-moóc & bán tải Mỹ |
| `15` | `bus` | Xe buýt | `medium` | `(0, 60, 100)` | Xe buýt đô thị / liên tỉnh |
| `16` | `train` | Tàu hỏa / Tàu điện | `tail` | `(0, 80, 100)` | Tàu điện, light-rail, subway, cable-car |
| `17` | `motorcycle` | Xe máy | `tail` | `(0, 0, 230)` | Xe máy, mô tô |
| `18` | `bicycle` | Xe đạp | `tail` | `(119, 11, 32)` | Xe đạp |
| `255` | `IGNORE` | Vùng bỏ qua | `void` | `(0, 0, 0)` | Nắp capo, cầu vượt, đường hầm, hộ lan, viền biên mờ |

---

## 3. EDA Toàn Bộ Bộ Dữ Liệu Gốc BDD100K 10K (`10.000` Ảnh)

Nguồn số liệu gốc: [eda_report.md](../reports/eda/eda_report.md) · [eda_summary.json](../reports/eda/eda_summary.json) · [per_class_stats.csv](../reports/eda/per_class_stats.csv).

### 3.1. Kiểm kê toàn vẹn & Rò rỉ chuỗi video (`clip_id = id.split('-')[0]`)

| Tập dữ liệu | Ảnh RGB | Mask GT | Clip video duy nhất | Ảnh hỏng | Lệch size (`≠1280×720`) | Lệch EXIF | Lệch size ảnh–mask |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10k/train` | 7.000 | 7.000 | 6.100 | 0 | 4 | 0 | **4** |
| `10k/val` | 1.000 | 1.000 | 710 | 0 | 2 | 0 | **2** (`80a9e37d`, `9342e334`) |
| `10k/test` | 2.000 | 0 | 1.816 | 0 | 4 | 0 | 0 |

- **Phát hiện quan trọng về rò rỉ chuỗi video trong bộ 10K gốc**:
  - Có **35 clip video trùng nhau giữa `10k/train` và `10k/val`** (ảnh hưởng **39 ảnh** trong `10k/train`) và **16 clip** trùng giữa `10k/train` và `10k/test` (`0` clip trùng giữa `val` và `test`).
  - Toàn bộ 35 clip giao nhau này đều đã được loại bỏ khỏi bộ huấn luyện `v6` (`0` rò rỉ) và bị chặn cứng trong hàm `verify_zero_leakage()`.

### 3.2. Phân phối 19 lớp & Mức độ mất cân bằng

- **Tỷ lệ mất cân bằng pixel `Max / Min`**: **`1.566,4×`** trên `10k/train` (`road 26,47%` vs `train 0,017%`) và **`2.187,0×`** trên `10k/val`.
- **Tỷ trọng 3 tầng (`10k/train`)**: **Head (`5` lớp) = `90,28%`** · **Medium (`8` lớp) = `8,95%`** · **Tail/Rare (`6` lớp) = `0,77%`**.
- **Tỷ lệ `IGNORE (255)` trung bình**: `10k/train` = **`18,72%`** (trung vị `16,15%`) · `10k/val` = **`13,64%`**.

| ID | Lớp | Tầng | Train Pixel (%) | Train Ảnh (%) | Val Pixel (%) | Val Ảnh (%) |
|---:|---|---|---:|---:|---:|---:|
| 0 | `road` | head | 26,467% | 98,2% (6.877) | 25,011% | 99,2% (992) |
| 1 | `sidewalk` | medium | 2,501% | 66,7% (4.667) | 2,374% | 73,2% (732) |
| 2 | `building` | head | 16,309% | 88,4% (6.189) | 17,234% | 89,3% (893) |
| 3 | `wall` | medium | 0,589% | 15,4% (1.077) | 0,412% | 11,9% (119) |
| 4 | `fence` | medium | 1,267% | 30,6% (2.140) | 0,932% | 24,1% (241) |
| 5 | `pole` | medium | 1,136% | 95,0% (6.648) | 1,122% | 96,2% (962) |
| 6 | `traffic light` | tail | 0,221% | 47,1% (3.294) | 0,157% | 53,0% (530) |
| 7 | `traffic sign` | tail | 0,418% | 75,3% (5.271) | 0,267% | 77,7% (777) |
| 8 | `vegetation` | head | 16,237% | 91,7% (6.421) | 17,863% | 95,9% (959) |
| 9 | `terrain` | medium | 1,268% | 36,6% (2.563) | 1,055% | 38,3% (383) |
| 10 | `sky` | head | 21,286% | 94,8% (6.635) | 20,826% | 97,8% (978) |
| 11 | `person` | medium | 0,309% | 34,7% (2.429) | 0,286% | 37,8% (378) |
| 12 | `rider` | tail | 0,025% | 5,1% (359) | 0,011% | 3,9% (39) |
| 13 | `car` | head | 9,981% | 97,3% (6.810) | 10,484% | 97,1% (971) |
| 14 | `truck` | medium | 1,195% | 30,5% (2.138) | 1,176% | 33,2% (332) |
| 15 | `bus` | medium | 0,682% | 15,0% (1.050) | 0,728% | 13,6% (136) |
| 16 | `train` | tail | 0,017% | 0,7% (47) | 0,014% | 0,7% (7) |
| 17 | `motorcycle` | tail | 0,030% | 3,8% (266) | 0,027% | 4,2% (42) |
| 18 | `bicycle` | tail | 0,063% | 6,4% (445) | 0,018% | 4,5% (45) |

![Phân phối 19 lớp BDD100K 10K](../reports/eda/class_distribution.png)

### 3.3. Phân phối điều kiện ánh sáng, mặt đường & thời tiết
- **Tập Val (`998` ảnh hợp lệ trong `metadata/val10k_tags.csv`)**:
  - Ánh sáng (`timeofday`): `day = 923` (`92,5%`) · `other = 42` (`4,2%`) · `night = 33` (`3,3%`).
  - Mặt đường (`surface`): `dry = 895` (`89,7%`) · `wet = 103` (`10,3%`).
  - Thời tiết (`weather`): `clear = 580` (`58,1%`) · `overcast = 271` (`27,2%`) · `snowy = 90` (`9,0%`) · `rainy = 57` (`5,7%`).
- **Phân phối độ sáng (`Luminance 0–255`)**: đồng nhất giữa `10k/train` (tối `< 65`: `365` ảnh, hoàng hôn `65–95`: `2.048`, sáng `>= 95`: `4.587`), `10k/val` (`mean = 99,99`, tối `< 65`: `50` ảnh) và `10k/test`.

![Điều kiện môi trường 10K Val](../reports/eda/val_conditions.png)

![So sánh phân phối độ sáng Train / Val / Test](../reports/eda/brightness_profile.png)

---

## 4. Bộ Dữ Liệu Huấn Luyện Học Viên `student_curated_v6_1250_cvat` (`1.245` Ảnh)

### 4.1. Nguồn gốc & Quy trình Data-Centric 5 tầng
Bộ nhãn `student_curated_v6_1250_cvat` + `v6_extra_images` được xây dựng hoàn toàn **không sao chép nhãn gốc `10k/train` của BDD100K**, theo 5 tầng kiểm soát chất lượng:
1. **Tuyển chọn & Khử trùng lặp (`Hygiene & Dedupe`)**: chọn tối đa `1` khung hình/video độc lập (`1.095` video thực từ `10k/train`, `10k/test` và `100k/train`), loại ảnh xoay lỗi và nắp capo che `> 22%`, khóa chặt `0%` trùng ID/Clip/SHA-256 với `998` ảnh Val.
2. **Đồng thuận kép Super-Res (`832×1472 + HFlip-TTA`) & Hiệu chuẩn Mỹ (`US-Ontology`)**: hợp nhất hai chuyên gia `Mask2Former-Swin-L` (`Cityscapes 19` × `Mapillary 65`), gộp `Semi-Trailer` + bán tải Mỹ vào `truck`, khôi phục `wall`, giữ cả mặt trước/sau `traffic sign`, và đặt vùng biên bất đồng về `255 IGNORE`.
3. **Kiểm duyệt bằng mắt (`Visual QA`) & Khóa chống nhiễu tàu giả**: duyệt mắt 100% ứng viên lớp siêu hiếm `train`, loại ~65% cảnh nhầm xe tải/bus/cầu vượt + 5 khung hình lỗi biên, giữ đúng **`23` video tàu thật sắc nét** và khóa cứng `train = 0` trên `1.072` cảnh phố còn lại (*Zero-False-Positive Train Lock*).
4. **Smart Copy-Paste phối cảnh mặt đường (`+150` ảnh `aug_cp_*`)**: tách trước `1.095` ảnh thực thành `985 real_train` + `110 real_dev` (`seed=33`); chỉ cắt đối tượng hiếm từ `985 real_train` (`0%` rò rỉ sang `dev` hoặc `val`), phóng/thu theo đường chân trời (`horizon = 0,32`), ép chạm mặt đường (`ground >= 42%`, `sky <= 20%`), giữ nguyên khối cụm `(rider + xe)` tách riêng với xe đỗ, khóa chống đè `forbidden_mask`, bóng đổ tiếp đất + làm mềm viền alpha `2 px`.
5. **Kiểm toán hậu kỳ độc lập**: đối chiếu `read-only` sau khi đóng băng trên toàn bộ `869` ảnh `10k/train` có GT chính thức.

### 4.2. Cấu trúc 4 nguồn ảnh trong bộ `v6` (`1.245` ảnh)

| Nguồn ảnh | Số ảnh | Tỷ trọng (%) | Độ phủ TB (%) | Độ sáng TB (Luma) | Vai trò chính |
|---|---:|---:|---:|---:|---|
| `10K Train` (có GT chính thức) | **869** | 69,8% | 89,08% | 95,5 | Nền thực chính + tập đối chiếu hậu kỳ |
| `10K Test` (ảnh thật) | **211** | 16,9% | 90,19% | 104,4 | Mở rộng đa dạng cảnh đường phố & lớp hiếm |
| `Extra aug_cp` (Copy-Paste) | **150** | 12,0% | 87,05% | 97,6 | Bơm mẫu `train` (`+55`), `rider`, `motorcycle`, `bicycle` |
| `Extra ảnh thật` (ngoài 10K) | **15** | 1,2% | 87,47% | 102,5 | Bổ sung video `train` thật từ `100k/train` |
| **Tổng cộng** | **1.245** | **100,0%** | **89,01%** | **97,4** | **Đủ `19 / 19` lớp (`>= 78` ảnh/lớp)** |

![Cấu trúc nguồn dữ liệu và đóng góp vào các lớp hiếm](../reports/eda/student_vs_bdd100k/student_source_composition.png)

---

## 5. Đánh Giá & Đối Chiếu Chuyên Sâu: Mask Học Viên (`v6`) vs Mask Chính Thức BDD100K

Nguồn số liệu gốc: [student_vs_bdd100k_report.md](../reports/eda/student_vs_bdd100k/student_vs_bdd100k_report.md) · [student_vs_bdd100k_per_class.csv](../reports/eda/student_vs_bdd100k/student_vs_bdd100k_per_class.csv) · [student_vs_bdd100k_summary.json](../reports/eda/student_vs_bdd100k/student_vs_bdd100k_summary.json).

### 5.1. Tổng hợp chỉ số kiểm toán (trên `869` ảnh `10k/train` khớp GT chính thức)

| Chỉ số kiểm toán | Kết quả | Đánh giá |
|---|---:|---|
| Tổng ảnh hợp lệ / Ảnh khớp GT / Thiếu & Rỗng | **`1.245`** / **`869`** / **`0` & `0`** | Khớp ảnh 100%, không có mask hỏng |
| **Kiểm tra rò rỉ sang `10k/val` (3 lớp)** | **`0` ID · `0` SHA-256 · `0` clip** | Tuyệt đối sạch (`train ∩ val = 0`) |
| Độ phủ pixel có nhãn (`!= 255`) | Toàn bộ **`89,01%`** · Khớp GT: **HV `89,08%` vs GT `85,31%`** | Chỉ bỏ sót `1,11%` trên GT có nhãn |
| **Trung vị khớp pixel / Pixel Accuracy** | **`94,8%`** / **`92,32%`** | `82%` số ảnh đạt độ khớp `>= 90%` |
| **mIoU toàn ảnh (19 lớp)** | **`61,83%`** | Tính cả pixel bỏ sót `255` là miss |
| **mIoU vùng học viên đã vẽ (19 lớp / 18 lớp khác `train`)** | **`62,57%`** / **`66,05%`** | mAcc = `73,19%` · **Head `89,0%` · Med `59,1%` · Tail `45,2%`** |
| **Boundary F1 (@4 px — độ sắc đường biên)** | **Mean `63,33%` · Micro `74,72%`** | Đường biên rất sắc nét ngay cả ở vật thể mảnh (`pole 79,3%`, `person 75,5%`) |

### 5.2. Bảng đối chiếu chi tiết 19 lớp

| Lớp | Tầng | Tổng ảnh HV (`1.245`) | Pixel HV toàn bộ (%) | Lệch DT trên `869` ảnh khớp | IoU toàn ảnh | IoU vùng vẽ | Prec | Rec | BF1 @4px | Bỏ sót 255 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `road` | head | 1.245 | 25,482% | +0,8% | 90,5% | **92,9%** | 96,6% | 96,1% | 82,6% | 2,7% |
| `sidewalk` | medium | 1.212 | 3,019% | +5,0% | 64,6% | **65,4%** | 81,0% | 77,3% | 69,3% | 1,6% |
| `building` | head | 1.234 | 22,688% | +6,6% | 86,3% | **86,8%** | 93,2% | 92,6% | 73,9% | 0,6% |
| `wall` | medium | 558 | 0,582% | +74,3% | 35,5% | **36,0%** | 52,0% | 53,9% | 34,7% | 2,0% |
| `fence` | medium | 835 | 1,356% | +20,5% | 49,5% | **50,0%** | 69,6% | 64,0% | 44,4% | 1,4% |
| `pole` | medium | 1.239 | 1,362% | +8,9% | 48,8% | **49,4%** | 68,2% | 64,3% | 79,3% | 1,6% |
| `traffic light` | tail | 898 | 0,209% | −17,7% | 47,6% | **47,9%** | 74,6% | 57,2% | 72,9% | 0,7% |
| `traffic sign` | tail | 1.170 | 0,464% | +34,1% | 55,8% | **56,4%** | 74,8% | 69,6% | 67,2% | 1,2% |
| `vegetation` | head | 1.213 | 15,143% | +8,1% | 83,2% | **83,5%** | 88,6% | 93,6% | 68,7% | 0,4% |
| `terrain` | medium | 547 | 0,686% | +3,2% | 47,6% | **48,9%** | 68,4% | 63,2% | 49,9% | 3,4% |
| `sky` | head | 1.214 | 14,884% | −0,1% | 91,1% | **91,6%** | 96,7% | 94,5% | 85,4% | 0,6% |
| `person` | medium | 967 | 0,577% | +15,5% | 69,9% | **70,7%** | 79,1% | 86,9% | 75,5% | 1,4% |
| `rider` | tail | 450 | 0,139% | −0,8% | 53,3% | **53,6%** | 71,1% | 68,5% | 65,9% | 0,7% |
| `car` | head | 1.235 | 10,358% | +5,0% | 89,2% | **90,1%** | 93,3% | 96,4% | 82,4% | 1,1% |
| `truck` | medium | 614 | 1,385% | +3,6% | 73,1% | **73,6%** | 88,0% | 81,8% | 62,4% | 0,8% |
| `bus` | medium | 394 | 1,083% | +2,6% | 76,9% | **78,6%** | 87,0% | 89,1% | 70,3% | 2,4% |
| `train` | tail | **78** | 0,223% | −97,3%* | 0,0%* | **0,0%*** | 0,0%* | 0,0%* | 0,0%* | 1,6% |
| `motorcycle` | tail | 373 | 0,185% | +14,4% | 62,3% | **63,0%** | 78,8% | 75,8% | 58,5% | 1,2% |
| `bicycle` | tail | 543 | 0,176% | +17,1% | 49,6% | **50,6%** | 68,4% | 66,0% | 59,9% | 2,4% |

*\*Giải thích lớp `train`: trong quy trình v6, quy tắc **Zero-False-Positive Train Lock** cố ý khóa cứng `train = 0` trên các cảnh phố `10k/train` không nằm trong `23` video tàu đã duyệt mắt (phần lớn `78` mẫu tàu sạch nằm ở nguồn `10k/test`, `100k/train` và `+55` `aug_cp` không có GT công khai). Do đó IoU đối chiếu trên `869` ảnh `10k/train` bằng `0%` là hệ quả trực tiếp của khóa chống dương tính giả, không phải do bộ dữ liệu thiếu mẫu `train`.*

![So sánh phân phối 19 lớp và độ lệch diện tích](../reports/eda/student_vs_bdd100k/student_vs_official_distribution.png)

![So sánh IoU vùng lõi vs Boundary F1 và Precision-Recall](../reports/eda/student_vs_bdd100k/student_quality_per_class.png)

### 5.3. Ma trận nhầm lẫn `19×19` & Top cặp sai khác hệ thống

![Ma trận nhầm lẫn 19x19](../reports/eda/student_vs_bdd100k/student_confusion_matrix.png)

Các cặp sai khác lớn nhất trên `869` ảnh khớp GT:
- `traffic light` → `building` (`33,9%`, đèn gắn sát mặt tiền nhà) · `wall` → `fence` (`17,7%`) / `building` (`15%`).
- `pole` → `building` (`14,9%`, `1,29M` px) · `sidewalk` → `road` (`14,0%`, `2,79M` px) · `terrain` → `sidewalk` (`13,0%`) / `vegetation` (`10,9%`).
- `rider` → `car` (`16%`) · `truck` → `car` (`11,6%`, `1,13M` px) · `fence` → `building` (`10,9%`) / `wall` (`9,5%`).

### 5.4. Chất lượng theo điều kiện ánh sáng & Giải phẫu vùng `IGNORE (255)`

| Nhóm độ sáng ảnh | Tổng ảnh `v6` | Ảnh khớp GT | Độ phủ TB (%) | Độ khớp TB (%) | mIoU vùng vẽ | Boundary F1 @4px |
|---|---:|---:|---:|---:|---:|---:|
| Tối / Đêm (`luma < 65`) | 85 | 79 | 89,8% | 89,2% | **56,14%** | 52,45% |
| Hoàng hôn / Âm u (`65–95`) | 440 | 314 | 88,7% | 92,7% | **63,05%** | 62,88% |
| Ban ngày sáng (`>= 95`) | 720 | 476 | 89,2% | 92,5% | **63,24%** | 64,93% |

- **Giải phẫu vùng `IGNORE (255)` (trên `869` ảnh khớp GT)**: **`84,20%`** cùng có nhãn · **`9,80%`** cùng `255` · chỉ **`1,11%`** học viên để `255` trên vùng GT có nhãn (`55,1%` nằm ở viền `road`/nắp capo) · **`4,88%`** học viên gán nhãn trên vùng GT để `255`.

![Phân tán từng ảnh và chất lượng theo độ sáng](../reports/eda/student_vs_bdd100k/student_per_image_and_lighting.png)

![Giải phẫu vùng IGNORE 255](../reports/eda/student_vs_bdd100k/student_ignore_anatomy.png)

### 5.5. Kiểm chứng trực quan 4 cột (Phát hiện lỗi nhãn gốc crowdsourcing của UC Berkeley)

Soi trực tiếp các ảnh có độ khớp thấp nhất (`18,0%` và `24,9%`) xác nhận **lỗi nằm ở nhãn gốc crowdsourcing của BDD100K 10K**, trong khi mask `v6` phân đoạn chính xác:
- **`317a1020-b46b158b`** *(khớp `18,0%`)*: GT gốc BDD100K tô nhầm **toàn bộ mặt đường và tòa nhà thành `vegetation` (xanh lá)**; mask `v6` gán đúng `road`, `building`, `sidewalk`, `person`, `bicycle`.
- **`0540f550-72c78702`** *(khớp `24,9%`)*: GT gốc BDD100K tô nhầm **mặt đường thành `car`** và **tán cây thành `building`**; mask `v6` gán đúng hoàn toàn.
- **`2b923350-d824c179`** *(ban đêm tuyết, `Luma=40,8`, khớp `99,3%`, `BF1 91,7%`)*: mask `v6` phủ tới `90,9%` (GT chỉ phủ `41,3%`) và khớp gần như tuyệt đối trên phần chồng lấn.

![Lỗi nhãn gốc BDD100K trên 317a1020-b46b158b](../reports/eda/student_vs_bdd100k/previews/worst_317a1020-b46b158b.png)

![Lỗi nhãn gốc BDD100K trên 0540f550-72c78702](../reports/eda/student_vs_bdd100k/previews/worst_0540f550-72c78702.png)

![Ảnh ban đêm tuyết 2b923350-d824c179 — khớp 99.3%, BF1 91.7%](../reports/eda/student_vs_bdd100k/previews/best_2b923350-d824c179.png)

---

## 6. Tập Val Khóa & Chống Rò Rỉ 3 Lớp (`data/splits/`)

| Chế độ phân tập | File khóa | `dev` | `eval` | Eval SHA-256 | Rò rỉ `train ↔ eval` | Ghi chú sử dụng |
|---|---|---:|---:|---|---|---|
| **Canonical Split** *(đối chiếu v1/v2)* | `splits/bdd10k_val_locked.json` | 200 | **798** | `b6715d8f11b9a1d8...` | `0` ID · `0` SHA · `0` clip | Khớp 100% tập 798 Eval của v1/v2 (`13` clip chung giữa `dev/eval`) |
| **Clip-Safe Split** *(nghiêm ngặt)* | `splits/bdd10k_val_clip_safe.json` | 199 | **799** | `0fa6943db71dc4c5...` | `0` ID · `0` SHA · `0` clip | **0 clip chung** giữa `dev` và `eval` |
| **Full 998 Val** *(đối chiếu v5/v6 SOTA)* | `splits/bdd10k_val_locked.json` (`all_rows`) | `110` *(tách từ 1.095 ảnh thực)* | **998** | `c8adcbe0f759a70a...` | `0` ID · `0` SHA · `0` clip | Cần tách `110 real_dev` đúng theo quy tắc `v6` để `150 aug_cp` không chạm `dev` |

---

## 7. Lệnh Tái Lập Toàn Bộ Kiểm Định & Biểu Đồ Dữ Liệu

Chạy từ thư mục gốc `d:\VisualCode\m33-bdd100k-v3`:

```powershell
# 1. Chạy toàn bộ Unit Tests kiểm tra hợp đồng dữ liệu & Zero-Leakage 3 lớp
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -m unittest discover -s tests -p "test_*.py" -v

# 2. Chạy lại toàn bộ EDA 10K + đối chiếu bộ student_curated_v6_1250_cvat (xuất 9 biểu đồ + 8 ảnh 4 cột)
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_eda.py

# 3. Khóa lại 2 bộ Val Split & kiểm chứng SHA-256
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\build_locked_split.py

# 4. Kiểm toán nhanh một gói mask học viên mới bất kỳ
D:\VisualCode\.venv\Scripts\python.exe -X utf8 -B -u scripts\audit_masks.py --student-masks "<duong_dan_cvat>" --student-images "<duong_dan_extra_images>"
```
