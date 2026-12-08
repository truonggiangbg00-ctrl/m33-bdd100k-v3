# M33 v3 · Báo Cáo Phân Tích Dữ Liệu Khám Phá (EDA — BDD100K 10K)

## 1. Kiểm kê toàn vẹn dữ liệu

| Tập dữ liệu | Ảnh | Mask chính thức | Clip video duy nhất | Ảnh lỗi / hỏng | Lệch kích thước | Lệch EXIF | Lệch ảnh–mask |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10k/train` | 7,000 | 7,000 | 6,100 | 0 | 4 | 0 | 4 |
| `10k/val` | 1,000 | 1,000 | 710 | 0 | 2 | 0 | 2 |
| `10k/test` | 2,000 | 0 | 1,816 | 0 | 4 | 0 | 0 |

## 2. Phân tích rò rỉ chuỗi video (`clip_id = id.split('-')[0]`)
- **Số clip chung giữa `10k/train` và `10k/val`**: **35** clip (ảnh hưởng **39** ảnh trong `10k/train` — cần loại khỏi ứng viên gán nhãn mới để giữ 0% rò rỉ clip!).
- Số clip chung giữa `10k/train` và `10k/test`: **16** clip.
- Số clip chung giữa `10k/val` và `10k/test`: **0** clip.

## 3. Phân phối 19 lớp & Mức độ mất cân bằng
- **Tỷ lệ mất cân bằng max/min (`10k/train`)**: **1,566.4×** | **(`10k/val`)**: **2,187.0×**.
- **Tỷ trọng pixel theo 3 tầng (`10k/train`)**: Head = **90.28%** · Medium = **8.95%** · Tail/Rare = **0.77%**.
- **Tỷ lệ pixel `IGNORE (255)` trung bình**: Train = **18.72%** (trung vị `16.15%`), Val = **13.64%**.

| ID | Lớp | Tầng | Train Pixel (%) | Train Ảnh (%) | Val Pixel (%) | Val Ảnh (%) |
|---:|---|---|---:|---:|---:|---:|
| 0 | `road` (Mặt đường) | head | 26.467% | 98.2% (6,877) | 25.011% | 99.2% (992) |
| 1 | `sidewalk` (Vỉa hè) | medium | 2.501% | 66.7% (4,667) | 2.374% | 73.2% (732) |
| 2 | `building` (Công trình) | head | 16.309% | 88.4% (6,189) | 17.234% | 89.3% (893) |
| 3 | `wall` (Tường) | medium | 0.589% | 15.4% (1,077) | 0.412% | 11.9% (119) |
| 4 | `fence` (Hàng rào) | medium | 1.267% | 30.6% (2,140) | 0.932% | 24.1% (241) |
| 5 | `pole` (Cột) | medium | 1.136% | 95.0% (6,648) | 1.122% | 96.2% (962) |
| 6 | `traffic light` (Đèn giao thông) | tail | 0.221% | 47.1% (3,294) | 0.157% | 53.0% (530) |
| 7 | `traffic sign` (Biển báo) | tail | 0.418% | 75.3% (5,271) | 0.267% | 77.7% (777) |
| 8 | `vegetation` (Cây cối) | head | 16.237% | 91.7% (6,421) | 17.863% | 95.9% (959) |
| 9 | `terrain` (Địa hình) | medium | 1.268% | 36.6% (2,563) | 1.055% | 38.3% (383) |
| 10 | `sky` (Bầu trời) | head | 21.286% | 94.8% (6,635) | 20.826% | 97.8% (978) |
| 11 | `person` (Người đi bộ) | medium | 0.309% | 34.7% (2,429) | 0.286% | 37.8% (378) |
| 12 | `rider` (Người lái xe 2 bánh) | tail | 0.025% | 5.1% (359) | 0.011% | 3.9% (39) |
| 13 | `car` (Ô tô) | head | 9.981% | 97.3% (6,810) | 10.484% | 97.1% (971) |
| 14 | `truck` (Xe tải) | medium | 1.195% | 30.5% (2,138) | 1.176% | 33.2% (332) |
| 15 | `bus` (Xe buýt) | medium | 0.682% | 15.0% (1,050) | 0.728% | 13.6% (136) |
| 16 | `train` (Tàu hỏa) | tail | 0.017% | 0.7% (47) | 0.014% | 0.7% (7) |
| 17 | `motorcycle` (Xe máy) | tail | 0.030% | 3.8% (266) | 0.027% | 4.2% (42) |
| 18 | `bicycle` (Xe đạp) | tail | 0.063% | 6.4% (445) | 0.018% | 4.5% (45) |

## 4. Phân phối điều kiện ánh sáng & thời tiết
- **10K Train (ước lượng độ sáng)**: Tối/đêm (`luma < 65`) = **365** ảnh · Hoàng hôn (`65–95`) = **2,048** · Sáng ngày (`>= 95`) = **4,587** · Sáng ít bão hòa / giống tuyết-sương = **306**.
- **10K Val (998 ảnh hợp lệ đã kiểm duyệt trực quan)**: `day=923`, `other=42`, `night=33` | `dry=895`, `wet=103` | `clear=580`, `overcast=271`, `rainy=57`, `snowy=90`.
- **10K Val (ước lượng độ sáng)**: trung bình `99.99`, tối `< 65` = `50` ảnh.

## 5. Biểu đồ EDA
![Phân phối 19 lớp](class_distribution.png)

![Điều kiện tập Val](val_conditions.png)

![Phân phối độ sáng](brightness_profile.png)
