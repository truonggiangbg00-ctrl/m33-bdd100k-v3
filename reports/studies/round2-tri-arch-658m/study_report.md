# M33 v3 · Báo Cáo Thực Nghiệm Đối Chứng (`round2-tri-arch-658m`)

- **Tập đánh giá khóa**: `998` ảnh BDD100K 10K Val (`full998`, SHA-256 `c8adcbe0f759a70a...`, `0%` rò rỉ ID/SHA-256/Clip).
- **Kiến trúc chính**: `Tri-Arch Native-HD Ensemble (657.3M: SegFormer-B5 + DINOv2-L + ConvNeXt-L)` (`round2/round2-tri-arch-658m/pilot_1245`).

## 1. Bảng tổng hợp 4 nhánh (Full 998 Val + Canonical 798 Subset)

| Nhánh / Mô hình | mIoU 19 lớp | Δ vs Base | mIoU 18 lớp *(bỏ train)* | FW-IoU | Pixel Acc | BF1 @4px | Canonical 798 mIoU | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (SegFormer-B5 0-shot)** | **56.16%** | — | 59.18% | 85.02% | 91.44% | 50.51% | 56.67% | 442.9 |
| **SegFormer-B5 HD (pilot_1245)** | **64.77%** | +8.62 đpt | 68.23% | 88.88% | 93.78% | 60.36% | 65.25% | 394.6 |
| **SegFormer-B5 HD (pilot_1245) + Adaptive MS-TTA** | **65.66%** | +9.51 đpt | 68.99% | 89.08% | 93.92% | 61.83% | 66.03% | 1452.9 |
| **DINOv2-Large UPerNet (338.7M)** | **65.28%** | +9.13 đpt | 68.81% | 89.41% | 94.10% | 60.60% | 65.93% | 470.8 |
| **DINOv2-Large UPerNet (338.7M) + Adaptive MS-TTA** | **66.32%** | +10.17 đpt | 69.92% | 89.72% | 94.30% | 62.26% | 66.98% | 1636.0 |
| **ConvNeXt-Large UPerNet (234.0M)** | **64.49%** | +8.34 đpt | 67.99% | 89.17% | 93.97% | 58.75% | 64.78% | 370.6 |
| **ConvNeXt-Large UPerNet (234.0M) + Adaptive MS-TTA** | **65.19%** | +9.03 đpt | 68.68% | 89.35% | 94.07% | 60.37% | 65.63% | 1018.5 |
| **Tri-Arch 658M Ensemble** | **66.93%** | +10.77 đpt | 70.53% | 89.79% | 94.35% | 62.97% | 67.54% | 1125.0 |
| **Tri-Arch 658M Ensemble + Adaptive MS-TTA** | **67.79%** | +11.64 đpt | 71.15% | 89.96% | 94.46% | 64.43% | 68.42% | 5079.3 |

## 2. Kết quả phân tầng theo điều kiện Ngày / Đêm / Mưa / Tuyết

| Trục / Điều kiện | Số ảnh | Baseline (SegFormer-B5 0-shot) | SegFormer-B5 HD (pilot_1245) | SegFormer-B5 HD (pilot_1245) + Adaptive MS-TTA | DINOv2-Large UPerNet (338.7M) | DINOv2-Large UPerNet (338.7M) + Adaptive MS-TTA | ConvNeXt-Large UPerNet (234.0M) | ConvNeXt-Large UPerNet (234.0M) + Adaptive MS-TTA | Tri-Arch 658M Ensemble | Tri-Arch 658M Ensemble + Adaptive MS-TTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 56.91% | 65.05% | 65.94% | 65.37% | 66.45% | 64.56% | 65.37% | 67.13% | 68.05% |
| Hoàng hôn / Bình minh (other) | 42 | 51.70% | 59.09% | 59.98% | 64.38% | 65.22% | 60.65% | 60.42% | 63.04% | 63.30% |
| Ban đêm (night) | 33 | 35.45% | 51.35% | 52.91% | 51.94% | 51.57% | 52.77% | 52.51% | 53.15% | 53.06% |
| Đường khô (dry) | 895 | 56.56% | 65.20% | 66.17% | 65.83% | 66.93% | 65.03% | 65.64% | 67.46% | 68.37% |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 50.16% | 59.64% | 59.71% | 57.13% | 57.65% | 56.44% | 57.75% | 59.11% | 59.31% |
| Quang đãng (clear) | 580 | 56.30% | 65.20% | 66.28% | 66.20% | 67.27% | 65.14% | 65.82% | 67.66% | 68.69% |
| Âm u / Nhiều mây (overcast) | 271 | 54.42% | 62.58% | 63.25% | 63.14% | 63.87% | 61.98% | 62.59% | 64.79% | 65.48% |
| Trời mưa (rainy) | 57 | 46.04% | 55.16% | 56.47% | 59.51% | 59.83% | 59.12% | 61.14% | 61.53% | 61.42% |
| Có tuyết (snowy) | 90 | 53.13% | 61.08% | 61.93% | 55.32% | 56.10% | 55.50% | 56.53% | 58.15% | 58.55% |

## 3. Bảng IoU chi tiết đủ 19 lớp

| Lớp BDD100K | Baseline (SegFormer-B5 0-shot) | SegFormer-B5 HD (pilot_1245) | SegFormer-B5 HD (pilot_1245) + Adaptive MS-TTA | DINOv2-Large UPerNet (338.7M) | DINOv2-Large UPerNet (338.7M) + Adaptive MS-TTA | ConvNeXt-Large UPerNet (234.0M) | ConvNeXt-Large UPerNet (234.0M) + Adaptive MS-TTA | Tri-Arch 658M Ensemble | Tri-Arch 658M Ensemble + Adaptive MS-TTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `road` (Mặt đường) | 93.66% | 95.74% | 95.81% | 96.16% | 96.27% | 95.69% | 95.77% | 96.21% | 96.27% |
| `sidewalk` (Vỉa hè) | 59.89% | 67.94% | 68.36% | 70.10% | 70.47% | 68.07% | 68.43% | 70.95% | 71.19% |
| `building` (Công trình) | 82.01% | 87.65% | 87.89% | 88.16% | 88.54% | 87.79% | 88.07% | 88.77% | 88.97% |
| `wall` (Tường) | 20.36% | 33.18% | 35.17% | 30.82% | 31.30% | 33.15% | 30.46% | 33.50% | 33.52% |
| `fence` (Hàng rào) | 33.03% | 41.52% | 41.73% | 50.25% | 50.82% | 48.13% | 47.76% | 49.68% | 49.65% |
| `pole` (Cột) | 49.78% | 59.29% | 60.47% | 53.51% | 56.78% | 57.94% | 59.49% | 59.76% | 61.31% |
| `traffic light` (Đèn giao thông) | 49.06% | 63.18% | 64.70% | 61.44% | 63.64% | 63.26% | 64.70% | 65.03% | 66.26% |
| `traffic sign` (Biển báo) | 50.37% | 61.64% | 63.51% | 61.73% | 63.47% | 62.24% | 64.22% | 64.58% | 65.75% |
| `vegetation` (Cây cối) | 83.46% | 86.89% | 87.15% | 87.64% | 88.01% | 87.65% | 87.85% | 87.96% | 88.18% |
| `terrain` (Địa hình) | 43.49% | 50.14% | 50.29% | 51.69% | 52.15% | 50.99% | 51.43% | 52.07% | 52.26% |
| `sky` (Bầu trời) | 92.45% | 94.83% | 94.95% | 95.16% | 95.39% | 95.35% | 95.48% | 95.39% | 95.53% |
| `person` (Người đi bộ) | 72.62% | 76.72% | 77.84% | 75.84% | 77.49% | 77.55% | 78.61% | 78.31% | 79.20% |
| `rider` (Người lái xe 2 bánh) | 50.80% | 53.15% | 54.92% | 57.36% | 60.75% | 46.70% | 48.49% | 59.96% | 62.39% |
| `car` (Ô tô) | 87.66% | 90.62% | 90.78% | 90.70% | 90.94% | 90.33% | 90.49% | 91.02% | 91.15% |
| `truck` (Xe tải) | 38.74% | 52.48% | 52.67% | 55.02% | 55.30% | 52.99% | 52.52% | 55.34% | 55.59% |
| `bus` (Xe buýt) | 52.27% | 82.77% | 83.32% | 85.66% | 86.41% | 82.83% | 83.43% | 85.97% | 86.04% |
| `train` (Tàu hỏa) | 1.65% | 2.65% | 5.80% | 1.87% | 1.54% | 1.49% | 2.31% | 2.14% | 7.36% |
| `motorcycle` (Xe máy) | 62.48% | 72.27% | 73.37% | 66.37% | 67.81% | 66.65% | 68.68% | 69.57% | 70.20% |
| `bicycle` (Xe đạp) | 43.21% | 58.08% | 58.86% | 60.90% | 63.07% | 56.57% | 60.36% | 65.46% | 67.26% |

![So sánh 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện](training_curves.png)

![Ma trận nhầm lẫn 19x19](confusion_matrix_best.png)

## 4. Ảnh đối chiếu trực quan

- [7d06fefd-f7be05a6](examples/7d06fefd-f7be05a6.png)
- [7d128593-0ccfea4c](examples/7d128593-0ccfea4c.png)
- [7d15b18b-1e0d6e3f](examples/7d15b18b-1e0d6e3f.png)
- [7d209219-ccdc1a09](examples/7d209219-ccdc1a09.png)
- [7d22891c-224788c0](examples/7d22891c-224788c0.png)
- [7d5040af-1a6f933f](examples/7d5040af-1a6f933f.png)
- [7e23ea75-d0830001](examples/7e23ea75-d0830001.png)
- [7ed0f644-ac730000](examples/7ed0f644-ac730000.png)
