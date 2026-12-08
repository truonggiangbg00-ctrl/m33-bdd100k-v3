# M33 v3 · Báo Cáo Thực Nghiệm Đối Chứng (`segformer-b5-v3`)

- **Tập đánh giá khóa**: `998` ảnh BDD100K 10K Val (`full998`, SHA-256 `c8adcbe0f759a70a...`, `0%` rò rỉ ID/SHA-256/Clip).
- **Kiến trúc chính**: `SegFormer-B5 Native-HD (84.6M)` (`nvidia/segformer-b5-finetuned-cityscapes-1024-1024`).

## 1. Bảng tổng hợp 4 nhánh (Full 998 Val + Canonical 798 Subset)

| Nhánh / Mô hình | mIoU 19 lớp | Δ vs Base | mIoU 18 lớp *(bỏ train)* | FW-IoU | Pixel Acc | BF1 @4px | Canonical 798 mIoU | ms/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | **56.16%** | — | 59.18% | 85.02% | 91.44% | 50.51% | 56.67% | 442.9 |
| **Control-869 (BDD100K GT)** | **64.57%** | +8.41 đpt | 68.16% | 88.87% | 93.79% | 59.21% | 64.67% | 448.7 |
| **Control-869 (BDD100K GT) + Adaptive MS-TTA** | **65.36%** | +9.20 đpt | 68.94% | 89.09% | 93.94% | 61.06% | 65.51% | 1620.5 |
| **Pilot-869 (Mask HV v6)** | **63.69%** | +7.54 đpt | 67.23% | 88.73% | 93.68% | 58.34% | 64.22% | 395.2 |
| **Pilot-869 (Mask HV v6) + Adaptive MS-TTA** | **64.54%** | +8.38 đpt | 68.12% | 88.91% | 93.81% | 59.97% | 64.94% | 1449.0 |
| **Pilot-1245 (Full v6)** | **64.77%** | +8.62 đpt | 68.23% | 88.88% | 93.78% | 60.36% | 65.25% | 394.6 |
| **Pilot-1245 (Full v6) + Adaptive MS-TTA** | **65.66%** | +9.51 đpt | 68.99% | 89.08% | 93.92% | 61.83% | 66.03% | 1452.9 |

## 2. Kết quả phân tầng theo điều kiện Ngày / Đêm / Mưa / Tuyết

| Trục / Điều kiện | Số ảnh | Baseline | Control-869 (BDD100K GT) | Control-869 (BDD100K GT) + Adaptive MS-TTA | Pilot-869 (Mask HV v6) | Pilot-869 (Mask HV v6) + Adaptive MS-TTA | Pilot-1245 (Full v6) | Pilot-1245 (Full v6) + Adaptive MS-TTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 56.91% | 64.87% | 65.63% | 64.01% | 64.84% | 65.05% | 65.94% |
| Hoàng hôn / Bình minh (other) | 42 | 51.70% | 59.28% | 60.95% | 57.17% | 58.45% | 59.09% | 59.98% |
| Ban đêm (night) | 33 | 35.45% | 52.69% | 52.84% | 52.10% | 52.66% | 51.35% | 52.91% |
| Đường khô (dry) | 895 | 56.56% | 64.77% | 65.68% | 64.14% | 65.00% | 65.20% | 66.17% |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 50.16% | 60.71% | 59.60% | 58.34% | 58.83% | 59.64% | 59.71% |
| Quang đãng (clear) | 580 | 56.30% | 64.80% | 65.80% | 64.18% | 65.15% | 65.20% | 66.28% |
| Âm u / Nhiều mây (overcast) | 271 | 54.42% | 61.64% | 62.29% | 61.07% | 61.80% | 62.58% | 63.25% |
| Trời mưa (rainy) | 57 | 46.04% | 56.85% | 57.84% | 53.43% | 54.76% | 55.16% | 56.47% |
| Có tuyết (snowy) | 90 | 53.13% | 60.97% | 60.46% | 60.87% | 61.49% | 61.08% | 61.93% |

## 3. Bảng IoU chi tiết đủ 19 lớp

| Lớp BDD100K | Baseline | Control-869 (BDD100K GT) | Control-869 (BDD100K GT) + Adaptive MS-TTA | Pilot-869 (Mask HV v6) | Pilot-869 (Mask HV v6) + Adaptive MS-TTA | Pilot-1245 (Full v6) | Pilot-1245 (Full v6) + Adaptive MS-TTA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `road` (Mặt đường) | 93.66% | 95.31% | 95.42% | 95.57% | 95.62% | 95.74% | 95.81% |
| `sidewalk` (Vỉa hè) | 59.89% | 66.04% | 66.69% | 67.00% | 67.16% | 67.94% | 68.36% |
| `building` (Công trình) | 82.01% | 87.53% | 87.80% | 87.14% | 87.46% | 87.65% | 87.89% |
| `wall` (Tường) | 20.36% | 33.98% | 33.64% | 32.26% | 33.73% | 33.18% | 35.17% |
| `fence` (Hàng rào) | 33.03% | 43.00% | 43.58% | 41.58% | 42.63% | 41.52% | 41.73% |
| `pole` (Cột) | 49.78% | 56.51% | 58.05% | 57.91% | 59.29% | 59.29% | 60.47% |
| `traffic light` (Đèn giao thông) | 49.06% | 60.72% | 62.24% | 61.05% | 62.57% | 63.18% | 64.70% |
| `traffic sign` (Biển báo) | 50.37% | 59.91% | 61.41% | 59.74% | 61.28% | 61.64% | 63.51% |
| `vegetation` (Cây cối) | 83.46% | 87.31% | 87.54% | 86.91% | 87.15% | 86.89% | 87.15% |
| `terrain` (Địa hình) | 43.49% | 49.05% | 49.68% | 50.18% | 50.23% | 50.14% | 50.29% |
| `sky` (Bầu trời) | 92.45% | 95.59% | 95.67% | 95.11% | 95.19% | 94.83% | 94.95% |
| `person` (Người đi bộ) | 72.62% | 77.82% | 78.88% | 76.87% | 78.09% | 76.72% | 77.84% |
| `rider` (Người lái xe 2 bánh) | 50.80% | 58.71% | 61.44% | 53.01% | 56.53% | 53.15% | 54.92% |
| `car` (Ô tô) | 87.66% | 90.22% | 90.53% | 90.50% | 90.61% | 90.62% | 90.78% |
| `truck` (Xe tải) | 38.74% | 53.17% | 52.65% | 51.16% | 51.16% | 52.48% | 52.67% |
| `bus` (Xe buýt) | 52.27% | 80.95% | 82.05% | 81.59% | 81.22% | 82.77% | 83.32% |
| `train` (Tàu hỏa) | 1.65% | 0.01% | 0.83% | 0.00% | 0.00% | 2.65% | 5.80% |
| `motorcycle` (Xe máy) | 62.48% | 66.77% | 69.70% | 67.77% | 69.55% | 72.27% | 73.37% |
| `bicycle` (Xe đạp) | 43.21% | 64.21% | 63.94% | 54.85% | 56.71% | 58.08% | 58.86% |

![So sánh 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện](training_curves.png)

## 4. Ảnh đối chiếu trực quan

- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)
- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d128593-0ccfea4c (day / clear / dry)](examples/7d128593-0ccfea4c.png)
- [7d15b18b-1e0d6e3f (day / snowy / dry)](examples/7d15b18b-1e0d6e3f.png)
- [7d209219-ccdc1a09 (day / overcast / dry)](examples/7d209219-ccdc1a09.png)
