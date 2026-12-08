# M33 v3 · EDA Chuyên Sâu: Mask Học Viên (`student_curated_v6_1250_cvat`) vs BDD100K Chính Thức

## 1. Tổng quan bộ dữ liệu & Kiểm tra chống rò rỉ 3 lớp

| Chỉ số kiểm toán | Giá trị | Nhận xét kỹ thuật |
|---|---:|---|
| Tổng ảnh mask học viên | **1,245** ảnh (`1,095` clip gốc) | Khớp GT chính thức `10k/train`: **869** · Ngoài GT: **376** |
| Rò rỉ sang `10k/val` (3 lớp) | **`0` ID · `0` SHA-256 · `0` clip** | Xác minh `train ∩ val = 0` trên toàn bộ `1,245` ảnh |
| Độ phủ pixel (`!= 255`) | Toàn bộ: **89.01%** · Trên 869 ảnh khớp: **HV 89.08% vs GT 85.31%** | Bỏ sót `255` trên GT: `1.11%` · Vẽ trên GT=`255`: `4.88%` |
| Độ bao phủ lớp | **19/19** lớp | Thiếu hoàn toàn: `Không có (đủ 19/19 lớp!)` |
| **mIoU toàn ảnh (19 lớp · trên 869 ảnh khớp)** | **61.83%** | Tính cả pixel học viên bỏ sót (`255`) là miss |
| **mIoU vùng học viên đã vẽ (19 lớp)** | **62.57%** | Pixel Acc: **92.32%** · mAcc: **73.19%** |
| mIoU theo 3 tầng (Head / Medium / Tail) | **Head 89.0% · Med 59.1% · Tail 45.2%** | So sánh trực tiếp độ sạch giữa lớp nền lớn và vật thể hiếm |
| **Boundary F1 (@4 px — độ sắc biên)** | **Mean 63.33% · Micro 74.72%** | Đo trực tiếp độ khớp đường biên so với mask chính thức |

### Cấu trúc nguồn dữ liệu trong bộ học viên

| Nguồn ảnh | Số ảnh | Tỷ trọng (%) | Độ phủ TB (%) | Độ sáng TB (Luma) |
|---|---:|---:|---:|---:|
| 10K Train (có GT) | **869** | 69.8% | 89.08% | 95.5 |
| 10K Test (ảnh thật) | **211** | 16.9% | 90.19% | 104.4 |
| Extra aug_cp (Copy-Paste) | **150** | 12.1% | 87.05% | 97.6 |
| Extra ảnh thật (ngoài 10K) | **15** | 1.2% | 87.47% | 102.5 |

![Cấu trúc nguồn dữ liệu và đóng góp lớp hiếm](student_source_composition.png)

## 2. So sánh chi tiết 19 lớp (Toàn bộ 1,245 ảnh & Đối chiếu trực tiếp 869 ảnh khớp GT)

| Lớp | Tầng | Tổng ảnh HV | Pixel HV toàn bộ (%) | Lệch DT trên ảnh khớp (%) | IoU toàn ảnh | IoU vùng vẽ | Prec | Rec | BF1 @4px | Bỏ sót 255 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `road` | head | 1,245 | 25.482% | +0.8% | 90.5% | **92.9%** | 96.6% | 96.1% | 82.6% | 2.7% |
| `sidewalk` | medium | 1,212 | 3.019% | +5.0% | 64.6% | **65.4%** | 81.0% | 77.3% | 69.3% | 1.6% |
| `building` | head | 1,234 | 22.688% | +6.6% | 86.3% | **86.8%** | 93.2% | 92.6% | 73.9% | 0.6% |
| `wall` | medium | 558 | 0.582% | +74.3% | 35.5% | **36.0%** | 52.0% | 53.9% | 34.7% | 2.0% |
| `fence` | medium | 835 | 1.356% | +20.5% | 49.5% | **50.0%** | 69.6% | 64.0% | 44.4% | 1.4% |
| `pole` | medium | 1,239 | 1.362% | +8.9% | 48.8% | **49.4%** | 68.2% | 64.3% | 79.3% | 1.6% |
| `traffic light` | tail | 898 | 0.209% | -17.7% | 47.6% | **47.9%** | 74.6% | 57.2% | 72.9% | 0.7% |
| `traffic sign` | tail | 1,170 | 0.464% | +34.1% | 55.8% | **56.4%** | 74.8% | 69.6% | 67.2% | 1.2% |
| `vegetation` | head | 1,213 | 15.143% | +8.1% | 83.2% | **83.5%** | 88.6% | 93.6% | 68.7% | 0.4% |
| `terrain` | medium | 547 | 0.686% | +3.2% | 47.6% | **48.9%** | 68.4% | 63.2% | 49.9% | 3.4% |
| `sky` | head | 1,214 | 14.884% | -0.1% | 91.1% | **91.6%** | 96.7% | 94.5% | 85.4% | 0.6% |
| `person` | medium | 967 | 0.577% | +15.5% | 69.9% | **70.7%** | 79.1% | 86.9% | 75.5% | 1.4% |
| `rider` | tail | 450 | 0.139% | -0.8% | 53.3% | **53.6%** | 71.1% | 68.5% | 65.9% | 0.7% |
| `car` | head | 1,235 | 10.358% | +5.0% | 89.2% | **90.1%** | 93.3% | 96.4% | 82.4% | 1.1% |
| `truck` | medium | 614 | 1.385% | +3.6% | 73.1% | **73.6%** | 88.0% | 81.8% | 62.4% | 0.8% |
| `bus` | medium | 394 | 1.083% | +2.6% | 76.9% | **78.6%** | 87.0% | 89.1% | 70.3% | 2.4% |
| `train` | tail | 78 | 0.223% | -97.3% | 0.0% | **0.0%** | 0.0% | 0.0% | 0.0% | 1.6% |
| `motorcycle` | tail | 373 | 0.185% | +14.4% | 62.3% | **63.0%** | 78.8% | 75.8% | 58.5% | 1.2% |
| `bicycle` | tail | 543 | 0.176% | +17.1% | 49.6% | **50.6%** | 68.4% | 66.0% | 59.9% | 2.4% |

![So sánh phân phối 19 lớp và độ lệch diện tích](student_vs_official_distribution.png)

![So sánh IoU vùng lõi vs Boundary F1 và Precision-Recall](student_quality_per_class.png)

## 3. Ma trận nhầm lẫn 19×19 & Top cặp nhầm lẫn hệ thống

| Nhãn chuẩn BDD100K | Học viên gán nhầm thành | Số pixel nhầm | Tỷ lệ trên lớp chuẩn |
|---|---|---:|---:|
| `sidewalk` | `road` | 2,787,206 | **14.0%** |
| `pole` | `building` | 1,285,895 | **14.9%** |
| `truck` | `car` | 1,129,449 | **11.6%** |
| `fence` | `building` | 725,440 | **10.9%** |
| `fence` | `wall` | 633,235 | **9.5%** |
| `pole` | `vegetation` | 628,731 | **7.3%** |
| `terrain` | `sidewalk` | 612,472 | **13.0%** |
| `traffic light` | `building` | 591,271 | **33.9%** |
| `fence` | `vegetation` | 575,168 | **8.6%** |
| `terrain` | `vegetation` | 510,737 | **10.9%** |
| `pole` | `road` | 463,746 | **5.4%** |
| `wall` | `fence` | 433,322 | **17.7%** |

![Ma trận nhầm lẫn 19x19](student_confusion_matrix.png)

## 4. Chất lượng theo điều kiện ánh sáng & Giải phẫu vùng `IGNORE (255)`

| Nhóm độ sáng ảnh | Tổng ảnh HV | Ảnh khớp GT | Độ phủ TB (%) | Độ khớp TB (%) | mIoU vùng vẽ | Boundary F1 @4px |
|---|---:|---:|---:|---:|---:|---:|
| Tối / Đêm (luma < 65) | 85 | 79 | 89.8% | 89.2% | **56.14%** | 52.45% |
| Hoàng hôn / Âm u (65–95) | 440 | 314 | 88.7% | 92.7% | **63.05%** | 62.88% |
| Ban ngày sáng (>= 95) | 720 | 476 | 89.2% | 92.5% | **63.24%** | 64.93% |

- **Giải phẫu vùng `255` (trên 869 ảnh khớp GT)**: Cùng có nhãn = **84.2%** · Cùng `255` = **9.8%** · Học viên bỏ `255` trên GT có nhãn = **1.11%** · Học viên vẽ trên vùng GT=`255` = **4.88%**.

![Phân tán từng ảnh và chất lượng theo độ sáng](student_per_image_and_lighting.png)

![Giải phẫu vùng IGNORE 255](student_ignore_anatomy.png)

## 5. Top 10 ảnh có độ khớp thấp nhất (Cần rà soát lỗi nhãn học viên hoặc nhãn gốc)

| ID ảnh | Độ sáng (Luma) | Phủ HV (%) | Phủ GT (%) | Độ khớp (%) | mIoU ảnh (%) | BF1 ảnh (%) |
|---|---:|---:|---:|---:|---:|---:|
| `317a1020-b46b158b` | 104.5 | 89.0% | 81.5% | **18.0%** | 47.4% | 52.9% |
| `0540f550-72c78702` | 77.8 | 85.3% | 85.5% | **24.9%** | 30.7% | 43.5% |
| `b4eb79bd-288f1507` | 25.6 | 80.2% | 99.9% | **35.0%** | 39.6% | 47.3% |
| `1a63c3c1-d2545a08` | 87.7 | 84.5% | 80.6% | **35.9%** | 40.8% | 47.6% |
| `00de601c-858a8a8d` | 150.8 | 95.5% | 90.1% | **42.0%** | 58.3% | 64.0% |
| `488ed5c3-c9dc72c1` | 97.0 | 88.1% | 86.7% | **43.0%** | 66.5% | 69.0% |
| `c2e3cd3c-27871334` | 132.3 | 82.5% | 78.9% | **43.8%** | 32.5% | 49.8% |
| `00d79c0a-23bea078` | 101.8 | 83.8% | 96.3% | **48.4%** | 37.5% | 41.4% |
| `94a59b4a-2442a64a` | 90.7 | 93.8% | 93.8% | **50.2%** | 48.1% | 53.2% |
| `583fc3b5-0e8f3e55` | 86.9 | 76.6% | 64.5% | **52.2%** | 63.2% | 69.5% |

## 6. Ảnh đối chiếu trực quan 4 cột (Gốc | Học viên | Chính thức | Bản đồ Sai lệch)

- [worst_317a1020-b46b158b.png](previews/worst_317a1020-b46b158b.png)
- [worst_0540f550-72c78702.png](previews/worst_0540f550-72c78702.png)
- [worst_b4eb79bd-288f1507.png](previews/worst_b4eb79bd-288f1507.png)
- [worst_1a63c3c1-d2545a08.png](previews/worst_1a63c3c1-d2545a08.png)
- [worst_00de601c-858a8a8d.png](previews/worst_00de601c-858a8a8d.png)
- [worst_488ed5c3-c9dc72c1.png](previews/worst_488ed5c3-c9dc72c1.png)
- [best_2b923350-d824c179.png](previews/best_2b923350-d824c179.png)
- [best_73195184-318b4bc1.png](previews/best_73195184-318b4bc1.png)
