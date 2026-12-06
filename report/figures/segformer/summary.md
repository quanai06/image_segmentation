## Bảng chính (trung bình theo ảnh, CI 95%)

| Lần chạy | Tập | n | Dice | IoU | Precision | Recall | HD95 TB | HD95 trung vị | Dice cộng dồn | % hỏng | Bỏ sót hẳn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SegFormer-B2 (CE) | Kvasir-SEG test (trong miền) | 100 | 0.914 [0.885, 0.937] | 0.862 [0.825, 0.892] | 0.926 [0.895, 0.949] | 0.930 [0.903, 0.952] | 16.1 [11.4, 21.7] | 5.8 | 0.912 | 3.0% | 0 |
| SegFormer-B2 (CE) | CVC-ClinicDB all (chuyển miền) | 612 | 0.877 [0.846, 0.905] | 0.807 [0.767, 0.844] | 0.909 [0.885, 0.932] | 0.888 [0.847, 0.923] | 22.7 [16.7, 29.1] | 6.8 | 0.882 | 3.6% | 4 |

## Mức sụt khi chuyển miền (chuyển miền − trong miền)

| Lần chạy | ΔDice | ΔIoU | ΔPrecision | ΔRecall | ΔHD95 trung vị (px) | Dice giữ lại |
|---|---|---|---|---|---|---|
| SegFormer-B2 (CE) | -0.037 | -0.055 | -0.016 | -0.042 | +1.0 | 95.9% |

## Theo diện tích polyp

| Lần chạy | Tập | Nhóm | n | Dice | Precision | Recall | HD95 trung vị | % hỏng |
|---|---|---|---|---|---|---|---|---|
| SegFormer-B2 (CE) | Kvasir-SEG test (trong miền) | nhỏ | 24 | 0.877 | 0.854 | 0.949 | 3.8 | 8.3% |
| SegFormer-B2 (CE) | Kvasir-SEG test (trong miền) | vừa | 37 | 0.956 | 0.959 | 0.956 | 4.5 | 0.0% |
| SegFormer-B2 (CE) | Kvasir-SEG test (trong miền) | lớn | 39 | 0.897 | 0.938 | 0.894 | 12.0 | 2.6% |
| SegFormer-B2 (CE) | CVC-ClinicDB all (chuyển miền) | nhỏ | 229 | 0.863 | 0.860 | 0.916 | 4.4 | 4.8% |
| SegFormer-B2 (CE) | CVC-ClinicDB all (chuyển miền) | vừa | 263 | 0.906 | 0.925 | 0.911 | 6.9 | 1.1% |
| SegFormer-B2 (CE) | CVC-ClinicDB all (chuyển miền) | lớn | 120 | 0.841 | 0.967 | 0.785 | 26.4 | 6.7% |

## Kiểu lỗi (% ảnh)

| Lần chạy | Tập | tốt | thiếu vùng | thừa vùng | bỏ sót | Dự đoán/thật (trung vị) | % lấn > 1.25 | % thiếu < 0.8 |
|---|---|---|---|---|---|---|---|---|
| SegFormer-B2 (CE) | Kvasir-SEG test (trong miền) | 88.0 | 6.0 | 6.0 | 0.0 | 1.00 | 7.0 | 7.0 |
| SegFormer-B2 (CE) | CVC-ClinicDB all (chuyển miền) | 85.0 | 9.8 | 4.6 | 0.7 | 1.02 | 7.0 | 12.9 |
