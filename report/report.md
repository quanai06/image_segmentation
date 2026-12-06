# Báo cáo: Pipeline dữ liệu, SegFormer-B2 và thí nghiệm đổi loss

Phần việc: chuẩn bị dữ liệu dùng chung cho cả nhóm — tải, chuẩn hóa, resize 256 x 256, augmentation và file chia tập cố định theo paper nền FCBFormer (Sanderson & Matuszewski, MIUA 2022).

## 1. Kế hoạch và trạng thái

| # | Việc | Trạng thái |
|---|---|---|
| 1 | Dựng cấu trúc repo chuẩn (`configs/`, `data/`, `src/`, `scripts/`, `tests/`, `docs/`, `report/`), đường dẫn tính từ gốc repo | Xong |
| 2 | Môi trường `.venv` + `requirements.txt` + cài package `medseg` | Xong |
| 3 | Tải Kvasir-SEG và CVC-ClinicDB, kiểm tra SHA-256, giải nén | Xong |
| 4 | Chuẩn hóa: đọc ảnh/mặt nạ, nhị phân hóa, resize 256 x 256, lưu PNG, ghi manifest | Xong |
| 5 | File chia tập theo giao thức FCBFormer (80/10/10, `random_state=42`) | Xong |
| 6 | Dataset/DataLoader + augmentation theo FCBFormer + chuẩn hóa ImageNet | Xong |
| 7 | Kiểm tra dữ liệu, thống kê, hình minh họa; 19 test pytest | Xong, 19/19 đạt (`tests/test_data_pipeline.py`). `tests/test_preprocess.py` đã bị gỡ ở commit `9c01cd5` ("clear"), chưa khôi phục |
| 8 | ISIC 2018 và PH2 | Hoãn theo quyết định của nhóm (xem mục 11) |
| 9 | Phân tích artifact (khung, ô ScopeGuide, phản xạ, màu) + tiền xử lý tùy chọn `clean` / `clean_color` | Xong; chưa kiểm chứng bằng huấn luyện (mục 7.7) |
| 10 | SegFormer-B2 (CE, 160k iter): kết quả trong miền + chuyển miền Kvasir → CVC, phân tích bản chất lỗi | Xong (mục 8) |
| 11 | Thí nghiệm có kiểm soát đổi loss: CE / Dice+BCE / Focal / Tversky (α=0.3, β=0.7) | Xong (mục 9): 5 lần chạy 16k + CE 160k. Còn thiếu CI cặp theo ảnh (cần tải `per_image.csv` từ Kaggle) |
| 12 | Baseline SAM zero-shot vit_b (gợi ý điểm/hộp sinh từ nhãn) | Xong (mục 10); vit_h chưa chạy |

## 2. Cấu trúc repo

```
image_segmentation/
├── configs/
│   ├── datasets.yaml        # URL, SHA-256, đường dẫn thô, giao thức chia tập
│   └── data.yaml            # kích thước ảnh, ngưỡng mặt nạ, chuẩn hóa, augmentation, loader
├── data/
│   ├── raw/                 # dữ liệu gốc + file nén (không lên Git)
│   ├── processed/<ds>/256/  # images/*.png, masks/*.png (không lên Git)
│   ├── splits/<ds>/         # train.txt, val.txt, test.txt, all.txt (có trên Git)
│   └── metadata/            # <ds>_manifest.csv: nguồn gốc, kích thước, SHA-256 từng mẫu
├── src/medseg/
│   ├── paths.py             # ROOT của repo, mọi đường dẫn tính từ đây
│   ├── config.py
│   ├── data/                # io.py, splits.py, transforms.py, dataset.py, preprocess.py
│   ├── models/              # unet.py, segformer.py
│   ├── training/            # loss, optimizer, trainer, đánh giá SegFormer
│   ├── evaluation/          # metric dùng chung (Dice, IoU, P, R, HD95)
│   └── sam/                 # SAM zero-shot: nạp mô hình, sinh gợi ý
├── scripts/                 # dữ liệu: download_data, prepare_data, make_splits, check_data, analyze_artifacts
│                            # huấn luyện/phân tích: train_segformer, analyze_errors, compare_runs, loss_study, build_kaggle
├── notebooks/               # train_segformer_kaggle.ipynb (mẫu) + dl-segformer_<loss>.ipynb (các lần chạy Kaggle, có output)
├── tests/                   # pytest: data pipeline, metric, U-Net, gợi ý SAM
├── docs/                    # data_pipeline.md, segformer_plan.md, unet.md, sam.md
└── report/                  # báo cáo này, figures/, tables/
```

## 3. Dữ liệu

| | Kvasir-SEG | CVC-ClinicDB |
|---|---|---|
| Nội dung | polyp nội soi đại tràng | polyp nội soi đại tràng, khung hình trích từ video |
| Số cặp ảnh/mặt nạ | 1000 | 612 |
| Định dạng ảnh | JPG | TIFF |
| Kích thước gốc | không cố định: rộng 332–1920 px (trung vị 621), cao 352–1072 px (trung vị 530) | cố định 384 x 288 |
| Định dạng mặt nạ | JPG 3 kênh, có nhiễu nén | TIFF xám, nhiều mức xám ở đường biên |
| Nguồn | datasets.simula.no | link Dropbox trong README của FCBFormer |
| SHA-256 file nén | `03b30e21…f7` | `79b8105a…3f` |

SHA-256 đầy đủ nằm trong `configs/datasets.yaml`; `download_data.py` từ chối dữ liệu nếu mã băm không khớp. Mỗi mẫu được ghi lại trong manifest kèm SHA-256 của ảnh và mặt nạ gốc, nên có thể truy ngược mọi file đã xử lý về file gốc.

## 4. Chuẩn hóa

| Bước | Quyết định | Lý do |
|---|---|---|
| Đọc ảnh | JPG/PNG bằng OpenCV, TIFF bằng `tifffile`, chuyển về RGB uint8 | TIFF của CVC khai báo sai kiểu màu (xem 7.1) |
| Nhị phân hóa mặt nạ | pixel > 127 là tổn thương, lấy kênh lớn nhất nếu có 3 kênh | mặt nạ JPG của Kvasir và biên mặt nạ CVC có nhiều mức xám |
| Resize | 256 x 256, không giữ tỷ lệ; ảnh dùng `INTER_AREA`, mặt nạ dùng `INTER_AREA` rồi ngưỡng 0.5 | giống cách FCBFormer resize thẳng (họ dùng 352); `INTER_AREA` tránh răng cưa khi thu nhỏ |
| Lưu | PNG không nén mất dữ liệu; mặt nạ giá trị {0, 255} | không thêm nhiễu nén lần hai |

Đổi kích thước chỉ cần `python scripts/prepare_data.py --size 352`; dữ liệu nằm ở `data/processed/<ds>/352/` và không ghi đè bản 256.

## 5. Chia tập

Tái tạo hàm `split_ids()` trong `Data/dataloaders.py` của FCBFormer: sắp xếp file ảnh theo tên, gọi `train_test_split(test_size=round(0.1 n), random_state=42)` lấy tập test, lặp lại trên phần còn lại để lấy tập val.

| Bộ | train | val | test | all |
|---|---|---|---|---|
| Kvasir-SEG | 800 | 100 | 100 | 1000 |
| CVC-ClinicDB | 490 | 61 | 61 | 612 |

Kiểm tra tự động: các tập không chồng lấn, hợp lại đúng bằng `all.txt`, không có tên trùng, chia tập tất định (chạy lại ra đúng kết quả). `all.txt` dùng cho thí nghiệm chuyển miền.

## 6. Augmentation và chuẩn hóa giá trị pixel

Preset `fcbformer` (chỉ cho tập train), bám theo code FCBFormer:

| Phép biến đổi | Tham số | Áp dụng |
|---|---|---|
| GaussianBlur | kernel 25, sigma 0.001–2 | ảnh |
| ColorJitter | sáng 0.4, tương phản 0.5, bão hòa 0.25, sắc độ 0.01 | ảnh |
| Lật ngang, lật dọc | xác suất 0.5 | ảnh + mặt nạ |
| Affine | xoay ±180°, tịnh tiến ±12.5%, co giãn 0.5–1.5, cắt xiên ±22.5°, viền đen | ảnh + mặt nạ (nearest) |

Chuẩn hóa mặc định theo ImageNet (encoder ResNet34 và MiT của SegFormer đều pretrained trên ImageNet); chế độ `fcbformer` (mean = std = 0.5) có sẵn khi cần tái tạo đúng paper.

![Augmentation](figures/kvasir_seg_augment.png)

## 7. Kiểm tra và phát hiện

### 7.1. Lỗi đọc TIFF của CVC-ClinicDB (đã sửa)

File TIFF của CVC khai báo `photometric = MINISBLACK` (ảnh xám) nhưng chứa 3 kênh. OpenCV đọc ra mảng một kênh (288, 384), nên toàn bộ ảnh CVC lần xử lý đầu bị **mất màu** mà không báo lỗi, chỉ có cảnh báo. `tifffile` đọc đúng (288, 384, 3); kênh 0 có trung bình cao nhất (đỏ), đúng với ảnh nội soi, nên thứ tự là RGB. Pipeline đã chuyển sang `tifffile` cho TIFF và có test `test_cvc_tiff_read_as_color` để lỗi không quay lại.

### 7.2. Thống kê theo tập

Tỷ lệ diện tích tổn thương (theo ảnh gốc). "Nhỏ" là tổn thương dưới 5% diện tích ảnh; "nhiều tổn thương" là mặt nạ có hơn một vùng liên thông.

| Bộ | Tập | n | Trung bình | Trung vị | Min | Max | % nhỏ | % nhiều tổn thương |
|---|---|---|---|---|---|---|---|---|
| Kvasir-SEG | train | 800 | 0.151 | 0.114 | 0.005 | 0.763 | 19.9 | 17.6 |
| Kvasir-SEG | val | 100 | 0.164 | 0.112 | 0.014 | 0.812 | 17.0 | 21.0 |
| Kvasir-SEG | test | 100 | 0.163 | 0.117 | 0.005 | 0.719 | 24.0 | 18.0 |
| CVC-ClinicDB | train | 490 | 0.092 | 0.071 | 0.003 | 0.485 | 36.9 | 9.6 |
| CVC-ClinicDB | val | 61 | 0.095 | 0.062 | 0.009 | 0.490 | 41.0 | 1.6 |
| CVC-ClinicDB | test | 61 | 0.085 | 0.065 | 0.010 | 0.318 | 37.7 | 8.2 |

Nhận xét:
- Polyp trong CVC-ClinicDB nhỏ hơn rõ rệt: trung vị 6.8% diện tích ảnh so với 11.4% ở Kvasir-SEG, và 37% số ảnh có tổn thương nhỏ (Kvasir: 20%). Đây là một nguồn khó khi chuyển miền từ Kvasir sang CVC.
- Phân bố giữa train/val/test trong cùng một bộ tương đối đồng đều; tập val của CVC gần như không có ảnh nhiều tổn thương (1/61), nên chỉ số trên val CVC có thể lệch.
- **Cột "% nhiều tổn thương" bị thổi phồng bởi chấm nhiễu.** Mặt nạ JPEG của Kvasir sau khi nhị phân hóa còn các chấm vài pixel. Chỉ tính các vùng từ 0.1% diện tích ảnh trở lên thì tỷ lệ ảnh thực sự có nhiều tổn thương là 4.8% (Kvasir-SEG) và 4.9% (CVC-ClinicDB), thay vì 18.0% và 8.7%. Phần SAM lọc các chấm này trước khi sinh gợi ý (xem `docs/sam.md`).

Toàn bộ số liệu: `report/tables/split_stats.csv`, `report/tables/image_sizes.csv`.

![Tổng quan](figures/data_overview.png)

### 7.3. Rò rỉ giữa train và test của CVC-ClinicDB

CVC-ClinicDB gồm các khung hình trích từ video nội soi, nên các khung liên tiếp gần như giống nhau. Cách chia ngẫu nhiên của FCBFormer không tách theo video. Để đo mức gần trùng, mỗi ảnh test được so với mọi ảnh train bằng tương quan trên ảnh xám thu nhỏ 32 x 32:

| Bộ | Ảnh test | Trung vị tương quan lớn nhất | % ảnh test có ảnh train tương quan ≥ 0.95 | ≥ 0.90 |
|---|---|---|---|---|
| Kvasir-SEG | 100 | 0.846 | 2.0% | 14.0% |
| CVC-ClinicDB | 61 | 0.954 | **54.1%** | **86.9%** |

Kiểm tra thứ hai không cần ảnh: tên mẫu CVC là số thứ tự khung hình, các khung trong cùng video được đánh số liên tiếp. Đếm số ảnh có khung hình kề (số thứ tự ±1) nằm trong train:

| Bộ | Tập | n | % có khung kề trong train |
|---|---|---|---|
| CVC-ClinicDB | val | 61 | **96.7%** (59/61) |
| CVC-ClinicDB | test | 61 | **91.8%** (56/61) |

Hai cách đo cho cùng một kết luận: hơn một nửa ảnh test của CVC-ClinicDB có một "bản gần như sao chép" trong tập train. Vì vậy, điểm số trên tập test CVC theo giao thức FCBFormer có thể **cao hơn thực tế**, vì mô hình gần như đã thấy ảnh đó. Kvasir-SEG không có vấn đề này ở mức đáng kể.

Hệ quả cho nhóm:
- Vẫn dùng giao thức FCBFormer khi cần so sánh với paper nền.
- Kết quả train và test trên CVC cần kèm cảnh báo này trong báo cáo cuối. Tập val của CVC cũng rò rỉ, nên chọn checkpoint hay dừng sớm theo val CVC sẽ thiên về ghi nhớ.
- Thí nghiệm chuyển miền (train Kvasir, test toàn bộ CVC qua `all.txt`) **không** bị ảnh hưởng, vì hai bộ đến từ hai nguồn khác nhau. Đây thêm một lý do để coi chuyển miền là thước đo đáng tin hơn.

![Mẫu CVC-ClinicDB](figures/cvc_clinicdb_samples.png)

### 7.4. Thống kê ảnh hưởng tới huấn luyện

Tính trên mặt nạ đã resize 256 x 256, toàn bộ mỗi bộ dữ liệu. "Ô 1/4" là ô trên lưới logit 64 x 64, độ phân giải đầu ra của SegFormer.

| | Kvasir-SEG | CVC-ClinicDB |
|---|---|---|
| Tỷ lệ pixel tổn thương | 15.4% | 9.2% |
| Tỷ lệ nền : tổn thương | 5.5 : 1 | 9.9 : 1 |
| Tổn thương nhỏ nhất / phân vị 5% / trung vị (pixel) | 314 / 1667 / 7470 | 226 / 886 / 4475 |
| Số ảnh có tổn thương dưới 50 ô 1/4 | 10 | 22 |
| % ảnh có tổn thương dưới 2% diện tích | 3.1% | 10.0% |
| Số vùng tổn thương nhiều nhất trong một ảnh | 10 | 3 |
| Tỷ lệ rộng/cao gốc (trung vị) | 1.16 | 1.33 (mọi ảnh) |
| Hệ số thu nhỏ cạnh dài nhỏ nhất | 0.13 (thu nhỏ khoảng 7.5 lần) | 0.67 |
| Sai lệch tỷ lệ tổn thương do resize, lớn nhất | 0.0019 | 0.0009 |
| Ảnh / mặt nạ trùng hoàn toàn (SHA-256) | 0 / 0 | 0 / 0 |

Hệ quả cho nhóm:
- **Lệch lớp:** nên dùng loss kết hợp BCE + Dice, và dùng cùng một loss cho mọi mô hình để so sánh công bằng.
- **Tổn thương nhỏ:** với các ca dưới 50 ô 1/4, biên tổn thương chỉ còn vài ô logit của SegFormer. Logit phải được upsample về 256 trước khi tính loss và metric. Nên báo cáo thêm Dice theo nhóm kích thước, vì HD95 và recall của nhóm nhỏ là nơi CNN và Transformer dễ khác nhau nhất.
- **Méo tỷ lệ:** resize thẳng về hình vuông nén ngang toàn bộ ảnh CVC (tỷ lệ 4:3 thành 1:1). Diện tích tổn thương gần như không đổi, nhưng hình học thì có. Vì vậy HD95 tính trên ảnh 256 không so trực tiếp được với số liệu đo ở độ phân giải gốc.

Số liệu theo từng tập: `report/tables/modeling_stats.csv`, `report/tables/frame_adjacency.csv`.

### 7.5. Tái lập và hiệu năng của DataLoader

- albumentations 2.x không dùng seed toàn cục. Repo tự seed bộ biến đổi của từng worker từ seed của DataLoader: cùng seed thì ra cùng batch, các worker khác nhau không bị trùng augmentation (đã kiểm tra bằng test).
- Bật `persistent_workers` để worker không khởi động lại mỗi epoch. Đo trên MacBook (CPU), một epoch train Kvasir-SEG (800 ảnh): 2.4s với 0 worker, 1.3s với 2 worker, 0.7s với 4 worker (không tính epoch đầu). Trước khi bật, 4 worker mất 24s mỗi epoch trên macOS do phải khởi động lại.

### 7.6. Kết quả kiểm thử

> Ghi chú (05/12/2026): `tests/test_preprocess.py` đã bị gỡ ở commit `9c01cd5` (xem lại bằng `git show 9c01cd5^:tests/test_preprocess.py`), nên con số 45 đạt ở đoạn cuối là của lúc còn file này. Sau khi merge với `main`, `pytest -q` (bỏ `test_sam_prompts.py` vì cần `segment_anything`) cho 25 đạt.

`pytest -q`: **19/19 đạt**, gồm: kích thước và tính tất định của cách chia tập, không chồng lấn giữa các tập, nhị phân hóa mặt nạ JPG có nhiễu, resize giữ mặt nạ nhị phân, đọc TIFF có màu, định dạng tensor đầu ra, biến đổi ở tập test là tất định, DataLoader tái lập được với nhiều worker, loader đánh giá không bỏ mẫu nào.

`tests/test_preprocess.py` (13 test, mục 7.7): khung được tô về 0, phát hiện ô ScopeGuide đen và xanh, lòng ruột tối không bị nhận nhầm là ô, phản xạ nhỏ bị xóa còn vùng sáng lớn được giữ, chuẩn hóa màu đạt đích và giữ màu trắng trung tính, preset `none` không đổi ảnh, cấu hình preset hợp lệ; thêm 4 ca trên ảnh thật (tự bỏ qua nếu chưa tải dữ liệu). Toàn bộ `pytest -q`: 45 đạt, 1 bỏ qua.

### 7.7. Artifact trong ảnh và tiền xử lý tùy chọn

Đo trên ảnh gốc bằng `scripts/analyze_artifacts.py`, dùng đúng các bộ dò trong `src/medseg/data/preprocess.py`. Các bộ dò đã được kiểm tra bằng mắt trên các ca khó: ô đen hình bậc thang, ô xanh có chữ bên trong, ảnh không có khung, lòng ruột tối sát góc ở CVC.

| | Kvasir-SEG | CVC-ClinicDB |
|---|---|---|
| Mức xám của khung (trung vị kênh lớn nhất) | 0 | 11 |
| Vùng nhìn thấy (FOV) / diện tích ảnh, trung vị | 83% | 72% |
| Ảnh có ô ScopeGuide ở góc dưới trái | **55.4%** (13 ảnh ô xanh, còn lại ô đen) | 0% |
| Chữ in đè lên mô (ngày giờ, CVP, ID) | phần lớn ảnh, dải bên trái | không có |
| Phản xạ sáng được xử lý (sau khi nới mặt nạ), trung vị / phân vị 95% | 3.1% / 6.4% ảnh | 0.6% / 1.9% ảnh |
| Mật độ phản xạ trong tổn thương so với nền | 1.2 lần | 2.3 lần |
| Độ sáng L trong FOV, trung vị (0–255) | 125 | 107 |
| Sắc đỏ a trong FOV, trung vị | 154 | 144 |

Tổn thương gần như không nằm ngoài vùng hợp lệ: trung bình 0.01% (Kvasir) và 0.11% (CVC) số pixel tổn thương. 24 ảnh CVC có hơn 1% (tối đa 7.3%) pixel tổn thương ngoài FOV. Các pixel đó có giá trị 11–20, đúng bằng mức xám của khung, tức là mặt nạ gán nhãn tràn ra khung đen chứ không phải bộ dò cắt mất tổn thương.

**Khoảng cách miền.** Để đo xem tiền xử lý xóa được bao nhiêu dấu hiệu nguồn ảnh, cho một hồi quy logistic đoán ảnh thuộc Kvasir hay CVC (độ chính xác cân bằng, 5-fold; 0.5 là không phân biệt được):

| Đặc trưng | `none` | `clean` | `clean_color` |
|---|---|---|---|
| Màu toàn ảnh 256 x 256 (trung bình, độ lệch chuẩn RGB + LAB) | 0.970 | 0.964 | 0.981 |
| Màu trong FOV (phân vị 5–95 của L, a, b) | 0.919 | 0.924 | **0.785** |
| Hình học: diện tích FOV + diện tích ô ScopeGuide | 0.996 | 0.996 | 0.996 |

Nhận xét:
- **Hình dạng khung là dấu hiệu nguồn ảnh mạnh nhất** (99.6%), và không preset nào xóa được: FOV của CVC chiếm 72% ảnh, của Kvasir 83%. Màu toàn ảnh bị chi phối bởi phần khung đen này, nên chuẩn hóa màu không làm giảm độ chính xác ở dòng đầu. Khi đọc kết quả chuyển miền (E2), cần nhớ mô hình có thể nhận ra ngay ảnh đến từ bộ khác.
- **Chuẩn hóa màu thu hẹp được chênh lệch màu** trong FOV (0.92 xuống 0.79), nhưng không xóa hết: hình dạng phân bố màu vẫn khác nhau.
- **`clean` đưa khung và ô ScopeGuide về cùng giá trị 0**, nhưng gần như không đổi độ chính xác, vì hình học vẫn còn.
- Phản xạ sáng dày hơn trong tổn thương (gấp 1.2–2.3 lần nền), nên đây có thể là một dấu hiệu có ích cho mô hình. Xóa phản xạ chưa chắc đã có lợi.

**Tiền xử lý đã thêm** (`src/medseg/data/preprocess.py`, mặc định tắt):

| Preset | Bước |
|---|---|
| `none` (mặc định) | giữ nguyên ảnh, đúng giao thức FCBFormer |
| `clean` | tô đen ngoài FOV và ô ScopeGuide; inpaint phản xạ sáng và chữ trắng (vùng sáng lớn như polyp nhạt màu được giữ) |
| `clean_color` | `clean` + chuẩn hóa màu LAB trong FOV về trung vị tập train Kvasir-SEG |

Chi tiết cách dùng: `docs/data_pipeline.md` mục 3.1.

![Tiền xử lý](figures/preprocess_examples.png)

![Màu theo bộ dữ liệu](figures/color_shift.png)

Hạn chế:
- Chữ in đè chỉ bị xóa một phần: viền ký tự bị khử răng cưa trộn với màu mô nên không đạt ngưỡng sáng. Muốn xóa hết cần bộ dò chữ riêng, nhưng nới ngưỡng sẽ xóa nhầm mô sáng.
- Chưa có kết quả huấn luyện cho thấy preset nào tốt hơn `none`. Đề xuất cho giai đoạn 2: so `none`, `clean`, `clean_color` trên E1 và E2, giữ nguyên mọi cấu hình khác. Nếu muốn xóa dấu hiệu hình học của khung, có thể thêm bước áp một mặt nạ FOV chung cho mọi ảnh, nhưng cách đó làm mất phần viền ảnh Kvasir.

Số liệu: `report/tables/artifact_stats.csv`, `report/tables/domain_gap.csv`, từng ảnh: `report/tables/artifacts_per_image.csv`.

## 8. SegFormer-B2: phân đoạn trong miền và chuyển miền Kvasir → CVC

### 8.1. Thiết lập

| | |
|---|---|
| Mô hình | SegFormer-B2: encoder MiT-B2 (pretrained ImageNet-1K) + decoder All-MLP, đầu ra 2 lớp ở 1/4 độ phân giải (64 × 64), upsample bilinear về 256 |
| Huấn luyện | Kvasir-SEG train (800 ảnh), CrossEntropy, AdamW lr 6e-5 (decoder ×10), poly + warmup 1500 iter, 160k iter × batch 16, seed 42; siêu tham số gốc của SegFormer |
| Chọn checkpoint | mIoU trên Kvasir-SEG val, đánh giá mỗi 16k iter → `best.pth` tại iter 128k |
| Trong miền (E1) | Kvasir-SEG test, 100 ảnh |
| Chuyển miền (E2) | toàn bộ CVC-ClinicDB, 612 ảnh, không thấy ảnh CVC nào khi train hay chọn checkpoint |
| Metric | Dice, IoU, Precision, Recall **trung bình theo ảnh**; HD95 (pixel trên ảnh 256, đối xứng, ảnh bỏ sót hẳn tính bằng đường chéo 362 px); kèm Dice cộng dồn pixel kiểu mmseg |
| CI 95% | bootstrap 2000 lần. CVC là các khung liên tiếp của ~31 video nên ảnh kề nhau không độc lập: dùng **block bootstrap** theo khối 20 khung liên tiếp. CI theo ảnh thường sẽ hẹp giả tạo |

Tái tạo hình và bảng của mục này:

```bash
python scripts/compare_runs.py --run "SegFormer-B2 (CE)=<work-dir>" --out report/figures/segformer --prefix segformer
python scripts/analyze_errors.py --work-dir <work-dir>      # hình err_*: theo diện tích, đặc điểm ảnh, ảnh tệ nhất
```

### 8.2. Kết quả

| Tập | n | Dice | IoU | Precision | Recall | HD95 TB | HD95 trung vị | Dice cộng dồn | mIoU (mmseg) | % ảnh hỏng (Dice < 0.5) | Bỏ sót hẳn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Kvasir-SEG test (trong miền) | 100 | **0.914** [0.885, 0.937] | 0.862 [0.825, 0.892] | 0.926 [0.895, 0.949] | 0.930 [0.903, 0.952] | 16.1 [11.4, 21.7] | 5.8 | 0.912 | 0.903 | 3.0% | 0 |
| CVC-ClinicDB all (chuyển miền) | 612 | **0.877** [0.846, 0.905] | 0.807 [0.767, 0.844] | 0.909 [0.885, 0.932] | 0.888 [0.847, 0.923] | 22.7 [16.7, 29.1] | 6.8 | 0.882 | 0.883 | 3.6% | 4 |
| **Chênh (CVC − Kvasir)** | | −0.037 [−0.076, +0.003] | −0.055 [−0.108, −0.004] | −0.017 [−0.052, +0.019] | −0.042 [−0.093, +0.001] | +6.6 [−1.4, +14.9] | +1.0 | −0.030 | −0.020 | +0.6 điểm % | +4 |

Ngoặc vuông là CI 95%; dòng chênh lệch dùng bootstrap độc lập hai tập (block cho CVC). Bảng đầy đủ: `report/tables/segformer_metrics.csv`, theo diện tích: `report/tables/segformer_by_size.csv`.

![Dice, IoU, Precision, Recall trong miền và chuyển miền](figures/segformer/metrics_bar.png)

![Mức sụt khi chuyển miền](figures/segformer/domain_gap.png)

**Đọc kết quả:**

1. **Trong miền, SegFormer-B2 đạt Dice 0.914 theo ảnh (0.912 cộng dồn).** 88% ảnh test có Dice ≥ 0.8, chỉ 3 ảnh dưới 0.5, không ảnh nào bị bỏ sót hẳn. Precision và recall gần bằng nhau (0.926 và 0.930), tức là mô hình không thiên hẳn về vẽ thừa hay vẽ thiếu.
2. **Khi chuyển sang CVC, mô hình giữ được 95.9% Dice.** Dice giảm 3.7 điểm, IoU giảm 5.5 điểm (IoU phạt lỗi nặng hơn Dice nên sụt nhiều hơn). Với block bootstrap, CI của mức giảm Dice còn chạm 0 ([−0.076, +0.003]), chỉ mức giảm IoU là chắc chắn khác 0. Vì vậy chưa nên viết "sụt mạnh": mức sụt là có thật nhưng nhỏ, và 612 khung hình từ khoảng 31 video chỉ chứa lượng thông tin của vài chục ca độc lập.
3. **Mức sụt đến từ recall, không đến từ precision.** Recall giảm 4.2 điểm, precision chỉ giảm 1.7 điểm (CI chứa 0). Trong tổng số pixel lỗi, phần FN (bỏ sót) chiếm 60.7% ở Kvasir và tăng lên 66.4% ở CVC. Ra ngoài miền, mô hình trở nên **dè dặt**: nó vẽ thiếu nhiều hơn, chứ không phải vẽ bậy nhiều hơn.
4. **HD95 trung vị gần như không đổi (5.8 → 6.8 px), còn HD95 trung bình tăng 6.6 px.** Ở ảnh mô hình làm được, biên vẫn chính xác cỡ 2–3% cạnh ảnh như trong miền. Thứ tăng lên là đuôi phân bố: tỷ lệ ảnh có HD95 > 50 px đi từ 9.0% lên 12.7%, và có 4 ảnh bỏ sót hẳn (HD95 = 362). Chuyển miền **không làm biên mờ đều đi** mà làm tăng số ca hỏng nặng.

![HD95 từng ảnh](figures/segformer/hd95_box.png)

![Phân bố Dice từng ảnh](figures/segformer/dice_ecdf.png)

Đường ECDF cho thấy hai phân bố gần như trùng nhau ở phần Dice > 0.9. Khác biệt chủ yếu nằm ở đoạn 0.5–0.85: CVC có nhiều ảnh "làm được một phần" hơn, tức 15% ảnh có Dice < 0.8 so với 12% ở Kvasir.

### 8.3. Mức sụt có phải do CVC nhiều polyp nhỏ hơn?

Polyp CVC nhỏ hơn (mục 7.2): ảnh có polyp nhỏ (< 5% diện tích ảnh) chiếm 37.4% ở CVC, so với 24% ở Kvasir test. Nếu mức sụt chỉ là do thành phần kích thước, thì tính lại Dice CVC theo đúng tỷ lệ nhỏ/vừa/lớn của Kvasir phải đưa con số về gần 0.914. Kết quả tính lại là **0.870**, còn thấp hơn số thật 0.877. Ngược lại, áp tỷ lệ kích thước của CVC lên Kvasir cho 0.915. Vậy **thành phần kích thước không giải thích được mức sụt**: Dice giảm ở ngay trong từng nhóm kích thước.

| Nhóm diện tích | n (Kvasir / CVC) | Dice Kvasir → CVC | Recall Kvasir → CVC | Precision Kvasir → CVC | HD95 trung vị Kvasir → CVC |
|---|---|---|---|---|---|
| nhỏ < 5% | 24 / 229 | 0.877 → 0.863 (−1.4) | 0.949 → 0.916 | 0.854 → 0.860 | 3.8 → 4.4 |
| vừa 5–15% | 37 / 263 | 0.956 → 0.906 (−5.0) | 0.956 → 0.911 | 0.959 → 0.925 | 4.5 → 6.9 |
| lớn ≥ 15% | 39 / 120 | 0.897 → 0.841 (−5.6) | 0.894 → **0.785** | 0.938 → **0.967** | 12.0 → **26.4** |

![Theo diện tích polyp](figures/segformer/by_size.png)

Ở nhóm polyp lớn, recall giảm 10.9 điểm trong khi precision lại *tăng* 2.9 điểm. Tỷ lệ diện tích dự đoán / thật có trung vị 0.90, và 29% ảnh lớn bị vẽ thiếu hơn 20% diện tích. Dấu hiệu đó nhất quán: với polyp lớn ở miền mới, mô hình chỉ tô phần nó chắc chắn (thường là đầu polyp nhô lên) và bỏ lại phần còn lại. Ở polyp nhỏ thì ngược lại, cả hai miền đều có precision thấp hơn recall (0.85–0.86 so với 0.92–0.95): mô hình **vẽ to** polyp nhỏ, vì đầu ra 64 × 64 khi upsample bilinear lên 256 làm biên "phình" ra cỡ một ô logit (4 px), mà với polyp chỉ vài nghìn pixel thì 4 px viền đã là phần đáng kể.

![Hiệu năng theo diện tích, kèm HD95 và tỷ lệ ảnh hỏng](figures/segformer/err_perf_by_size.png)

![Dice theo diện tích polyp liên tục](figures/segformer/err_dice_vs_area.png)

### 8.4. Bản chất lỗi

Mỗi ảnh được xếp vào một kiểu lỗi (`scripts/analyze_errors.py`): **tốt** (Dice ≥ 0.8), **bỏ sót** (không pixel polyp nào được dự đoán), **thiếu vùng** (FN ≥ FP), **thừa vùng** (FP > FN; gồm lấn biên và báo nhầm vùng tách rời).

| Tập | tốt | thiếu vùng | thừa vùng | bỏ sót | Dự đoán/thật (trung vị) | % vẽ thừa > 25% | % vẽ thiếu > 20% |
|---|---|---|---|---|---|---|---|
| Kvasir-SEG test | 88.0% | 6.0% | 6.0% | 0.0% | 1.00 | 7.0% | 7.0% |
| CVC-ClinicDB all | 85.0% | 9.8% | 4.6% | 0.7% | 1.02 | 7.0% | 12.9% |

![Kiểu lỗi](figures/segformer/error_types.png)

Lỗi **tập trung vào ít ảnh**: ở Kvasir, 10% ảnh tệ nhất gánh 64.8% tổng số pixel sai, và nhóm polyp lớn gánh 82.2%. Ở CVC hai con số này là 51.0% và 49.9%. Vì thế Dice cộng dồn pixel (kiểu mmseg) gần như chỉ phản ánh vài ca polyp lớn bị hỏng, và cần đọc kèm metric theo ảnh và HD95.

Xem từng ảnh tệ nhất (xanh lá: đúng, đỏ: thừa, xanh dương: bỏ sót), có 5 cơ chế lỗi lặp lại:

![12 ảnh tệ nhất — CVC-ClinicDB](figures/segformer/err_worst_cvc_clinicdb.png)

![12 ảnh tệ nhất — Kvasir-SEG](figures/segformer/err_worst_kvasir_seg.png)

**(1) Polyp lớn có cuống hoặc phần phẳng: chỉ tô phần đầu nhô lên (lỗi chủ đạo khi chuyển miền).** Ví dụ CVC 14, 20, 25 (cùng một polyp có cuống, khung 14–25; Dice 0.12–0.28, dự đoán chỉ bằng 7–19% diện tích thật). Ở Kvasir có ck2bxw18 (Dice 0.25, tổn thương phẳng, chỉ phần gồ được tô) và cju87vqa (polyp chiếm 67% ảnh). Phần cuống hoặc phần phẳng có màu và vân giống niêm mạc, ranh giới với nền không rõ. Mô hình đã học một hình mẫu "polyp = khối tròn, nhô lên, có biên rõ" từ Kvasir và bỏ những phần không khớp hình mẫu đó. Có thêm một phần **lệch quy ước gán nhãn**: CVC tính cả cuống vào polyp, nên ở đây mô hình không hẳn "nhìn sai" mà là "khoanh theo quy ước khác". Đây là một dạng dịch chuyển miền ở nhãn, tiền xử lý màu không sửa được.

**(2) Polyp nhỏ, phẳng, cùng màu niêm mạc: bỏ sót hẳn.** 4 ảnh CVC (52, 71, 204, 559; polyp 0.3–3.2% ảnh) không có pixel dự đoán nào. Tính theo vùng liên thông, CVC bỏ sót 31/659 vùng polyp (4.7%), Kvasir 0/107. Đây là các polyp không nhô, cùng màu nền, trong khung hình tối hơn (độ sáng L trung vị CVC 107 so với Kvasir 125, mục 7.7). Hình yếu tố cho thấy Dice CVC ở nhóm tương phản polyp/nền (ΔE) thấp là 0.846 [0.819, 0.870], còn ở nhóm vừa và cao là 0.897 và 0.892.

**(3) Vùng sáng, dịch vàng, nếp gấp giống polyp: vẽ thừa lớn.** CVC 154 (vùng niêm mạc cam sáng, dự đoán gấp 30 lần diện tích thật) và 585 (vùng dịch vàng phản sáng, gấp 7.6 lần). Ở Kvasir có cju32zhb (nếp gấp sát polyp, cùng vân) và cju0tl3u (vùng đỏ xung huyết quanh polyp nhỏ). Lỗi kiểu này hiếm: FP nằm ở vùng tách rời polyp chỉ chiếm 2% tổng FP ở CVC (4% ở Kvasir), và chỉ 3% ảnh CVC có vùng báo nhầm. Phần lớn FP là lấn ra quanh biên polyp thật. Mô hình **ít báo động giả**, nhất quán với điểm 3 của mục 8.2.

**(4) Nhiều polyp trong một ảnh: tìm được polyp chính, bỏ polyp phụ.** Dice CVC ở ảnh nhiều polyp là 0.791 [0.713, 0.856], ở ảnh một polyp là 0.883. Có 28/89 vùng polyp trong ảnh nhiều polyp bị bỏ sót. Kvasir chỉ có 5 ảnh nhiều polyp (Dice 0.686) nên chưa đủ để kết luận.

**(5) Polyp sát mép vùng nhìn thấy: biên bị cắt.** Ở CVC, ảnh có polyp chạm mép FOV đạt Dice 0.839 [0.813, 0.864], ảnh không chạm mép đạt 0.893. Khung FOV của CVC có hình bát giác khác Kvasir (mục 7.7), nên phần polyp nằm sát khung là vùng hình học mô hình ít gặp khi train. Polyp chạm mép thường là polyp lớn (chỉ 5% là polyp nhỏ), nên một phần hiệu ứng này trùng với cơ chế (1).

![Dice theo đặc điểm ảnh](figures/segformer/err_error_factors.png)

CI trong hình yếu tố là bootstrap theo ảnh nên ở CVC hơi hẹp hơn thực tế (xem 8.1). Có ba yếu tố **không** gây lỗi rõ rệt. Ô ScopeGuide: chỉ 0.4% FP ở Kvasir rơi vào ô, và ảnh có ô còn đạt Dice cao hơn. Độ sáng ảnh: không có xu hướng đơn điệu ở CVC (0.878 / 0.864 / 0.891 cho tối / vừa / sáng). Phản xạ sáng: ảnh CVC ít phản xạ có Dice thấp hơn, nhưng 54% số ảnh đó là polyp nhỏ, nên đây là hiệu ứng kích thước. Như vậy những khác biệt "bề mặt" giữa hai miền (màu, độ sáng, khung, ô hiển thị) không phải nguyên nhân chính. Lỗi nằm ở **hình thái polyp** (có cuống, phẳng, nhỏ, nhiều polyp) và **quy ước nhãn**.

Một số ca thành công để đối chiếu (polyp tròn, nhô, biên rõ — đúng hình mẫu mô hình đã học):

![5 dự đoán tốt nhất — CVC-ClinicDB](figures/segformer/err_best5_cvc_clinicdb.png)

### 8.5. SegFormer ảnh hưởng thế nào tới phân đoạn và chuyển miền

Ghép số liệu với kiến trúc:

| Đặc điểm của SegFormer-B2 | Hệ quả quan sát được |
|---|---|
| Encoder Transformer phân cấp, self-attention toàn cục ngay từ tầng đầu (efficient attention có `sr_ratio`), pretrained ImageNet | Nhận polyp theo **hình dạng và ngữ cảnh** hơn là màu cục bộ. Không nhạy với độ sáng, màu, khung, ô ScopeGuide (mục 8.4); precision gần như giữ nguyên khi đổi miền (−1.7 điểm, CI chứa 0); ít báo nhầm vùng tách rời (2–4% FP). |
| Mặt trái của việc dựa vào hình dạng toàn cục | Polyp **trái hình mẫu** (có cuống, phẳng, rất lớn, nhiều polyp) bị khoanh thiếu. Đây là lỗi chủ đạo khi chuyển miền: recall polyp lớn 0.894 → 0.785, HD95 trung vị 12 → 26 px. |
| Decoder All-MLP, đầu ra ở **1/4 độ phân giải** (64 × 64) rồi upsample bilinear | Biên trơn, sai số biên cỡ 1 ô logit: HD95 trung vị 4–7 px ở cả hai miền. Polyp nhỏ bị **vẽ to** (precision nhóm nhỏ 0.85–0.86 < recall 0.92–0.95); 22 ảnh CVC có polyp dưới 50 ô logit (mục 7.4) là nơi bỏ sót hẳn. |
| Mix-FFN (conv 3×3) thay cho positional embedding | Không phụ thuộc kích thước ảnh đầu vào. Ở đây hai miền cùng resize về 256 nên ưu điểm này chưa được thử; chỉ có ý nghĩa nếu test ở độ phân giải khác. |
| Lịch 160k iter trên 800 ảnh (~3200 epoch) | Train loss giảm từ 0.06 xuống 0.006 nhưng Dice val chỉ dao động trong 0.936–0.944 từ iter 16k trở đi (+0.4 điểm ở iter 128k). Phần lớn compute không cải thiện val. Thí nghiệm CE 16k (mục 9.7, ý 4) xác nhận: 16k so với 160k cho Dice Kvasir +0.7, CVC −0.6 (ngược chiều, đều nhỏ), nên lịch dài **không cải thiện và cũng không làm hại** chuyển miền. |

![Đường cong huấn luyện](figures/segformer/train_curves.png)

**Kết luận mục 8.**
- SegFormer-B2 phân đoạn tốt trong miền (Dice 0.914) và **chuyển miền khá bền** (giữ 95.9% Dice, precision gần như nguyên vẹn). Mức sụt nhỏ: CI của ΔDice chạm 0 khi tính đúng tương quan giữa các khung video.
- Bản chất lỗi khi chuyển miền là **vẽ thiếu (FN), không phải báo nhầm (FP)**. Lỗi tập trung ở polyp lớn có cuống hoặc phẳng (thiếu vùng) và polyp nhỏ phẳng, tương phản thấp (bỏ sót hẳn). Biên của ca thành công vẫn chính xác như trong miền; số ca hỏng nặng mới là thứ tăng lên (HD95 > 50 px: 9.0% → 12.7%).
- Hệ quả cho bước tiếp theo: khi lỗi chủ đạo là FN, một loss **phạt FN nặng hơn** (Tversky với β > α) hoặc **cân bằng giữa các ảnh** (Dice) là ứng viên hợp lý để giảm mức sụt. Mục 9 kiểm tra điều này. Kết quả: Tversky sửa được một phần lỗi polyp lớn có cuống, nhưng **không** làm mức sụt tổng nhỏ đi, vì dịch chuyển miền nằm ở đặc trưng chứ không ở hàm mục tiêu (mục 9.7).
- So sánh với U-Net (mục tiêu của đề tài) dùng đúng bộ metric và script này: U-Net chỉ cần ghi mặt nạ vào `analysis/pred/` rồi chạy `analyze_errors.py` và `compare_runs.py` với hai lần chạy. Chưa có kết quả U-Net nên mục này chưa kết luận Transformer hơn hay kém CNN.

## 9. Thí nghiệm có kiểm soát: chỉ đổi hàm loss

> **Trạng thái:** đã chạy xong trên Kaggle: CE (2 lần), Dice+BCE, Focal, Tversky, mỗi lần 16k iter, kèm CE 160k của mục 8. Số liệu được trích từ output đã lưu trong `notebooks/dl-segformer_*.ipynb`. Tái tạo toàn bộ bảng và hình của mục này bằng `python scripts/loss_study.py` (CPU, vài giây). Mục 9.6 đặt giả thuyết **ghi trước khi chạy** cạnh kết quả.

### 9.1. Câu hỏi

Giữ nguyên mô hình (SegFormer-B2) và mọi yếu tố khác, chỉ đổi loss giữa **Dice+BCE**, **Focal** và **Tversky (α = 0.3, β = 0.7)**, với CE làm mốc. Câu hỏi:
- Precision, recall và HD95 dịch chuyển thế nào **trong miền** (Kvasir test)?
- Và **khi chuyển miền** (CVC all)? Loss nào làm mức sụt nhỏ nhất?
- Sự dịch chuyển có khớp với cơ chế của từng loss và với bản chất lỗi ở mục 8.4 không?

### 9.2. Thiết kế

| Giữ cố định | Giá trị |
|---|---|
| Mô hình, pretrained | SegFormer-B2, MiT-B2 ImageNet-1K, đầu ra 2 lớp, suy luận argmax (= sigmoid(l1 − l0) > 0.5, ngưỡng 0.5 cho mọi loss) |
| Dữ liệu | Kvasir-SEG train 800 ảnh, 256 × 256, augmentation `fcbformer`, preprocess `none`, chuẩn hóa ImageNet |
| Tối ưu | AdamW lr 6e-5 (decoder ×10), wd 0.01, poly + warmup 1500 iter, batch 16 |
| Lịch | **16 000 iter** (~320 epoch) cho mọi loss; lý do ở mục 8.5: val đã bão hòa từ iter 16k |
| Chọn checkpoint | mIoU trên Kvasir val, đánh giá mỗi 2000 iter; tiêu chí giống nhau cho mọi loss |
| Seed | 42 |
| Đánh giá | Kvasir test (100 ảnh, trong miền) + CVC all (612 ảnh, chuyển miền); metric trung bình theo ảnh, HD95 như mục 8 (ảnh bỏ sót hẳn = 362 px) |

| Biến thay đổi | Công thức (p = sigmoid(z), z = l1 − l0, tính trên logit đã upsample về 256) | Tham số |
|---|---|---|
| **CE** (mốc) | −[y log p + (1 − y) log(1 − p)] trung bình pixel | — |
| **Dice+BCE** | BCE trung bình pixel + (1 − soft Dice) **theo từng ảnh** | 1 : 1, smooth 1 |
| **Focal** | −α_t (1 − p_t)^γ log p_t | γ = 2, α = 0.5 (không cân lớp, chỉ còn hiệu ứng *focusing*) |
| **Tversky** | 1 − TP / (TP + α·FP + β·FN) **theo từng ảnh** | α = 0.3 (phạt FP), β = 0.7 (phạt FN), smooth 1 |

**CE được chạy hai lần với cấu hình giống hệt** (CE#1, CE#2; cùng seed, chỉ khác do phép tính GPU không tất định). Cặp này là thước đo nhiễu giữa hai lần train (mục 9.4). Mốc "CE" trong các hình hiệu là trung bình của hai lần. CE 160k (mục 8) được đặt cạnh để trả lời câu hỏi về độ dài lịch train.

### 9.3. Nguồn số liệu và cách tái tạo

| Lần chạy | Notebook | Checkpoint chọn |
|---|---|---|
| CE#1, CE#2 | `notebooks/dl-segformer_ce.ipynb`, `dl-segformer_ce_2.ipynb` | iter 14k, 14k |
| Dice+BCE | `notebooks/dl-segformer_dice_bce.ipynb` | iter 14k |
| Focal | `notebooks/dl-segformer_focal.ipynb` | iter 16k |
| Tversky | `notebooks/dl-segformer_tversky.ipynb` | iter 16k |
| CE 160k | `notebooks/dl-segformer_160k.ipynb` (+ `report/tables/segformer_metrics.csv`) | iter 128k |

`scripts/loss_study.py` đọc các notebook này và lấy: log train (mỗi 50 iter), val (mỗi 2000 iter), dòng đánh giá cuối (Dice/IoU/P/R theo ảnh, HD95), bảng theo diện tích polyp, 5 ảnh tệ nhất và các hình ảnh nhúng. Kết quả ghi ra:
- Bảng: `report/tables/loss_metrics.csv` (tổng), `loss_by_size.csv` (theo diện tích), `loss_domain_gap.csv`, `loss_curves.csv`, `loss_worst5.csv`.
- Hình: `report/figures/loss/*.png`.

Notebook mẫu để chạy thêm (vd. seed khác) là `notebooks/train_segformer_kaggle.ipynb`: đặt `LOSS`, `MAX_ITERS = 16000`, `EVAL_INTERVAL = 2000`, rồi *Save & Run All* trên Kaggle.

**Giới hạn của nguồn số liệu:** notebook không lưu `per_image.csv`, nên chưa tính được **CI của hiệu cặp** (cùng ảnh, block bootstrap) hay kiểm định Wilcoxon như kế hoạch. Muốn có, tải `outputs/segformer_b2/kvasir_seg_<loss>_16k/` (gồm `per_image.csv` và `log.jsonl`) từ tab *Output* của từng version Kaggle rồi chạy:

```bash
python scripts/compare_runs.py --ref CE --prefix loss --out report/figures/loss_paired \
  --run CE=<dir>/kvasir_seg_ce_16k --run Dice+BCE=<dir>/kvasir_seg_dice_bce_16k \
  --run Focal=<dir>/kvasir_seg_focal_16k --run Tversky=<dir>/kvasir_seg_tversky_16k
```

### 9.4. Đọc độ tin cậy: nhiễu giữa hai lần train

Vì chưa có CI cặp, mục này dùng hai lần chạy CE giống hệt cấu hình làm thước đo. Chênh lệch giữa chúng là mức dao động mà **không** do loss gây ra:

| | Dice | IoU | Precision | Recall | HD95 TB | HD95 trung vị |
|---|---|---|---|---|---|---|
| \|CE#1 − CE#2\|, Kvasir | 0.04 điểm | 0.04 | 0.18 | 0.18 | 0.5 px | **0.7 px** |
| \|CE#1 − CE#2\|, CVC | 0.23 điểm | 0.30 | 0.12 | 0.15 | 0.4 px | 0.2 px |

Một cặp chỉ cho một mẫu của nhiễu, nên ước lượng này thấp và không chắc. Quy tắc dùng ở các mục sau:
- **Rõ:** |Δ| ≥ 1 điểm (HD95: ≥ 1.5 px), đồng thời cùng chiều ở cả hai miền hoặc ở mọi nhóm kích thước.
- **Yếu:** 0.5–1 điểm. Có thể là thật nhưng cần CI cặp hoặc seed thứ hai để khẳng định.
- **Không phân biệt được:** < 0.5 điểm (HD95 < 1 px).

Ngưỡng 0.5–1 điểm cao hơn nhiều so với độ lệch CE#1/CE#2 đo được, vì dao động giữa các seed (thứ tự batch, augmentation) thường lớn hơn dao động do GPU không tất định. Nên chọn ngưỡng thận trọng.

### 9.5. Kết quả

#### 9.5.1. Bảng tổng

**Bảng 9.1.** Trung bình theo ảnh; HD95 tính bằng pixel trên ảnh 256; "% hỏng" là tỷ lệ ảnh có Dice < 0.5; "bỏ sót hẳn" là số ảnh không có pixel dự đoán nào.

| Loss | Tập | Dice | IoU | Precision | Recall | HD95 TB | HD95 tv | % hỏng | Bỏ sót hẳn | Dice cộng dồn |
|---|---|---|---|---|---|---|---|---|---|---|
| CE#1 | Kvasir test | 0.921 | 0.869 | 0.930 | 0.934 | 18.1 | 4.8 | 1.0% | 0 | 0.916 |
| CE#2 | Kvasir test | 0.921 | 0.869 | 0.928 | 0.936 | 17.6 | 4.1 | 2.0% | 0 | 0.915 |
| Dice+BCE | Kvasir test | **0.923** | **0.874** | 0.926 | 0.943 | **17.1** | 5.2 | 2.0% | 0 | 0.918 |
| Focal | Kvasir test | 0.921 | 0.869 | 0.927 | 0.937 | 17.9 | 4.8 | 2.0% | 0 | 0.917 |
| Tversky | Kvasir test | 0.922 | 0.871 | **0.906** | **0.962** | 17.7 | **5.9** | 2.0% | 0 | 0.918 |
| CE 160k | Kvasir test | 0.914 | 0.862 | 0.926 | 0.930 | 16.1 | 5.8 | 3.0% | 0 | 0.912 |
| CE#1 | CVC all | 0.873 | 0.802 | 0.905 | 0.885 | 23.0 | 6.7 | 4.2% | 2 | 0.875 |
| CE#2 | CVC all | 0.870 | 0.799 | 0.904 | 0.884 | 23.4 | 6.9 | 4.9% | 2 | 0.872 |
| Dice+BCE | CVC all | **0.877** | **0.806** | 0.908 | 0.885 | 22.6 | **6.3** | **3.4%** | 1 | 0.875 |
| Focal | CVC all | 0.873 | 0.800 | 0.903 | 0.885 | 22.2 | 7.0 | 3.9% | 1 | 0.876 |
| Tversky | CVC all | 0.872 | 0.797 | **0.876** | **0.909** | **21.8** | **7.6** | 4.1% | 1 | 0.877 |
| CE 160k | CVC all | 0.877 | 0.807 | 0.909 | 0.888 | 22.7 | 6.8 | 3.6% | 4 | 0.882 |

![Hiệu so với CE](figures/loss/delta_vs_ce.png)

**Đọc bảng:**
1. **Dice và IoU gần như không đổi theo loss.** Cả bốn loss nằm trong khoảng 0.920–0.923 (Kvasir) và 0.870–0.877 (CVC). Hiệu lớn nhất so với CE là +0.6 điểm (Dice+BCE ở CVC), thuộc loại "yếu". Với mô hình pretrained mạnh, loss **không** phải đòn bẩy cho chất lượng tổng.
2. **Thứ loss thay đổi là cách phân bổ lỗi giữa vẽ thừa và vẽ thiếu.** Tversky tăng recall **+2.7 điểm** (Kvasir) và **+2.5** (CVC), đổi lại precision giảm **−2.3** và **−2.8**. Hiệu này gấp hơn 10 lần độ lệch CE#1/CE#2, cùng chiều ở cả hai miền và cả ba nhóm kích thước (mục 9.5.4), nên là kết quả **rõ**. Dice không đổi vì hai thay đổi bù trừ nhau.
3. **Dice+BCE nhỉnh nhẹ ở hầu hết metric** (Dice +0.2/+0.6, IoU +0.5/+0.6, HD95 TB −0.7/−0.6, ít ảnh hỏng nhất ở CVC 3.4%) nhưng mọi hiệu đều ở mức "yếu".
4. **Focal ≈ CE**: không metric nào lệch quá 0.5 điểm.

#### 9.5.2. Điểm làm việc Precision–Recall

![Điểm làm việc P–R](figures/loss/precision_recall.png)

Hình này là bằng chứng gọn nhất cho cả thí nghiệm:
- Mỗi loss nằm gần một **đường đồng mức F1** (≈ Dice) nhưng ở **vị trí khác nhau** trên đường đó. Tversky lệch hẳn về phía recall cao, precision thấp; CE, Focal, Dice+BCE tụm lại gần đường chéo P ≈ R. Nói cách khác, loss quyết định mô hình đứng ở đâu trên trục đánh đổi P–R, chứ không đẩy được đường đánh đổi ra ngoài.
- **Mũi tên Kvasir → CVC của mọi loss gần như song song và dài bằng nhau** (recall −4 đến −6 điểm, precision −2 đến −3 điểm). Chuyển miền là một **dịch chuyển chung** tác động lên đặc trưng của mô hình, không phụ thuộc loss.

#### 9.5.3. HD95: biên ở ca điển hình và ca hỏng nặng

![HD95](figures/loss/hd95.png)

- **HD95 trung vị** đo độ chính xác biên ở ca bình thường. Tversky tệ nhất ở cả hai miền: 5.9 px so với 4.5 (CE) ở Kvasir, 7.6 so với 6.8 ở CVC. Đây là hệ quả trực tiếp của việc vẽ to: tỷ lệ dự đoán/thật có trung vị 1.04–1.05 ở mọi nhóm, nên biên dự đoán nằm lệch ra ngoài biên thật khoảng 1 px. Ở Kvasir, hiệu +1.5 px chỉ gấp 2 lần độ lệch CE#1/CE#2 (0.7 px), nên mới ở mức "yếu"; ở CVC hiệu +0.8 px gấp 4 lần độ lệch, nhưng vẫn dưới 1 px.
- **HD95 trung bình** bị ca hỏng nặng kéo lên. Ở CVC, Tversky lại thấp nhất (21.8 so với 23.2 của CE, −1.4 px) vì nó cứu được một phần các polyp lớn bị vẽ thiếu nặng (mục 9.5.4). Dice+BCE có HD95 trung vị CVC thấp nhất (6.3 px).
- Giả thuyết "Tversky làm **đuôi** HD95 xấu đi" bị **bác bỏ**: thứ xấu đi là **trung vị** (biên của ca thường), còn đuôi lại tốt lên nhẹ.

#### 9.5.4. Chuyển miền: mức sụt theo từng loss

**Bảng 9.2.** Mức sụt CVC − Kvasir (điểm %; HD95: px).

| Lần chạy | ΔDice | ΔIoU | ΔPrecision | ΔRecall | ΔHD95 TB | ΔHD95 tv | Dice giữ lại |
|---|---|---|---|---|---|---|---|
| CE#1 | −4.9 | −6.7 | −2.5 | −4.9 | +4.9 | +1.9 | 94.7% |
| CE#2 | −5.0 | −7.0 | −2.5 | −5.2 | +5.9 | +2.8 | 94.5% |
| Dice+BCE | **−4.6** | −6.7 | **−1.8** | **−5.8** | +5.5 | **+1.1** | **95.0%** |
| Focal | −4.8 | −6.9 | −2.4 | −5.2 | +4.3 | +2.2 | 94.8% |
| Tversky | −5.0 | **−7.4** | −3.0 | −5.2 | **+4.1** | +1.7 | 94.6% |
| CE 160k | −3.7 | −5.5 | −1.7 | −4.2 | +6.6 | +1.0 | 95.9% |

![Mức sụt khi chuyển miền](figures/loss/domain_gap.png)

- **Ở lịch 16k, mức sụt Dice của mọi loss nằm trong khoảng 0.4 điểm (−4.6 đến −5.0).** Khoảng này chỉ gấp đôi độ lệch giữa hai lần chạy CE (−4.9 và −5.0). **Không loss nào làm giảm mức sụt khi chuyển miền một cách đáng kể.**
- **ΔRecall của Tversky (−5.2) bằng đúng CE#2.** Tversky nâng recall ở **cả hai miền** cùng một lượng (+2.7 và +2.5), nên khoảng cách giữa hai miền giữ nguyên. Giả thuyết "Tversky có ΔRecall nhỏ nhất" (ghi trước ở 9.6) bị **bác bỏ**.
- Dice+BCE có ΔPrecision nhỏ nhất (−1.8) nhưng ΔRecall lớn nhất (−5.8): nó chuyển phần sụt từ precision sang recall, tổng gần như không đổi.
- CE 160k giữ lại nhiều nhất (95.9%), nhưng chủ yếu vì Dice **trong miền** của nó thấp hơn 0.7 điểm, chứ không phải vì CVC tốt lên nhiều (+0.6). Xem 9.7, ý 4.

#### 9.5.5. Theo nhóm diện tích polyp và kiểu lỗi

**Bảng 9.3.** Theo nhóm diện tích (nhỏ < 5%, vừa 5–15%, lớn ≥ 15% diện tích ảnh). "Thiếu" là % ảnh có dự đoán nhỏ hơn 80% diện tích thật, "thừa" là % ảnh có dự đoán lớn hơn 125% diện tích thật. CE là trung bình CE#1 và CE#2.

| Tập | Nhóm (n) | Loss | Dice | Recall | Precision | Dự đoán/thật | HD95 tv | Thiếu | Thừa | Hỏng |
|---|---|---|---|---|---|---|---|---|---|---|
| Kvasir | nhỏ (24) | CE | 0.892 | 0.917 | 0.900 | 0.98 | 3.9 | 8% | 15% | 2.1% |
| | | Dice+BCE | 0.896 | 0.924 | 0.901 | 0.99 | 3.1 | 4% | 17% | 4.2% |
| | | Focal | 0.887 | 0.923 | 0.886 | 0.99 | 4.3 | 4% | 21% | 4.2% |
| | | Tversky | 0.897 | **0.960** | **0.866** | 1.04 | 3.9 | 4% | 21% | 4.2% |
| Kvasir | vừa (37) | CE | 0.958 | 0.963 | 0.954 | 0.99 | 3.1 | 0% | 1% | 0% |
| | | Tversky | 0.945 | **0.984** | **0.915** | 1.05 | 4.0 | 0% | 5% | 0% |
| Kvasir | lớn (39) | CE | 0.903 | 0.919 | 0.923 | 1.00 | 11.8 | 13% | 10% | 2.6% |
| | | Dice+BCE | 0.908 | 0.932 | 0.919 | 1.01 | 10.0 | 10% | 10% | 2.6% |
| | | Tversky | **0.916** | 0.941 | 0.922 | 1.04 | 12.4 | 8% | 8% | 2.6% |
| CVC | nhỏ (229) | CE | 0.860 | 0.914 | 0.853 | 1.05 | 4.0 | 7% | 13% | 5.7% |
| | | Dice+BCE | **0.870** | 0.921 | 0.856 | 1.06 | 3.7 | 7% | 12% | **4.4%** |
| | | Focal | 0.860 | 0.916 | 0.846 | 1.06 | 4.0 | 7% | 15% | 4.8% |
| | | Tversky | 0.851 | **0.939** | **0.810** | **1.13** | 5.0 | 6% | **24%** | 5.2% |
| CVC | vừa (263) | CE | 0.896 | 0.903 | 0.922 | 1.01 | 6.8 | 12% | 6% | 2.3% |
| | | Tversky | 0.897 | 0.924 | 0.898 | 1.05 | 7.8 | 9% | 7% | 2.3% |
| CVC | lớn (120) | CE | 0.839 | 0.788 | 0.964 | 0.90 | 24.0 | 30% | 1% | 7.5% |
| | | Dice+BCE | 0.837 | 0.777 | 0.968 | **0.86** | **30.8** | **38%** | 0% | 5.8% |
| | | Focal | 0.840 | 0.784 | 0.968 | 0.89 | 25.4 | 32% | 0% | 7.5% |
| | | Tversky | **0.858** | **0.820** | 0.953 | **0.98** | **21.2** | **22%** | 0% | 5.8% |

Bảng đầy đủ cho mọi lần chạy (kể cả CE#1, CE#2 riêng, CE 160k, Focal/Dice+BCE ở nhóm vừa) ở `report/tables/loss_by_size.csv`.

![Hiệu so với CE theo nhóm diện tích](figures/loss/by_size_delta.png)

![Recall, Precision, tỷ lệ diện tích theo nhóm](figures/loss/by_size_pr.png)

![Cơ cấu lỗi theo nhóm diện tích](figures/loss/error_modes.png)

Hàng đầu heatmap (CE#2 − CE#1) cho thấy nhiễu theo từng ô thường dưới 0.5 điểm. Ngoại lệ là HD95 trung vị ở nhóm lớn (−1.2 / −1.3 px): nhóm này ít ảnh và HD95 của polyp lớn dao động mạnh.

**Tversky: đúng cơ chế, nhưng là con dao hai lưỡi theo kích thước polyp.**
- **Polyp lớn ở CVC**, nơi lỗi chủ đạo khi chuyển miền (mục 8.4, cơ chế 1): recall +3.2, Dice +1.9, tỷ lệ dự đoán/thật 0.90 → 0.98, ảnh bị vẽ thiếu nặng giảm từ 30% xuống **22%**, HD95 trung vị −2.8 px. Đây là cải thiện lớn nhất trong toàn thí nghiệm, và nó nhắm đúng chỗ mục 8 chỉ ra.
- **Polyp nhỏ ở CVC**: precision −4.2, tỷ lệ dự đoán/thật 1.13, ảnh vẽ thừa > 25% tăng từ 13% lên **24%**, Dice −0.8. Polyp nhỏ vốn đã bị vẽ to do đầu ra 1/4 độ phân giải (mục 8.3). Tversky phạt FN gấp 2.3 lần FP, nên càng kéo biên ra thêm.
- Cộng lại theo tỷ lệ 229/263/120 ảnh CVC, lợi ở polyp lớn và thiệt ở polyp nhỏ **triệt tiêu nhau**. Vì vậy Dice tổng không đổi.

**Dice+BCE: ngược lại với Tversky theo kích thước.**
- **Polyp nhỏ CVC**: Dice +1.1, recall +0.7, ít ảnh hỏng nhất (4.4%). Khớp cơ chế: thành phần Dice chuẩn hóa theo từng ảnh nên polyp nhỏ nặng ngang polyp lớn.
- **Polyp lớn CVC**: vẽ thiếu **nặng hơn** CE (38% ảnh thiếu > 20%, tỷ lệ dự đoán/thật 0.86, HD95 trung vị +6.8 px). Lý do: khi thay một nửa CE (vốn trọng số theo pixel, tức ưu tiên polyp lớn) bằng Dice theo ảnh, polyp lớn mất bớt trọng số tương đối trong gradient.

**Focal: trong nhiễu ở mọi ô**, trừ precision polyp nhỏ ở Kvasir (−1.5, 24 ảnh). Đó là dấu hiệu yếu của "thêm FP ở vùng khó" như dự đoán.

#### 9.5.6. Hội tụ và chọn checkpoint

![Đường cong huấn luyện](figures/loss/train_curves.png)

- Mọi loss hội tụ ổn định với lr 6e-5, không phân kỳ.
- **Focal và Tversky có val tốt nhất ở iter 16k (iter cuối)**, còn CE và Dice+BCE ở 14k. Với Tversky, val mIoU vẫn đang tăng (0.925 → 0.927), nên có thể còn **thiếu lịch train**. Khi diễn giải, cần lưu ý Tversky có thể nhích thêm nếu train dài hơn.
- Val mIoU của Tversky thấp hơn hẳn các loss khác (0.927 so với 0.938–0.940), nhưng Dice test thì ngang. Lý do: mIoU cộng dồn pixel phạt mạnh phần vẽ to trên lớp nền. **Tiêu chí chọn checkpoint vì thế hơi bất lợi cho Tversky**, nhưng được giữ nguyên để thí nghiệm có kiểm soát.
- Panel giữa cho thấy thiên lệch Recall − Precision trên val. Tversky luôn ở mức +4 đến +9 điểm suốt quá trình train; các loss khác hội tụ về khoảng 0. Thiên lệch "vẽ to" được hình thành ngay từ đầu, không phải tác dụng phụ của checkpoint cuối.

#### 9.5.7. Ảnh lỗi: cùng những ca khó, bất kể loss

Mỗi hàng là hàng "dự đoán" trong hình 5 ảnh kém nhất của một lần chạy. Màu: xanh lá = đúng (TP), đỏ = vẽ thừa (FP), xanh dương = bỏ sót (FN). Tiêu đề ô ghi tên ảnh, Dice và diện tích polyp; dưới ô là tỷ lệ dự đoán/thật.

![5 ảnh kém nhất CVC theo từng loss](figures/loss/worst5_cvc_by_loss.png)

![5 ảnh kém nhất Kvasir theo từng loss](figures/loss/worst5_kvasir_by_loss.png)

**Bảng 9.4.** Dice của các ca khó lặp lại giữa các lần chạy. "> x" nghĩa là ảnh không nằm trong 5 ảnh kém nhất của lần chạy đó, tức Dice lớn hơn x (Dice của ảnh thứ 5).

| Ảnh (diện tích) | Hiện tượng | CE#1 | CE#2 | Dice+BCE | Focal | Tversky | CE 160k |
|---|---|---|---|---|---|---|---|
| CVC 52 (1.0%) | polyp phẳng, tối: bỏ sót hẳn | 0.00 | 0.00 | 0.00 | 0.00 | **> 0.20** | 0.00 |
| CVC 559 (0.3%) | polyp rất nhỏ, cùng màu niêm mạc: bỏ sót hẳn | 0.00 | 0.00 | **> 0.12** | 0.00 | 0.00 | 0.00 |
| CVC 154 (0.5%) | vùng niêm mạc cam sáng: vẽ thừa gấp 18–40 lần | 0.07 | 0.12 | 0.05 | 0.08 | 0.05 | > 0.02 |
| CVC 424 (2.3%) | polyp trong lòng ống tối | 0.07 | > 0.12 | 0.00 | > 0.12 | 0.00 (+ FP ở thành sáng) | > 0.02 |
| CVC 15 (32.8%) | polyp có cuống: chỉ tô đầu | 0.08 | 0.07 | 0.09 | 0.09 | **> 0.20** | > 0.02 |
| CVC 25 (45.8%) | polyp có cuống: chỉ tô đầu | > 0.08 | 0.11 | 0.12 | 0.12 | 0.11 | > 0.02 |
| CVC 585 (2.2%) | dịch vàng phản sáng | > 0.08 | > 0.12 | > 0.12 | > 0.12 | **0.20** (vẽ thừa ×8) | > 0.02 |
| Kvasir ck2bxw18 (30.6%) | tổn thương phẳng: chỉ tô phần gồ | 0.21 | 0.22 | 0.22 | 0.23 | 0.23 | 0.25 |
| Kvasir cju32zhb (25.2%) | nếp gấp cùng vân sát polyp: vẽ thừa | 0.56 | 0.55 | 0.55 | 0.57 | 0.54 | 0.56 |
| Kvasir cju3ykam (1.7%) | polyp nhỏ cạnh vùng sáng + cấu trúc giống polyp | 0.56 | 0.53 | 0.47 | 0.56 | **0.40** (vẽ thừa ×3.7) | 0.48 |
| Kvasir cju15l5u (3.5%) | polyp nhỏ bị vẽ thiếu (dự đoán/thật 0.37) | 0.54 | 0.50 | 0.54 | 0.50 | **> 0.68** | > 0.56 |

Ở CE 160k, ảnh thứ 5 kém nhất ở CVC chỉ đạt Dice 0.02, nên "> 0.02" không cho biết các ca 154, 15, 25 khá hơn bao nhiêu.

Bảng và hình gom lại thành **hai loại lỗi có bản chất khác nhau**. Đây là phần mở rộng của mục 8.4:

1. **Lỗi biểu diễn (bất biến theo loss).** ck2bxw18, cju32zhb, CVC 154 và phần lớn CVC 52/559 có Dice gần như **giống hệt nhau qua 6 lần chạy** (vd. ck2bxw18: 0.21–0.25; cju32zhb: 0.54–0.57). Ở những ca này, đặc trưng của encoder **không tách được** polyp khỏi nền: logit của pixel polyp nằm sâu dưới ngưỡng (bỏ sót), hoặc logit của nếp gấp/vùng sáng nằm cao trên ngưỡng (vẽ thừa). Đổi loss chỉ đổi trọng số gradient quanh ngưỡng nên không chạm tới. Muốn sửa phải sửa đặc trưng: thêm dữ liệu có hình thái này (polyp phẳng, có cuống), augmentation hình học, độ phân giải đầu ra cao hơn, hoặc thống nhất quy ước nhãn (cuống polyp).
2. **Lỗi ở biên quyết định (nhạy với loss).** CVC 15 (có cuống), CVC 52, Kvasir cju15l5u: Tversky kéo chúng ra khỏi nhóm tệ nhất; CVC 559 được Dice+BCE cứu. Logit của các pixel này nằm **gần ngưỡng**: mô hình "thấy" polyp nhưng chưa đủ tự tin. Ngược lại, CVC 585, 424 và Kvasir cju3ykam **xấu đi** với Tversky, vì vùng sáng/dịch vàng cũng nằm gần ngưỡng và bị kéo vào mặt nạ.

Theo bảng 9.3, ở polyp lớn CVC, Tversky giảm tỷ lệ ảnh vẽ thiếu nặng từ 30% xuống 22%. Có thể ước lượng thô: khoảng **1/4 ca vẽ thiếu nặng thuộc loại 2** (sửa được bằng cách dịch điểm làm việc), còn **3/4 thuộc loại 1** (cần sửa đặc trưng hoặc dữ liệu).

### 9.6. Đối chiếu với giả thuyết đã ghi trước

Giả thuyết được rút từ cơ chế gradient của từng loss và bản chất lỗi ở mục 8.4, và ghi ra trước khi có số liệu.

| Loss | Giả thuyết (ghi trước) | Kết quả | Kết luận |
|---|---|---|---|
| **Dice+BCE** | Dice nhích lên chút ít, chủ yếu ở polyp nhỏ; recall nhóm nhỏ ↑ | Dice +0.2 / +0.6; Dice nhóm nhỏ CVC +1.1, recall nhỏ +0.7 / +0.7 | **Đúng hướng**, mức yếu |
| | Ít bỏ sót hẳn hơn; HD95 đuôi ↓ | Bỏ sót hẳn CVC 2 → 1 (ảnh 559); HD95 TB −0.7 / −0.6 | Đúng hướng, quá ít ca để khẳng định |
| | (Dấu hiệu bác bỏ: thay đổi nằm ở polyp lớn) | Polyp lớn CVC **xấu đi** (thiếu > 20%: 30% → 38%) | Bổ sung: lợi ở polyp nhỏ, thiệt ở polyp lớn |
| **Focal** | Gần CE; HD95 trung vị ↓ nhẹ | Gần CE ở mọi metric; HD95 trung vị 4.8 / 7.0 (CE 4.5 / 6.8) | **Gần CE: đúng.** HD95 ↓: không thấy |
| | Có thể thêm FP ở vùng khó | Precision nhóm nhỏ Kvasir −1.5, vẽ thừa 15% → 21% | Dấu hiệu yếu, đúng hướng |
| **Tversky** | Recall ↑, precision ↓, dự đoán/thật > 1; precision polyp nhỏ giảm thêm | R +2.7 / +2.5, P −2.3 / −2.8; dự đoán/thật 1.04–1.13; precision nhỏ CVC 0.853 → 0.810 | **Đúng, rõ** |
| | Dice gần CE | +0.1 / +0.1 | **Đúng** |
| | **ΔRecall khi chuyển miền nhỏ nhất** | ΔRecall −5.2, bằng CE (−4.9 / −5.2) | **Sai**: recall tăng đều ở hai miền, khoảng cách giữ nguyên |
| | Recall polyp lớn CVC ↑ | 0.788 → 0.820; vẽ thiếu nặng 30% → 22% | **Đúng**: cải thiện lớn nhất của thí nghiệm |
| | HD95 đuôi ↑ | HD95 TB CVC −1.4 px; trung vị +0.8 / +1.5 px | **Sai về đuôi**; thứ xấu đi là trung vị |

### 9.7. Kết luận

1. **Trong miền, đổi loss không cải thiện chất lượng tổng.** Dice của bốn loss chênh nhau tối đa 0.3 điểm ở Kvasir và 0.6 điểm ở CVC. Hiệu ứng **rõ** duy nhất là Tversky dịch điểm làm việc sang phía recall (R +2.7, P −2.3), kèm biên ca điển hình rộng hơn khoảng 1 px (HD95 trung vị 4.5 → 5.9; hiệu này mới gấp 2 lần nhiễu CE#1/CE#2 nên còn ở mức "yếu"). Dice+BCE nhỉnh nhẹ ở hầu hết metric nhưng chưa vượt ngưỡng "yếu". Focal không khác CE.
2. **Khi chuyển miền, không loss nào làm mức sụt nhỏ đi đáng kể.** ΔDice nằm trong khoảng −4.6 đến −5.0 điểm và ΔRecall trong khoảng −4.9 đến −5.8 điểm ở mọi loss. Mũi tên Kvasir → CVC trên mặt phẳng P–R song song nhau. Kết luận chính: **dịch chuyển miền Kvasir → CVC nằm ở đặc trưng (encoder thấy polyp CVC "kém polyp" hơn), không nằm ở hàm mục tiêu**. Loss chỉ chọn điểm làm việc trên đường cong mà đặc trưng cho phép. Giả thuyết "Tversky giảm mức sụt recall" bị bác bỏ.
3. **Đánh đổi theo kích thước polyp mới là khác biệt thật giữa các loss.** Tversky cứu **polyp lớn có cuống** ở CVC (vẽ thiếu nặng 30% → 22%, Dice +1.9), đúng lỗi chủ đạo của mục 8. Nhưng nó làm **polyp nhỏ** bị vẽ to thêm (vẽ thừa 13% → 24%). Dice+BCE thì ngược lại: lợi cho polyp nhỏ, thiệt cho polyp lớn. Không có loss nào thắng ở mọi nhóm.
4. **Lịch train: CE 160k không tốt hơn CE 16k.** CE 160k so với CE 16k: Dice Kvasir −0.7, Dice CVC +0.6, ngược chiều nhau và đều ở mức "yếu". CE 160k còn bỏ sót hẳn nhiều ảnh CVC hơn (4 so với 2). Tỷ lệ giữ lại 95.9% của nó chủ yếu do điểm trong miền thấp hơn. **Lịch 16k là đủ.** 10 lần compute không cải thiện, nhưng cũng không làm hại khả năng chuyển miền.
5. **Khuyến nghị.**
   - Mặc định: **Dice+BCE** (hoặc giữ CE). Ổn định, nhỉnh nhẹ, không tạo thiên lệch P/R.
   - Ứng dụng sàng lọc, nơi bỏ sót polyp nguy hiểm hơn vẽ thừa: **Tversky** cho +2.5 điểm recall ở CVC mà Dice không giảm. Đổi lại precision giảm 2.8 điểm, polyp nhỏ bị vẽ to, và FP ở vùng sáng/dịch vàng tăng (CVC 585, 424).
   - Trước khi chọn Tversky, nên thử **hạ ngưỡng quyết định của CE** (vd. p > 0.3–0.4). Kết quả 9.5.2 cho thấy Tversky chủ yếu dịch điểm làm việc, nên một ngưỡng thấp hơn có thể cho cùng điểm P–R mà không cần train lại. Đây là thí nghiệm rẻ nên làm tiếp (cần lưu xác suất thay vì mặt nạ khi dự đoán).
   - Muốn giảm mức sụt chuyển miền thì phải tác động vào **đặc trưng và dữ liệu**, không phải loss: augmentation hình học/hình thái cho polyp phẳng và có cuống, decoder độ phân giải cao hơn cho polyp nhỏ, thống nhất quy ước nhãn cuống polyp giữa hai bộ dữ liệu, hoặc domain adaptation (vd. hiệu chỉnh BN/ngưỡng trên dữ liệu đích không nhãn).

**Mức độ chắc chắn:** mỗi loss chỉ có một lần chạy (CE hai lần), và chưa có CI cặp theo ảnh (mục 9.3). Các kết luận về Tversky (dịch P/R, polyp lớn CVC) đứng vững vì hiệu lớn hơn 10 lần độ lệch CE#1/CE#2 và nhất quán ở cả hai miền, ba nhóm kích thước. Các kết luận về Dice+BCE và Focal là **xu hướng**, cần seed thứ hai hoặc CI cặp để khẳng định.


## 10. Baseline SAM zero-shot (vit_b, tập test)

SAM ViT-B nguyên bản, không train lại; gợi ý sinh từ nhãn; chạy trên ảnh gốc, chấm trên lưới 256 x 256. Chạy trên GPU Mac (MPS), khoảng 2.8 s/ảnh. Chi tiết thiết kế: `docs/sam.md`. Chưa chạy: P0 (không gợi ý) và vit_h (để chạy trên Colab).

| Kiểu gợi ý | Kvasir-SEG (n=100) | CVC-ClinicDB (n=61) |
|---|---|---|
| 1 điểm tâm, SAM tự chọn mặt nạ (`point_top`) | 0.521 ± 0.362 | 0.425 ± 0.350 |
| 1 điểm tâm, chọn bằng nhãn (`point_oracle`) | 0.847 ± 0.177 | 0.780 ± 0.241 |
| 3 điểm dương + 3 điểm âm (`points`) | 0.826 ± 0.166 | 0.798 ± 0.198 |
| Hộp lệch tối đa 20 px (`box_jitter_px`) | 0.905 ± 0.124 | 0.829 ± 0.189 |
| Hộp lệch tối đa 10% (`box_jitter_rel`) | 0.890 ± 0.130 | 0.891 ± 0.150 |
| Hộp chính xác (`box`) | 0.906 ± 0.148 | 0.898 ± 0.150 |

Dice trung bình ± độ lệch chuẩn. Bảng đầy đủ (IoU, precision, recall, HD95): `report/tables/sam_zeroshot.csv`.

Quan sát ban đầu:
1. **Với một điểm, SAM có mặt nạ đúng nhưng chọn sai.** Cùng một điểm, nếu chọn mặt nạ bằng nhãn thì Dice tăng từ 0.52 lên 0.85 (Kvasir). Một trong 3 mặt nạ SAM sinh ra thường đã đúng, nhưng điểm IoU SAM tự dự đoán lại ưu tiên mặt nạ khác, thường là vùng lớn hơn polyp (precision chỉ 0.46–0.65, recall 0.78–0.88).
2. **Gợi ý càng định vị rõ, SAM càng gần mô hình chuyên biệt:** hộp chính xác đạt khoảng 0.90 Dice trên cả hai bộ. Điều này ủng hộ giả thuyết H3: điểm yếu chính của SAM là định vị và chọn mặt nạ, chưa hẳn là vẽ đường biên.
3. **Hộp thất bại với polyp rất lớn.** Ba ca tệ nhất của Kvasir với gợi ý hộp là polyp chiếm 43%, 67% và 72% diện tích ảnh (Dice 0.00, 0.37, 0.02): hộp gần trùm cả khung hình, và SAM tô vùng viền đen ngoài khung nội soi thay vì tô polyp. Vì vậy nhóm polyp lớn có Dice hộp thấp hơn nhóm vừa (Kvasir: 0.849 so với 0.940).
4. **Polyp nhỏ trên CVC nhạy với độ lệch của hộp:** Dice giảm từ 0.868 (hộp chính xác) xuống 0.770 khi lệch tối đa 20 px, vì 20 px là rất lớn so với một polyp nhỏ trong ảnh 384 x 288.

Đối chiếu tài liệu (chỉ để kiểm tra mức hợp lý, không so trực tiếp): Polyp SAM 2 báo SAM với hộp đạt mDice 0.855 trên toàn bộ Kvasir-SEG và 0.906 trên toàn bộ CVC-ClinicDB, cùng khoảng với kết quả ở đây. Họ dùng điểm ngẫu nhiên, đánh giá trên toàn bộ dữ liệu và không nêu rõ kích thước mô hình, nên các con số không so sánh trực tiếp được. Nhóm polyp lớn của CVC chỉ có 4 ảnh, nên kết luận theo nhóm này chưa chắc chắn.

![Bậc thang gợi ý](figures/sam_prompt_ladder.png)

![Ví dụ Kvasir-SEG](figures/sam_examples_kvasir_seg.png)

## 11. Hạn chế và việc tiếp theo

1. **ISIC 2018 và PH2 chưa tải.** Máy chủ ISIC chỉ đạt khoảng 0.1–0.2 MB/s, mà ảnh train và test nặng khoảng 13.5 GB (ước tính hơn 15 giờ). Phương án đã khảo sát: bản sao trên Hugging Face (`surajbijjahalli/ISIC2018`, đủ 2594/100/1000 ảnh kèm mặt nạ) tải nhanh hơn nhiều, nhưng không có mã ảnh gốc. Có thể tải các file mặt nạ chính thức (khoảng 37 MB) từ ISIC để so khớp từng mặt nạ, vừa khôi phục tên file vừa xác minh bản sao. Link Dropbox chính thức của PH2 hiện không trả về file. Khi thêm, chỉ cần bổ sung một mục trong `configs/datasets.yaml` và một nhánh giao thức chia tập.
2. **Chưa đối chiếu trực tiếp với code FCBFormer.** Hàm chia tập được viết lại theo đúng từng bước của `split_ids()` (cùng tham số và thứ tự gọi), và số lượng 800/100/100, 490/61/61 khớp với paper. Nhưng chưa chạy chính code của họ để so từng tên file.
3. **Chia tập theo video cho CVC-ClinicDB.** Để có tập test CVC không rò rỉ, cần bảng ánh xạ khung hình sang 31 video gốc rồi chia theo video. Đề xuất làm sau nếu nhóm cần kết quả train/test trong CVC đáng tin.
4. **Ảnh Kvasir-SEG có ô hiển thị của máy nội soi** (55.4% ảnh có ô ScopeGuide đen hoặc xanh ở góc dưới bên trái; chữ chú thích đè lên mô). Đã đo và thêm preset tiền xử lý `clean` / `clean_color` (mục 7.7), mặc định vẫn giữ nguyên như paper nền. Cần thí nghiệm ở giai đoạn 2 để biết có nên bật hay không; khi phân tích lỗi nên để ý mô hình có bị ô này đánh lừa không.
5. **Thí nghiệm loss mới có 1 seed mỗi loss (CE: 2 lần) và chưa có CI cặp theo ảnh.** Việc tiếp theo theo thứ tự ưu tiên: (a) tải `per_image.csv` của 5 lần chạy từ tab *Output* trên Kaggle và chạy `compare_runs.py` (lệnh ở mục 9.3) để có CI cặp + Wilcoxon; (b) quét ngưỡng quyết định của CE (lưu xác suất thay vì mặt nạ) để xem hạ ngưỡng có cho cùng điểm P–R với Tversky không; (c) seed thứ hai cho Dice+BCE và Tversky; (d) train Tversky dài hơn 16k vì val vẫn đang tăng ở iter cuối.
6. **Tiêu chí chọn checkpoint (mIoU val cộng dồn pixel) hơi bất lợi cho loss vẽ to như Tversky** (mục 9.5.6). Có thể bổ sung tiêu chí Dice theo ảnh trên val để kiểm tra độ nhạy của kết luận.

## 12. Tái lập

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/make_splits.py
python scripts/check_data.py      # chưa có ảnh: thêm --manifest-only để chỉ tính bảng từ manifest
python scripts/analyze_artifacts.py                 # mục 7.7
python scripts/prepare_data.py --preprocess clean   # tùy chọn: dữ liệu đã tiền xử lý
python scripts/train_segformer.py --loss tversky --max-iters 16000 --eval-interval 2000 \
    --work-dir outputs/segformer_b2/kvasir_seg_tversky_16k     # mục 9 (GPU; trên Kaggle dùng notebook)
python scripts/compare_runs.py --run "SegFormer-B2 (CE)=<work-dir>" --out report/figures/segformer --prefix segformer  # mục 8
python scripts/loss_study.py       # mục 9: bảng report/tables/loss_*.csv + hình report/figures/loss/ từ notebooks/dl-segformer_*.ipynb
python scripts/run_sam_zeroshot.py --model vit_b --split test --save-masks && python scripts/summarize_sam.py   # mục 10
pytest -q
```
