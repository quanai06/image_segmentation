# Báo cáo công việc: SegFormer-B2 — chuyển miền, bản chất lỗi, thí nghiệm đổi loss

Phạm vi: SegFormer-B2 train trên Kvasir-SEG, đánh giá trên Kvasir test (trong miền) và toàn bộ CVC-ClinicDB (chuyển miền).
Báo cáo kỹ thuật đầy đủ (số liệu, hình, lập luận): [report.md](report.md) mục 8 và 9. Tài liệu này ghi lại **đã làm gì, vì sao làm vậy, đã kiểm tra tới đâu và còn lại việc gì**.

## Cập nhật 05/12/2026: thí nghiệm loss đã có kết quả

| # | Yêu cầu | Trạng thái | Ở đâu |
|---|---|---|---|
| 1 | SegFormer ảnh hưởng thế nào tới phân đoạn và chuyển miền Kvasir → CVC (Dice, IoU, HD95) | **Xong** | report 8.1–8.3, 8.5 |
| 2 | Phân tích bản chất lỗi | **Xong**, bổ sung bằng chứng từ 6 lần chạy: tách lỗi *biểu diễn* (bất biến theo loss) và lỗi *ở biên quyết định* (nhạy với loss) | report 8.4, 9.5.7 |
| 3 | Thí nghiệm đổi loss (Dice+BCE, Focal, Tversky α=0.3 β=0.7), so P/R/HD95 trong miền và chuyển miền | **Xong**: 5 lần chạy 16k (CE ×2) + CE 160k; 4 bảng, 10 hình, đối chiếu giả thuyết, kết luận | report 9.4–9.7 |

Kết luận chính của thí nghiệm loss:
1. **Loss không đổi chất lượng tổng.** Dice của 4 loss chênh nhau ≤ 0.6 điểm.
2. **Loss chỉ dịch điểm làm việc P–R.** Tversky cho recall +2.7 / +2.5, precision −2.3 / −2.8 (Kvasir / CVC), HD95 trung vị rộng thêm khoảng 1 px.
3. **Không loss nào giảm được mức sụt chuyển miền.** ΔDice nằm trong khoảng −4.6 đến −5.0 ở mọi loss; ΔRecall của Tversky bằng CE. Dịch chuyển miền nằm ở **đặc trưng**, không ở hàm mục tiêu. Giả thuyết "Tversky giảm mức sụt recall" **bị bác bỏ**.
4. **Khác biệt thật nằm theo kích thước polyp.** Tversky cứu polyp lớn có cuống ở CVC (vẽ thiếu nặng 30% → 22%, Dice +1.9) nhưng vẽ to polyp nhỏ (vẽ thừa 13% → 24%). Dice+BCE thì ngược lại.
5. **CE 160k không tốt hơn CE 16k** (Dice Kvasir −0.7, CVC +0.6). Lịch 16k là đủ.

Việc đã làm trong đợt này:
- `scripts/loss_study.py` (mới): đọc output đã lưu trong `notebooks/dl-segformer_*.ipynb` (log train/val, metric cuối, bảng theo diện tích, 5 ảnh tệ nhất, ảnh nhúng), sinh `report/tables/loss_*.csv` và `report/figures/loss/*.png`. Không cần GPU hay checkpoint.
- report mục 9 viết lại hoàn toàn; cập nhật mục 1 (trạng thái), 2 (cấu trúc), 8.5 (lịch train), 10, 11; README (lệnh, tiến độ).
- Dọn repo:
  - Xóa `notebooks/dl-segformer.ipynb`: trùng từng byte với `dl-segformer_dice_bce.ipynb`.
  - Xóa `dl-segformer.ipynb` ở gốc: bản mẫu cũ (`MAX_ITERS=200`, chưa có `LOSS`). Thay bằng bản mẫu mới nhất `notebooks/train_segformer_kaggle.ipynb`; bản này trước đó chỉ nằm trong `Kaggle/` (bị gitignore) nên nhóm không lấy được.
  - Xóa `scripts/__pycache__`.
- Kiểm tra tiến độ:
  - Commit `9c01cd5` đã gỡ `tests/`, nhưng report vẫn ghi "19/19 đạt". Đã ghi chú lại trong report.
  - U-Net chưa có kết quả trong repo.
  - Merge `origin/cuc` vào `main`: gộp code U-Net, SAM zero-shot, logging của `main` với SegFormer và thí nghiệm loss; giữ lại `tests/test_data_pipeline.py` và `pytest` mà nhánh `cuc` đã gỡ. SAM thành mục 10 của report. `pytest -q` (trừ test SAM cần `segment_anything`): 25 đạt.

Còn lại (ưu tiên giảm dần):

| Việc | Ước lượng | Ghi chú |
|---|---|---|
| Tải `per_image.csv` + `log.jsonl` của 5 version từ tab *Output* trên Kaggle, chạy `compare_runs.py` (lệnh ở report 9.3) để có CI cặp theo ảnh + Wilcoxon | 30 phút | Hiện chỉ có thước đo nhiễu từ CE#1 so với CE#2 |
| Quét ngưỡng quyết định của CE (lưu xác suất): hạ ngưỡng có cho cùng điểm P–R với Tversky không | 1 giờ GPU | Nếu có, không cần Tversky cho mục tiêu recall |
| Seed thứ 2 cho Dice+BCE và Tversky; Tversky train dài hơn (val còn tăng ở 16k) | khoảng 7–10 giờ GPU | |
| U-Net: ghi mặt nạ vào `analysis/pred/`, chạy `analyze_errors.py` + `compare_runs.py` | nhóm U-Net | So CNN với Transformer bằng cùng metric |
| Khôi phục `tests/test_preprocess.py`, `test_segformer.py` (`git checkout 9c01cd5^ -- tests/test_preprocess.py tests/test_segformer.py`) nếu nhóm muốn giữ kiểm thử | 10 phút | |

---

*Phần dưới đây là nhật ký ngày 28/11/2026 (trước khi có kết quả loss), giữ nguyên để tra cứu.*

## Tóm tắt

| # | Yêu cầu | Trạng thái | Ở đâu |
|---|---|---|---|
| 1 | SegFormer ảnh hưởng thế nào tới phân đoạn và chuyển miền Kvasir → CVC (Dice, IoU, HD95) | **Xong**: số liệu từ lần train 160k iter đã có | report mục 8.1–8.3, 8.5 |
| 2 | Phân tích bản chất lỗi | **Xong**: 5 cơ chế lỗi, có hình minh họa và số liệu | report mục 8.4 |
| 3 | Thí nghiệm có kiểm soát: giữ mô hình, chỉ đổi loss (Dice+BCE, Focal, Tversky α=0.3 β=0.7), so Precision/Recall/HD95 trong miền và chuyển miền | **Đã chuẩn bị xong, chưa có số liệu**: code, notebook, script vẽ đã sẵn sàng và đã chạy thử; còn phải chạy 4 lần trên Kaggle (khoảng 14 giờ GPU) | report mục 9 |

Năm điểm chính:
1. SegFormer-B2 đạt **Dice 0.914** trong miền và **0.877** khi chuyển sang CVC, tức giữ được **95.9%**. Mức sụt nhỏ: CI 95% của ΔDice là [−0.076, +0.003], còn chạm 0 khi tính đúng tương quan giữa các khung video CVC.
2. Khi chuyển miền, mô hình **vẽ thiếu chứ không vẽ bậy**: recall giảm 4.2 điểm, precision chỉ giảm 1.7 điểm; FN chiếm 61% → 66% số pixel sai.
3. Mức sụt **không phải do CVC nhiều polyp nhỏ**. Tính lại theo tỷ lệ kích thước của Kvasir, Dice CVC vẫn chỉ 0.870. Sụt nhiều nhất ở **polyp lớn**: recall 0.894 → 0.785, HD95 trung vị 12 → 26 px.
4. Biên của ca thành công vẫn tốt như trong miền (HD95 trung vị 5.8 → 6.8 px). Thứ tăng lên là **số ca hỏng nặng** (HD95 > 50 px: 9.0% → 12.7%; có 4 ảnh bỏ sót hẳn).
5. Vì lỗi chủ đạo là FN, thí nghiệm loss có một giả thuyết cụ thể để kiểm chứng: **Tversky (β > α) sẽ giảm mức sụt recall**, đổi lại precision giảm. Giả thuyết được ghi ra **trước khi chạy** (report mục 9.5).

## 1. Kết quả SegFormer-B2 (yêu cầu 1)

Dữ liệu dùng: output của lần train đầy đủ trên Kaggle (`Kaggle/results/.../segformer_b2/kvasir_seg/`: `results.json`, `log.jsonl`, `analysis/per_image.csv`, mặt nạ dự đoán). Không train lại.

| Tập | n | Dice | IoU | Precision | Recall | HD95 TB | HD95 trung vị | Bỏ sót hẳn |
|---|---|---|---|---|---|---|---|---|
| Kvasir-SEG test | 100 | 0.914 [0.885, 0.937] | 0.862 | 0.926 | 0.930 | 16.1 | 5.8 | 0 |
| CVC-ClinicDB all | 612 | 0.877 [0.846, 0.905] | 0.807 | 0.909 | 0.888 | 22.7 | 6.8 | 4 |

Cách tính (để nhóm dùng thống nhất, kể cả cho U-Net):
- Metric **trung bình theo ảnh**. Dice cộng dồn pixel kiểu mmseg (0.912 / 0.882) vẫn được ghi kèm, nhưng con số đó bị vài polyp lớn chi phối: 10% ảnh tệ nhất gánh 65% số pixel sai ở Kvasir.
- **HD95** đối xứng, tính bằng pixel trên ảnh 256. Ảnh dự đoán rỗng được tính bằng đường chéo ảnh, 362 px. Vì vậy HD95 trung bình CVC ở đây (22.7) cao hơn số trong `analysis/summary.md` cũ (20.5), vốn bỏ qua 4 ảnh rỗng.
- **CI 95% bằng block bootstrap** cho CVC, mỗi khối là 20 khung liên tiếp. CVC gồm khung hình từ khoảng 31 video, các khung kề nhau gần như giống nhau, nên bootstrap theo ảnh sẽ cho CI hẹp giả tạo. Đã thử tách ranh giới video bằng độ khác nhau giữa hai khung liên tiếp nhưng không tách sạch được, nên dùng khối cố định.

Ảnh hưởng của SegFormer, tóm tắt từ report mục 8.5:
- Encoder Transformer có attention toàn cục và pretrained ImageNet nên nhận polyp theo hình dạng và ngữ cảnh. Kết quả là mô hình không nhạy với màu, độ sáng, khung hay ô ScopeGuide, và ít báo nhầm (FP tách rời polyp chỉ 2–4%).
- Mặt trái: polyp trái hình mẫu (có cuống, phẳng, rất lớn, nhiều polyp) bị khoanh thiếu. Đây là nguồn chính của mức sụt khi chuyển miền.
- Đầu ra ở 1/4 độ phân giải (64 × 64) làm polyp nhỏ bị vẽ to (precision nhóm nhỏ 0.85) và đặt một mức sàn cho HD95.
- Lịch 160k iter gần như lãng phí: Dice val dao động trong 0.936–0.944 từ iter 16k trở đi, trong khi train loss vẫn giảm thêm 10 lần.

## 2. Bản chất lỗi (yêu cầu 2)

| Cơ chế | Bằng chứng | Ví dụ |
|---|---|---|
| (1) Polyp lớn có cuống hoặc phần phẳng: chỉ tô phần đầu nhô lên. **Lỗi chủ đạo khi chuyển miền**, một phần do CVC gán nhãn cả cuống | recall polyp lớn CVC 0.785, precision 0.967; 29% ảnh lớn bị vẽ thiếu > 20% diện tích | CVC 14, 20, 25; Kvasir ck2bxw18 |
| (2) Polyp nhỏ, phẳng, tương phản thấp: bỏ sót hẳn | 4 ảnh CVC rỗng; bỏ sót 31/659 vùng polyp ở CVC, 0/107 ở Kvasir; Dice CVC nhóm ΔE thấp 0.846 | CVC 52, 71, 204, 559 |
| (3) Vùng sáng, dịch vàng, nếp gấp: vẽ thừa lớn. **Hiếm** | FP tách rời chỉ 2% tổng FP ở CVC | CVC 154, 585; Kvasir cju32zhb |
| (4) Nhiều polyp: bỏ polyp phụ | Dice 0.791 (nhiều polyp) so với 0.883 (một polyp); bỏ sót 28/89 vùng | — |
| (5) Polyp sát mép vùng nhìn thấy | Dice 0.839 so với 0.893 | — |

Ba yếu tố **không** gây lỗi rõ rệt: ô ScopeGuide, độ sáng ảnh, phản xạ sáng (khác biệt ở yếu tố này thực ra do kích thước polyp). Kết luận: lỗi nằm ở **hình thái polyp và quy ước nhãn**, không phải ở khác biệt bề mặt giữa hai bộ dữ liệu. Vì vậy chuẩn hóa màu hay xóa khung khó mà sửa được.

## 3. Thí nghiệm đổi loss (yêu cầu 3)

### 3.1. Thiết kế và lý do

| Quyết định | Lý do |
|---|---|
| Giữ nguyên mô hình, dữ liệu, augmentation, optimizer, lịch LR, seed 42, batch 16, cách chọn checkpoint (mIoU val Kvasir), ngưỡng 0.5 | Thí nghiệm có kiểm soát: chỉ để loss thay đổi |
| Lịch **16k iter** cho cả 4 loss (khoảng 3.4 giờ/lần trên T4) | 4 × 160k iter ≈ 136 giờ, vượt quota Kaggle; val đã bão hòa từ iter 16k |
| **Chạy lại CE ở 16k** làm mốc | Nếu so với CE 160k thì ảnh hưởng của loss lẫn với ảnh hưởng của độ dài lịch. Bonus: CE 16k so với CE 160k cho biết lịch dài có hại cho chuyển miền hay không |
| Đánh giá val mỗi 2000 iter (bản gốc 16000) | Có 8 điểm để chọn `best.pth` thay vì chỉ lấy checkpoint cuối |
| Loss nhị phân tính trên z = l1 − l0, giữ đầu ra 2 lớp | sigmoid(z) = softmax[:, 1], nên mô hình và `predict` (argmax) giữ nguyên, chỉ hàm mục tiêu đổi |
| Dice và Tversky tính **theo từng ảnh** rồi lấy trung bình | Polyp nhỏ nặng ngang polyp lớn; đây chính là khác biệt bản chất so với CE |
| Focal γ = 2, **α = 0.5** (mặc định mmseg) | α = 0.5 không cân lớp, nên khác biệt so với BCE chỉ đến từ hiệu ứng *focusing*; không trộn thêm một yếu tố cân lớp vào thí nghiệm |
| Mọi loss tính trên logit đã upsample về 256 | Giống CE gốc; tránh mất polyp nhỏ trên lưới 64 × 64 |

Giả thuyết đã ghi trước, chi tiết ở report mục 9.5:

| Loss | Dự đoán |
|---|---|
| Dice+BCE | Recall polyp nhỏ tăng, ít bỏ sót hẳn hơn |
| Focal | Gần CE, có thể thêm FP ở vùng khó |
| Tversky | Recall tăng, precision giảm; mức sụt recall khi chuyển miền nhỏ nhất; đuôi HD95 có thể xấu hơn |

### 3.2. Trạng thái

Chưa có số liệu. Bảng 9.1–9.3 trong report đang để trống và sẽ điền từ `summary.md` do `compare_runs.py` sinh ra. Mục 9.6 có sẵn khung 4 câu kết luận.

## 4. Thay đổi trong repo

### 4.1. Code

| File | Thay đổi |
|---|---|
| [src/medseg/training/losses.py](../src/medseg/training/losses.py) | Thêm `dice_bce_loss`, `focal_loss`, `tversky_loss`, `build_loss(cfg)` (đọc `cfg["loss"]["type"]`), `LOSS_TYPES`. `segformer_ce_loss` giữ nguyên hành vi |
| [src/medseg/training/evaluate.py](../src/medseg/training/evaluate.py) | `summarize` có thêm `fg_Precision`, `fg_Recall`. Thêm `hd95`, `per_image_metrics` (Dice, IoU, P, R, HD95, tp/fp/fn, gt_frac), `summarize_per_image`, `evaluate_full`. `evaluate` dùng trong lúc train không đổi |
| [src/medseg/training/trainer.py](../src/medseg/training/trainer.py) | Gọi loss qua `build_loss(cfg)` thay vì gán cứng CE; in loss đang dùng ra log |
| [scripts/train_segformer.py](../scripts/train_segformer.py) | Thêm `--loss {ce,dice_bce,focal,tversky}` và `--eval-interval`. Đánh giá cuối dùng `evaluate_full`: `results.json` có thêm metric theo ảnh, HD95 và loss đã dùng; ghi `per_image.csv` |
| [configs/config.json](../configs/config.json) | Thêm `segformer_b2.loss_presets` (4 preset). Mục `loss` mặc định vẫn là CE gốc |
| [scripts/compare_runs.py](../scripts/compare_runs.py) (**mới**, 552 dòng) | So sánh 1..n lần chạy: bảng CI 95% (block bootstrap cho CVC), so sánh cặp với lần chạy mốc (hiệu theo ảnh + CI + Wilcoxon), bảng theo diện tích và kiểu lỗi; 8 biểu đồ; `summary.md` để dán vào báo cáo |

Tương thích ngược: chạy `train_segformer.py` không có `--loss` thì ra đúng như trước (CE, 160k iter, eval mỗi 16k). Checkpoint cũ nạp được bình thường. `results.json` chỉ được **thêm** khóa, không đổi tên khóa cũ.

### 4.2. Notebook Kaggle — `Kaggle/train_segformer_kaggle.ipynb`

> **Lưu ý:** thư mục `Kaggle/` nằm trong `.gitignore`, nên notebook và gói `medseg-code.zip` **không lên Git**. Cần gửi trực tiếp hai file này cho người chạy Kaggle. Bản notebook trước khi sửa được giữ trong thư mục tạm của phiên làm việc, không nằm trong repo.

| Ô | Thay đổi |
|---|---|
| 0 (hướng dẫn) | Thêm hướng dẫn chạy 4 version cho thí nghiệm loss |
| 1 (tham số) | Thêm `LOSS = "dice_bce"`, `EVAL_INTERVAL = 2000`; đổi `MAX_ITERS = 16000` (trước đó là 200, dùng để chạy thử) |
| 7 (train) | Tên lần chạy `RUN = <DATASET>[_<PREPROCESS>]_<LOSS>_<iter>k` (vd. `kvasir_seg_tversky_16k`), nên các loss không ghi đè lên nhau; truyền `--loss`, `--eval-interval`. `RESUME="auto"` chỉ tìm checkpoint của đúng `RUN` đó |
| 9 (kết quả) | Ước tính thời gian cho cả 16k và 160k iter |
| **5. So sánh loss** (mới) | Tìm `per_image.csv` của 4 loss trong input và working, gọi `compare_runs.py --ref CE`, hiển thị bảng và hình, dọn symlink tạm |
| 6 (dọn output) | Chỉ đổi số mục (từ 5 thành 6) |

`LOSS = None` giữ hành vi cũ (CE, thư mục `kvasir_seg`).

### 4.3. Gói Kaggle

Đã build lại bằng `python scripts/build_kaggle.py --kaggle-user daisy2812 --slug segformer-data` thành `Kaggle/medseg-code.zip` (87 MB). Slug giữ như `dataset-metadata.json` cũ, nên upload thành **phiên bản mới** của dataset `segformer-data` chứ không tạo dataset mới.

### 4.4. Báo cáo và tài liệu

- [report.md](report.md): đổi tiêu đề; thêm dòng 10, 11 vào bảng trạng thái; thêm **mục 8** (SegFormer, chuyển miền, bản chất lỗi; 13 hình) và **mục 9** (thiết kế thí nghiệm, cách chạy, bảng chờ điền, giả thuyết, khung kết luận); mục Hạn chế và Tái lập dời thành 10 và 11; thêm lệnh vào mục Tái lập.
- `report/figures/segformer/`: 16 file (8.4 MB). Gồm 8 biểu đồ do `compare_runs.py` sinh ra (`metrics_bar`, `precision_recall`, `hd95_box`, `dice_ecdf`, `by_size`, `error_types`, `domain_gap`, `train_curves`), 7 hình phân tích lỗi chép từ output Kaggle (`err_*.png`) và `summary.md`.
- `report/tables/`: `segformer_metrics.csv`, `segformer_by_size.csv`, `segformer_factors.csv`.
- [README.md](../README.md): mục Huấn luyện có thêm lệnh `--loss`, `compare_runs.py` và mô tả các khóa mới trong `results.json`.

## 5. Đã kiểm tra

| Kiểm tra | Kết quả |
|---|---|
| CE qua `build_loss` so với `segformer_ce_loss` gốc | trùng (`allclose`) |
| Focal với γ = 0 so với BCE | trùng |
| Tversky với α = β = 0.5 so với soft Dice | trùng |
| Logit "hoàn hảo" | cả 4 loss bằng 0 |
| Gradient | khác 0 ở cả 4 loss |
| HD95 với hình vuông dịch 5 px | 5.0; dự đoán rỗng → `nan` + cờ `empty_pred` |
| Chạy từ đầu tới cuối (CPU, 2 iter, batch 2, không pretrained) với `--loss tversky` và `--loss ce` | train → val → chọn best → đánh giá Kvasir test + CVC all → `results.json` có P/R/HD95, `per_image.csv` đủ 712 dòng. Thư mục thử đã xóa |
| `compare_runs.py` với 1 lần chạy (dữ liệu thật) | ra đủ bảng và 8 hình; đã xem từng hình, sửa chữ chồng nhau và chú thích che cột |
| `compare_runs.py` với 4 lần chạy (dữ liệu **giả** tạo từ dữ liệu thật, đã xóa) | ra đủ bảng so sánh cặp và hình nhiều loss; đã sửa vị trí chú thích |
| Cú pháp các ô code của notebook | parse được hết |
| Liên kết hình trong report.md | 0 liên kết hỏng |

**Chưa kiểm tra được:**
- Chưa chạy trên GPU hay trên Kaggle. Tốc độ 3.4 giờ/16k iter được suy ra từ 0.757 s/it của lần chạy trước.
- Ô "5. So sánh loss" chưa chạy trên Kaggle. Phần lõi (`compare_runs.py`) đã chạy được ở máy, nhưng phần tìm file trong `/kaggle/input` và tạo symlink thì chưa.
- Loss mới mới chỉ chạy 2 iter. Chưa biết Tversky hay Focal có hội tụ ổn với lr 6e-5 không; nếu loss phân kỳ sẽ thấy ngay trong `train_curves.png`.
- Repo không có thư mục `tests/`, nên chưa viết pytest cho loss mới. Các kiểm tra ở trên là script chạy tay.

## 6. Việc còn lại (tuần tới)

| Việc | Ai | Ước lượng | Ghi chú |
|---|---|---|---|
| Upload `medseg-code.zip` thành phiên bản mới của dataset code | người giữ tài khoản Kaggle | 10 phút | |
| Commit 4 version notebook: `LOSS` = `"ce"`, `"dice_bce"`, `"focal"`, `"tversky"` | như trên | khoảng 14 giờ GPU | Có thể bị giới hạn số phiên chạy đồng thời, khi đó chạy lần lượt. Kiểm tra quota GPU tuần trước khi bắt đầu |
| Add Input output 4 version, chạy ô 5, tải `outputs/compare_loss/` | | 30 phút | |
| Chép hình vào `report/figures/loss/`, bảng vào `report/tables/`, dán `summary.md` vào mục 9.4 | | 30 phút | |
| Viết mục 9.6 (kết luận), đối chiếu với giả thuyết 9.5 | | 2–3 giờ | Kết luận "tốt hơn" chỉ khi CI của hiệu cặp không chứa 0 |
| (Nếu còn thời gian) seed thứ 2 cho 2 loss đứng đầu | | khoảng 7 giờ GPU | Khi hai loss đứng đầu sát nhau |
| Commit thay đổi lên Git | | | Chưa commit gì |
| Nhóm U-Net: ghi mặt nạ vào `analysis/pred/`, chạy `analyze_errors.py` + `compare_runs.py` | nhóm U-Net | | Để so CNN với Transformer bằng cùng metric |

## 7. Rủi ro và lưu ý khi đọc kết quả

- **Khác biệt giữa các loss có thể rất nhỏ** (1–2 điểm Dice), vì mô hình pretrained đã đạt 0.91. Chỉ có 1 seed mỗi loss, nên hiệu nhỏ hơn dao động giữa các seed phải ghi là "không phân biệt được".
- **CVC không độc lập theo ảnh.** Phải dùng CI block bootstrap, không dùng CI theo ảnh. CI trong hình `err_error_factors.png` (sinh từ `analyze_errors.py`) vẫn là bootstrap theo ảnh, nên ở CVC hẹp hơn thực tế. Điều này đã được ghi trong report.
- **Ngưỡng 0.5 cố định cho mọi loss.** Focal và Tversky làm dịch phân bố xác suất, nên một phần khác biệt về P/R là do ngưỡng. Đây là lựa chọn có chủ đích (đo đúng thứ người dùng nhận được), nhưng cần nói rõ trong kết luận.
- **HD95 tính trên ảnh 256**, ảnh CVC bị méo từ tỷ lệ 4:3 sang 1:1 (report mục 7.4), nên không so trực tiếp được với HD95 ở độ phân giải gốc trong các paper.
- **CE 16k và CE 160k** chọn checkpoint ở các mốc val khác nhau (2000 so với 16000 iter). Khi so hai lần chạy này, cần ghi rõ cả hai yếu tố cùng thay đổi.

## 8. Lệnh nhanh

```bash
# tái tạo hình/bảng mục 8 từ output Kaggle đã tải về
python scripts/compare_runs.py --run "SegFormer-B2 (CE)=Kaggle/results/image_segmentation/outputs/segformer_b2/kvasir_seg" \
    --out report/figures/segformer --prefix segformer

# một lần chạy loss trên máy có GPU (trên Kaggle: dùng notebook)
python scripts/train_segformer.py --loss tversky --max-iters 16000 --eval-interval 2000 \
    --work-dir outputs/segformer_b2/kvasir_seg_tversky_16k

# so sánh 4 loss sau khi tải output về
python scripts/compare_runs.py --ref CE --prefix loss --out report/figures/loss \
    --run CE=<dir>/kvasir_seg_ce_16k --run Dice+BCE=<dir>/kvasir_seg_dice_bce_16k \
    --run Focal=<dir>/kvasir_seg_focal_16k --run Tversky=<dir>/kvasir_seg_tversky_16k

# đóng gói lại code cho Kaggle khi code thay đổi
python scripts/build_kaggle.py --kaggle-user daisy2812 --slug segformer-data
```
