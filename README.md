# DAP-SAM: Tái thiết biên polyp nội soi chuyển miền bằng gợi ý bất đồng giữa CNN và Transformer trên SAM đóng băng

Kho mã nguồn thực nghiệm cho Đề tài 2 môn Học sâu, nghiên cứu bài toán phân đoạn tổn thương polyp nội soi ở mức điểm ảnh và đánh giá khả năng tổng quát hóa chuyển miền từ bộ dữ liệu nguồn **Kvasir-SEG** sang toàn bộ **612 ảnh của CVC-ClinicDB**.

Nhóm thực hiện gồm ba thành viên: **Nguyễn Bá Nam**, **Nguyễn Thu Cúc** và **Lê Hoàng Quân**.

## Tổng quan kiến trúc DAP-SAM

![Tổng quan kiến trúc DAP-SAM](paper/figures/overview.png)

Nghiên cứu đối chứng có kiểm soát ba họ mô hình gồm mạng tích chập **U-Net** tự cài đặt và **ResUNet34** tiền huấn luyện, kiến trúc Transformer phân cấp **SegFormer-B2**, và mô hình nền **Segment Anything Model** ở chế độ zero-shot. Từ các chẩn đoán thực nghiệm về tính bổ trợ từng ca ảnh giữa CNN và Transformer, giới hạn của việc đổi hàm mất mát, nút thắt định vị của SAM và giới hạn kẹp của bỏ phiếu mặt nạ truyền thống, nhóm đề xuất **DAP-SAM**. Kiến trúc này giữ đóng băng toàn bộ trọng số của SAM, chỉ học một nhánh mã hóa gợi ý nhẹ gồm **21.168 tham số** từ xác suất cùng bản đồ bất đồng hai chuyên gia, và giới hạn việc tái thiết biên bên trong dải hình thái bán kính 4 pixel.

## Cấu hình thực nghiệm và phiên bản thư viện

Toàn bộ các mô hình được huấn luyện và đánh giá đồng nhất trên **1 GPU NVIDIA RTX 3090 24 GB VRAM**, độ phân giải ảnh **256×256**, bộ tối ưu **AdamW** và hàm mất mát chuẩn **BCE + soft Dice**. Riêng **DAP-SAM** chỉ huấn luyện nhánh gợi ý trên đặc trưng ảnh SAM ViT-B đã lưu đệm.

| Mô hình | Số tham số học | Tốc độ học | Batch size | Lịch huấn luyện | Thời gian |
|---|---:|---:|---:|---:|---:|
| U-Net | 31.0M | 1e-4 | 8 | 80 epoch | 17 phút |
| ResUNet34 | 24.3M | 2e-4 | 8 | 60 epoch | 4 phút |
| SegFormer-B2 | 27.5M | 6e-5 | 16 | 16.000 bước | 68 phút |
| **DAP-SAM** | **21.2k** | 1e-3 | 8 | 15 epoch | **7 phút** |

Phiên bản môi trường và các thư viện chính được khóa trong `requirements.txt` và `pyproject.toml`:

| Thành phần | Phiên bản | Vai trò chính |
|---|---|---|
| Python | >= 3.10 | Môi trường thực thi mã nguồn |
| torch / torchvision | >= 2.4 / >= 0.19 | Huấn luyện mô hình và trọng số tiền huấn luyện ResNet34 |
| segment-anything | 1.0 | Nạp kiến trúc và trọng số đóng băng SAM ViT-B và ViT-H |
| albumentations | 2.0.8 | Tăng cường dữ liệu hình học và màu sắc đồng bộ ảnh cùng mặt nạ |
| opencv-python-headless | 5.0.0.93 | Xử lý hình thái học, co giãn ảnh và khử phản xạ sáng |
| tifffile | 2026.10.15 | Giải mã chuẩn xác ảnh TIFF 3 kênh màu của CVC-ClinicDB |
| numpy / scipy / scikit-learn | 2.5.4 / 1.18.1 / 1.9.1 | Chia tập, tính khoảng cách HD95 và kiểm định Wilcoxon–Holm |
| pandas / matplotlib / pillow | 3.1.1 / 3.11.2 / 13.0.0 | Tổng hợp bảng số liệu và trực quan hóa biểu đồ |
| PyYAML / tqdm / pytest | 6.0.3 / 4.70.1 / 9.2.0 | Đọc tệp cấu hình, hiển thị tiến trình và kiểm thử tự động |

## Kết quả chính

Toàn bộ mô hình được đánh giá đồng nhất trên lưới ảnh 256×256 với mức phạt HD95 là 362 pixel cho các ca dự đoán rỗng. Kết quả **DAP-SAM** là trung bình qua 3 hạt giống 1, 2 và 42 với độ lệch chuẩn không quá 0.002.

| Phương pháp | Kvasir Dice | Kvasir IoU | Kvasir Prec. | Kvasir Rec. | Kvasir HD95 | CVC Dice | CVC IoU | CVC Prec. | CVC Rec. | CVC HD95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM 1 điểm từ nhãn | 0.530 | 0.447 | 0.650 | 0.792 | 69.0 | 0.441 | 0.366 | 0.484 | 0.879 | 86.0 |
| SAM hộp chuẩn từ nhãn | 0.906 | 0.848 | 0.957 | 0.866 | 15.0 | 0.892 | 0.830 | 0.947 | 0.860 | 11.7 |
| U-Net tự cài từ đầu | 0.708 | 0.587 | 0.723 | 0.805 | 61.7 | 0.606 | 0.485 | 0.659 | 0.711 | 61.4 |
| ResUNet34 | 0.898 | 0.833 | 0.905 | 0.915 | 23.7 | 0.868 | 0.794 | 0.903 | 0.872 | 23.7 |
| SegFormer-B2 | 0.922 | 0.871 | 0.925 | **0.941** | 19.1 | 0.878 | 0.807 | 0.905 | 0.890 | 21.7 |
| Bỏ phiếu đa số MV | 0.925 | 0.874 | **0.942** | 0.927 | 16.9 | 0.881 | 0.813 | **0.929** | 0.873 | 21.1 |
| **DAP-SAM đề xuất** | **0.928** | **0.879** | 0.935 | 0.940 | **16.7** | **0.883** | **0.814** | 0.910 | **0.892** | **20.5** |

## Cấu trúc thư mục

```text
image_segmentation/
├── configs/
│   ├── config.json                 # cấu hình dùng chung và siêu tham số các mô hình
│   ├── data.yaml                   # thiết lập pipeline dữ liệu và tiền xử lý
│   ├── datasets.yaml               # đường dẫn tải và mã băm SHA-256 của bộ dữ liệu
│   └── sam.yaml                    # cấu hình các mức gợi ý zero-shot cho SAM
├── data/
│   ├── metadata/                   # bảng manifest truy vết từng mẫu dữ liệu
│   ├── splits/                     # danh sách chia tập cố định cho Kvasir-SEG và CVC-ClinicDB
│   ├── raw/                        # dữ liệu gốc sau khi tải, không đưa lên Git
│   └── processed/                  # ảnh và mặt nạ đã chuẩn hóa 256x256, không đưa lên Git
├── src/medseg/
│   ├── config.py                   # nạp và gộp cấu hình thực nghiệm
│   ├── paths.py                    # quản lý đường dẫn tương đối từ gốc kho mã nguồn
│   ├── data/
│   │   ├── io.py                   # đọc JPG/PNG và giải mã TIFF 3 kênh RGB bằng tifffile
│   │   ├── preprocess.py           # phát hiện FOV, ô ScopeGuide, phản xạ sáng và chuẩn hóa màu LAB
│   │   ├── splits.py               # chia tập 80/10/10 theo giao thức FCBFormer
│   │   ├── transforms.py           # tăng cường dữ liệu Albumentations và chuẩn hóa ImageNet
│   │   └── dataset.py              # lớp Dataset và hàm dựng DataLoader dùng chung
│   ├── models/
│   │   ├── unet.py                 # kiến trúc U-Net tự cài đặt hoàn toàn bằng PyTorch
│   │   ├── unet_resnet34.py        # ResUNet34 với bộ mã hóa ResNet34 và giải mã tự cài
│   │   ├── segformer.py            # bản cài đặt PyTorch thuần cho SegFormer-B2
│   │   └── dap_sam.py              # kiến trúc đề xuất DAP-SAM, nhánh gợi ý Phi và dải biên W4
│   ├── sam/
│   │   ├── loader.py               # nạp trọng số đóng băng SAM ViT-B và ViT-H
│   │   ├── prompts.py              # sinh 6 mức gợi ý điểm, hộp lệch và hộp chuẩn
│   │   └── runner.py               # chạy đánh giá zero-shot cho SAM
│   ├── training/
│   │   ├── losses.py               # cài đặt bốn hàm mất mát CE, Dice+BCE, Focal và Tversky
│   │   ├── optim.py                # nhóm tham số AdamW và lịch tốc độ học đa thức
│   │   ├── evaluate.py             # tính Dice, IoU, Precision, Recall và HD95
│   │   └── trainer.py              # vòng huấn luyện, lưu checkpoint và ghi nhật ký
│   ├── evaluation/                 # thước đo đánh giá thống nhất theo từng ảnh
│   └── utils/                      # nhật ký chạy và tiện ích hệ thống
├── scripts/
│   ├── download_data.py            # tải Kvasir-SEG và CVC-ClinicDB kèm kiểm tra SHA-256
│   ├── prepare_data.py             # nhị phân hóa mặt nạ ngưỡng 127 và chuẩn hóa 256x256
│   ├── make_splits.py              # tạo tệp chia tập tái lập với hạt giống 42
│   ├── check_data.py               # thống kê kích thước tổn thương và kiểm tra rò rỉ khung video
│   ├── analyze_artifacts.py        # phân tích khung ảnh, ô ScopeGuide, phản xạ và màu LAB
│   ├── convert_hf_mit.py           # chuyển trọng số MiT-B2 từ Hugging Face sang định dạng cục bộ
│   ├── download_sam_weights.py     # tải trọng số gốc SAM ViT-B và ViT-H
│   ├── train_segformer.py          # huấn luyện và đối chứng 4 hàm mất mát trên SegFormer-B2
│   ├── run_sam_zeroshot.py         # chạy thực nghiệm bậc thang gợi ý SAM zero-shot
│   ├── summarize_sam.py            # tổng hợp bảng và biểu đồ kết quả SAM
│   ├── cache_sam_embeddings.py     # lưu đệm đặc trưng ảnh E của SAM Image Encoder
│   ├── train_dap_sam.py            # huấn luyện nhánh Phi của DAP-SAM và đánh giá hai miền
│   ├── loss_study.py               # tổng hợp kết quả đối chứng 4 hàm mất mát
│   ├── compare_runs.py             # so sánh cặp giữa các lần chạy và vẽ biểu đồ phân tích
│   ├── analyze_errors.py           # phân tích lỗi theo nhóm kích thước tổn thương
│   └── build_kaggle.py             # đóng gói mã nguồn cho môi trường Kaggle GPU
├── tests/                          # kiểm thử tự động cho dữ liệu, thước đo và toàn bộ mô hình
├── docs/                           # tài liệu thiết kế dữ liệu, U-Net, SegFormer và SAM
├── notebooks/                      # sổ tay chạy thực nghiệm trên Kaggle và Google Colab
├── paper/                          # mã nguồn bài báo định dạng ACL và hình vẽ báo cáo
├── slides/                         # mã nguồn Beamer và bài thuyết trình 21 trang
├── report/                         # báo cáo phân tích kỹ thuật, bảng CSV và hình trực quan
├── checkpoints/                    # nơi lưu trọng số mô hình, không đưa lên Git
├── logs/                           # nhật ký huấn luyện, không đưa lên Git
├── outputs/                        # kết quả đầu ra và bản đồ dự đoán, không đưa lên Git
├── pyproject.toml                  # cấu hình đóng gói thư viện medseg
└── requirements.txt                # danh sách thư viện Python cần thiết
```

## Hướng dẫn cài đặt và tái lập kết quả

Mọi câu lệnh dưới đây chạy từ thư mục gốc của kho mã nguồn. Mọi đường dẫn trong mã đều được tính tương đối theo gốc dự án nên không phụ thuộc máy cá nhân.

### Bước 1: Cài đặt môi trường

Yêu cầu Python 3.10 trở lên. Giải nén bộ dữ liệu CVC-ClinicDB cần công cụ `bsdtar` có sẵn trên macOS hoặc cài `unrar` trên Linux và Colab.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Bước 2: Tải và chuẩn hóa dữ liệu

Quy trình tải dữ liệu tự động kiểm tra mã băm SHA-256, giải mã chính xác định dạng TIFF 3 kênh màu của CVC-ClinicDB bằng `tifffile`, nhị phân hóa mặt nạ tại ngưỡng lớn hơn 127 và chuẩn hóa ảnh về kích thước 256×256.

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/make_splits.py
python scripts/check_data.py
python scripts/analyze_artifacts.py
```

Nếu muốn chạy kiểm thử toàn bộ đường ống dữ liệu, thước đo và kiến trúc mô hình trước khi huấn luyện:

```bash
pytest -q
```

### Bước 3: Tải trọng số tiền huấn luyện

Chuyển đổi trọng số `nvidia/mit-b2` cho SegFormer-B2 và tải trọng số gốc của SAM ViT-B:

```bash
python scripts/convert_hf_mit.py
python scripts/download_sam_weights.py --models vit_b
```

### Bước 4: Huấn luyện và đánh giá các mô hình đối chứng

Huấn luyện SegFormer-B2 theo từng hàm mất mát gồm `ce`, `dice_bce`, `focal` và `tversky` trên cùng lịch 16.000 bước:

```bash
python scripts/train_segformer.py --loss dice_bce --max-iters 16000 --eval-interval 2000 \
    --work-dir outputs/segformer_b2/kvasir_seg_dice_bce_16k

python scripts/train_segformer.py --loss tversky --max-iters 16000 --eval-interval 2000 \
    --work-dir outputs/segformer_b2/kvasir_seg_tversky_16k
```

Tổng hợp đối chứng hàm mất mát và phân tích lỗi theo nhóm kích thước polyp:

```bash
python scripts/loss_study.py
python scripts/analyze_errors.py --ckpt outputs/segformer_b2/kvasir_seg_dice_bce_16k/best.pth
```

Với hai mô hình họ CNN là **U-Net** tại `src/medseg/models/unet.py` và **ResUNet34** tại `src/medseg/models/unet_resnet34.py`, xem hướng dẫn khởi tạo và kiểm thử tại `docs/unet.md` và `tests/test_unet_resnet34.py`.

### Bước 5: Đánh giá SAM zero-shot

Chạy đầy đủ bậc thang gợi ý trên tập kiểm thử và tổng hợp số liệu:

```bash
python scripts/run_sam_zeroshot.py --model vit_b --split test --save-masks
python scripts/summarize_sam.py
```

### Bước 6: Lưu đệm đặc trưng ảnh SAM và huấn luyện DAP-SAM

Lưu đệm bản đồ đặc trưng ảnh một lần cho toàn bộ các tập dữ liệu để tăng tốc huấn luyện nhánh gợi ý nhẹ:

```bash
python scripts/cache_sam_embeddings.py \
    --targets kvasir_seg:train kvasir_seg:val kvasir_seg:test cvc_clinicdb:all
```

Huấn luyện và đánh giá **DAP-SAM** trên các hạt giống 1, 2 và 42 sau khi đã có xác suất 5-fold out-of-fold của ResUNet34 và SegFormer-B2:

```bash
python scripts/train_dap_sam.py --name dap_s1 --r 4 --freeze-decoder --no-tversky --seed 1
python scripts/train_dap_sam.py --name dap_s2 --r 4 --freeze-decoder --no-tversky --seed 2
python scripts/train_dap_sam.py --name dap_s42 --r 4 --freeze-decoder --no-tversky --seed 42
```

## Tài liệu kèm theo trong kho

- **Báo cáo khoa học định dạng ACL**: thư mục `paper/`
- **Bài thuyết trình 21 trang Beamer**: thư mục `slides/`
- **Tài liệu kỹ thuật chi tiết**: thư mục `docs/` và `report/report.md`

## Lời cảm ơn

Nhóm xin gửi lời cảm ơn chân thành đến các tác giả, phòng nghiên cứu và cộng đồng mã nguồn mở đã công bố các bộ dữ liệu, mã nguồn baseline, trọng số tiền huấn luyện và thư viện mà dự án này xây dựng và đối chứng dựa trên:

- **FCBFormer** của Edward Sanderson và Bogdan J. Matuszewski cho giao thức chia tập, tăng cường dữ liệu và khung so sánh chuẩn trên phân đoạn polyp: https://github.com/ESandML/FCBFormer
- **Segment Anything Model** của Meta AI Research cho kiến trúc và trọng số đóng băng SAM ViT-B và ViT-H: https://github.com/facebookresearch/segment-anything
- **SegFormer** của NVlabs và bản phân phối trọng số MiT-B2 trên Hugging Face Transformers làm cơ sở đối chứng họ Transformer phân cấp: https://github.com/NVlabs/SegFormer và https://huggingface.co/nvidia/mit-b2
- **PyTorch và torchvision** cho khung học sâu và trọng số tiền huấn luyện ResNet34 trên ImageNet: https://github.com/pytorch/pytorch và https://github.com/pytorch/vision
- **Albumentations** cho bộ công cụ tăng cường dữ liệu ảnh và mặt nạ đồng bộ: https://github.com/albumentations-team/albumentations
- **Bộ dữ liệu Kvasir-SEG** của Simula Research Laboratory: https://datasets.simula.no/kvasir-seg/
- **Bộ dữ liệu CVC-ClinicDB** của nhóm nghiên cứu Bệnh viện Clínic và Trung tâm Thị giác Máy tính Barcelona: https://polyp.grand-challenge.org/CVCClinicDB/
