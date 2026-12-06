# Phân tích U-Net và ResUNet34: phân đoạn Kvasir-SEG và chuyển miền sang CVC

## 1. Thiết lập phân tích và dữ liệu

Phân tích sử dụng **hai lần chạy Dice+BCE mới đã hoàn tất**: U-Net tự cài
từ đầu và U-Net encoder ResNet34 ImageNet pretrained, gọi tắt là ResUNet34.
Nội dung gồm ba hướng: so sánh phân đoạn/chuyển miền bằng Dice–IoU–HD95;
giải thích các dạng lỗi; đối chiếu Precision/Recall/HD95 dưới các điều kiện
huấn luyện chung. Phần thực nghiệm giữ **một loss Dice+BCE**, không phải
ablation nhiều loss.

| Thành phần | Thiết lập |
|---|---|
| Kvasir train / validation / test | Cùng ID của nhóm, 800 / 100 / 100 ảnh |
| CVC-ClinicDB | Toàn bộ 612 ảnh làm external test; không train hoặc chọn checkpoint |
| Ảnh / mask | 256×256; ảnh bilinear, mask nearest rồi nhị phân hóa |
| Chuẩn hóa | ImageNet cho cả hai mô hình |
| Seed / batch / workers | 42 / 2 / 2; không augmentation |
| Loss | 0,5 BCEWithLogits + 0,5 soft Dice |
| Tối ưu | Adam, lr đầu 1e-4; scheduler theo validation Dice |
| Budget | Tối đa 50 epoch; early stopping patience=10 |
| Chọn checkpoint | Mean per-image validation Dice Kvasir cao nhất |
| Checkpoint / số epoch đã chạy | U-Net: 45 / 50; ResUNet34: 16 / 26 |
| Threshold | Sigmoid ≥0,5 cho cả hai domain |

Trong mỗi run, Kvasir test và CVC được đánh giá bằng cùng checkpoint.
Đã đối chiếu split, ID/mask, manifest và tính lại Dice/IoU từ đếm pixel
trong CSV. Hash checkpoint trong hai domain khớp; chưa nạp lại `best.pt`
để độc lập tái tạo dự đoán vì hai gói kết quả không chứa weights.

### 1.1. Khảo sát dữ liệu trước train

| Tập | N | Diện tích GT trung bình | GT dưới 5% ảnh |
|---|---:|---:|---:|
| Kvasir train | 800 | 15,15% | 159 (19,88%) |
| Kvasir validation | 100 | 16,45% | 17 (17,00%) |
| Kvasir test | 100 | 16,33% | 24 (24,00%) |
| CVC external | 612 | 9,17% | 228 (37,25%) |

CVC có GT nhỏ hơn tương đối: trung vị 6,83% diện tích ảnh, so với 11,73%
ở Kvasir test. CVC gốc là 384×288; Kvasir test có kích thước thay đổi.
Đây là các khác biệt phân bố đã đo được, chưa chứng minh riêng kích thước
GT gây ra toàn bộ thay đổi điểm. Diện tích này là tỷ lệ pixel, không phải mm.

### 1.2. Cách tính và đọc các chỉ số

Dice/IoU ở đây là **metric sau threshold**, còn soft Dice trong loss dùng
xác suất trước threshold. TP là pixel polyp dự đoán đúng, FP là nền bị
nhận thành polyp, FN là polyp bị bỏ sót:

```text
Dice      = 2TP / (2TP + FP + FN)
IoU       =  TP / ( TP + FP + FN)
Precision =  TP / ( TP + FP)
Recall    =  TP / ( TP + FN)
```

Các chỉ số được tính từng ảnh rồi lấy mean. Precision không xác định nếu
pred rỗng: mean chỉ dùng ảnh có pred và luôn cần đọc kèm số ca pred rỗng.
Recall dùng đủ ảnh vì tất cả GT trong test đều không rỗng.

HD95 dùng khoảng cách Euclidean trên biên 4-connected: tính phân vị 95
cho mỗi hướng GT→pred và pred→GT rồi lấy giá trị lớn hơn. Đơn vị **pixel
ở ảnh 256×256**, càng thấp càng tốt. Một mask rỗng → HD95=∞; cả hai rỗng
→0 theo quy ước. Mean toàn tập là ∞ nếu có ca vô hạn; JSON ghi `null`
kèm số thất bại. Không thay ca ∞ bằng 0 hoặc lặng lẽ xóa khỏi báo cáo.

## 2. So sánh hai mô hình và chuyển miền Kvasir → CVC

### 2.1. Dice và IoU

| Domain | N | Dice U-Net | Dice ResUNet34 | IoU U-Net | IoU ResUNet34 |
|---|---:|---:|---:|---:|---:|
| Kvasir test | 100 | 0,7573 | **0,8833** | 0,6514 | **0,8154** |
| CVC external | 612 | 0,5757 | **0,7913** | 0,4766 | **0,7073** |

![So sánh Dice và IoU từ hai lần chạy mới](../report/results/analysis_new/comparison.png)

ResUNet34 cao hơn U-Net trên cả hai domain: Dice tăng **12,60 điểm phần
trăm** ở Kvasir và **21,56 điểm** ở CVC; IoU tăng tương ứng **16,39** và
**23,07 điểm**. Điểm phần trăm được tính bằng 100 lần chênh lệch điểm 0–1.

| Mô hình | Dice Kvasir − CVC | IoU Kvasir − CVC |
|---|---:|---:|
| U-Net | 18,16 điểm phần trăm | 17,49 điểm phần trăm |
| ResUNet34 | **9,20 điểm phần trăm** | **10,81 điểm phần trăm** |

Cả hai đều giảm khi chuyển sang CVC, nhưng ResUNet34 có điểm cao hơn và
mức giảm nhỏ hơn. Kết quả hỗ trợ khả năng tổng quát hóa tốt hơn của
**cấu hình ResUNet34 trong hai run này**. Dataset khác cả phân bố và độ
khó; gap không xác định riêng tác động miền hay nguyên nhân gây suy giảm.

### 2.2. Vai trò của kiến trúc và pretraining

U-Net từ đầu học encoder và decoder từ ngẫu nhiên. ResUNet34 bắt đầu với
encoder ImageNet, decoder ngẫu nhiên, sau đó fine-tune toàn bộ. Một giả
thuyết là điểm khởi đầu pretrained giúp học đặc trưng hữu ích với dữ
liệu Kvasir hạn chế và giữ được chúng tốt hơn khi sang CVC.

Tuy nhiên, hai cấu hình khác cả encoder/decoder và khởi tạo. Cùng chuẩn
hóa và loss giúp giảm một số yếu tố nhiễu, nhưng **chưa cô lập riêng
pretraining**. Muốn đo riêng tác động đó cần cùng kiến trúc ResNet34,
cùng decoder và preprocessing, chỉ đổi weights random/ImageNet.

### 2.3. HD95 và giới hạn của điểm trung bình

| Domain / mô hình | Mean HD95 toàn tập | Mean HD95 hữu hạn | Số ca ∞ |
|---|---:|---:|---:|
| Kvasir / U-Net | 53,62 px | 53,62 px — 100 ảnh | 0 |
| Kvasir / ResUNet34 | **24,70 px** | 24,70 px — 100 ảnh | 0 |
| CVC / U-Net | ∞ | 60,45 px — 587 ảnh | 25 |
| CVC / ResUNet34 | ∞ | 29,91 px — 587 ảnh | 25 |

Trên Kvasir, ResUNet34 có HD95 thấp hơn, cho thấy biên gần GT hơn theo
định nghĩa đã chọn. Trên CVC, **không được kết luận mean HD95 toàn tập
giảm từ 60,45 xuống 29,91**: đó chỉ là mean trên các ca hữu hạn.

Hai tập 587 ảnh còn khác ID. Khi chỉ so **565 ảnh cả hai cùng hữu hạn**,
mean HD95 là 59,63/29,56 px (U-Net/ResUNet34). Đây vẫn là thống kê có điều
kiện, cần báo cùng ca thất bại, không thay cho kết quả toàn CVC.

## 3. Bản chất lỗi theo diện tích và đặc điểm ảnh

### 3.1. Cách đọc hai biểu đồ sáu ô

Tham khảo cách trình bày hình mẫu, chia GT trên ảnh 256×256 thành **nhỏ
<5%**, **vừa 5–<15%**, **lớn ≥15%**. Số ảnh Kvasir/CVC lần lượt là
**24/228, 37/264, 39/120**. Các ngưỡng này dùng riêng cho phân tích hiện
tại; không trộn với bảng nhóm 1–5–20% của các báo cáo trước.
Màu xanh dương là Kvasir test, màu cam là CVC external; `n` dưới mỗi
nhóm ghi số ảnh Kvasir/CVC.

Các ô từ trái sang phải, trên xuống dưới:

1. **Dice từng ảnh:** hộp là Q1–Q3, đường giữa là median; râu theo quy
   tắc 1,5 IQR, chấm là từng ảnh. Hình thoi đen là mean ± CI 95%.
2. **Recall mean:** phản ánh độ bao phủ GT, tính cả ca dự đoán rỗng.
3. **Precision mean:** độ chính xác của vùng dự đoán, chỉ tính ảnh có pred.
4. **Tỷ lệ diện tích pred/GT:** >1 là thừa diện tích, <1 là thiếu. Trục
   symlog giữ cả giá trị 0; đường đứt ở 1. Tỷ lệ bằng 1 chưa bảo đảm đúng vị trí.
5. **HD95:** chỉ vẽ các giá trị hữu hạn; số ∞ được ghi phía trên mỗi nhóm.
6. **Tỷ lệ ảnh Dice <0,5:** phần gạch chéo là các ảnh TP=0, gồm pred rỗng
   lẫn pred ở sai vị trí. Ngưỡng 0,5 dùng mô tả lỗi, không phải tiêu chuẩn lâm sàng.

CI dùng percentile bootstrap **10.000 lần**, seed 42, resample theo ảnh.
CI mô tả bất định của mean trên mẫu ảnh, **không phải** độ ổn định giữa
nhiều lần train. Chưa có ID video/bệnh nhân; ảnh tương quan có thể làm CI
theo ảnh quá hẹp. Không suy ý nghĩa thống kê chỉ từ việc hai CI có giao nhau hay không.

### 3.2. U-Net từ đầu: thừa vùng nhỏ, thiếu vùng lớn

![Phân bố Dice, Recall, Precision, diện tích, HD95 và lỗi của U-Net](../report/results/analysis_new/unet_by_size.png)

Ở nhóm nhỏ, mean Dice Kvasir/CVC chỉ **0,6103/0,5092**. Precision
**0,5713/0,5009** thấp hơn Recall **0,8086/0,6834**. Median pred/GT là
**1,568/1,358**, phù hợp với dự đoán thừa quanh nhiều vùng GT nhỏ. Cần
nhớ median diện tích mô tả một xu hướng, không phải mọi ảnh đều thừa.

Ở nhóm lớn, Precision vẫn cao (**0,9155/0,8790**) nhưng Recall giảm còn
**0,7116/0,4777**. Median pred/GT giảm còn **0,848/0,547**. Đặc biệt trên
CVC, mô hình thường chỉ giữ một phần vùng thật; mask nhìn gọn có thể
chủ yếu do bỏ sót, không phải phân đoạn tốt.

Nhóm vừa có mean Dice cao nhất ở cả Kvasir/CVC (**0,8356/0,6402**),
nhưng khi chuyển miền vẫn có 70/264 ảnh Dice <0,5. Nhóm nhỏ CVC có
97/228 ảnh Dice <0,5 (42,5%), nhóm lớn 46/120 (38,3%). CVC còn có các
ca HD95=∞ ở cả ba nhóm: **16/7/2**.

### 3.3. ResUNet34: cải thiện phần lớn ảnh, vẫn có bỏ sót hoàn toàn

![Phân bố Dice, Recall, Precision, diện tích, HD95 và lỗi của ResUNet34](../report/results/analysis_new/unet_resnet34_by_size.png)

Mean Dice Kvasir của nhóm nhỏ/vừa/lớn là **0,8281/0,9227/0,8798**;
trên CVC là **0,7627/0,8136/0,7967**. Đám điểm nhìn chung tập trung cao
hơn U-Net, song vẫn có đuôi điểm thấp và điểm 0.

Median pred/GT của ba nhóm trên Kvasir gần 1 (**1,012/1,024/0,988**),
phù hợp với độ bao phủ tốt hơn. Trên CVC nhóm lớn, median còn **0,882**,
Recall **0,7459** thấp hơn Precision **0,9431**: lỗi thiếu vùng vẫn tồn tại.

Tỷ lệ Dice <0,5 trên CVC giảm còn **14,5%/9,5%/10,8%** theo nhóm. Tuy
nhiên, số HD95=∞ là **17/8/0**, tổng vẫn **25 ảnh**, bằng U-Net. Ở nhóm
nhỏ CVC, pred rỗng thậm chí tăng 16→17 ảnh, dù mean Dice cao hơn nhiều.
Không thể chỉ nhìn mean để kết luận đã giảm mọi loại thất bại.

### 3.4. Đối chiếu trực tiếp theo nhóm

| Domain / nhóm | N | Dice U-Net | Dice ResUNet34 | IoU U-Net | IoU ResUNet34 |
|---|---:|---:|---:|---:|---:|
| Kvasir nhỏ | 24 | 0,6103 | 0,8281 | 0,5013 | 0,7490 |
| Kvasir vừa | 37 | **0,8356** | **0,9227** | **0,7387** | **0,8685** |
| Kvasir lớn | 39 | 0,7735 | 0,8798 | 0,6610 | 0,8058 |
| CVC nhỏ | 228 | 0,5092 | 0,7627 | 0,4091 | 0,6778 |
| CVC vừa | 264 | **0,6402** | **0,8136** | **0,5435** | **0,7344** |
| CVC lớn | 120 | 0,5604 | 0,7967 | 0,4575 | 0,7036 |

Cả hai đạt mean Dice/IoU cao nhất ở nhóm vừa; ResUNet34 cao hơn ở mỗi
nhóm diện tích trong bảng. Nhưng “nhóm tốt hơn” không đồng nghĩa từng
ảnh đều tốt hơn. Với Kvasir chạm mép (17 ảnh), Dice U-Net/ResUNet34 là
0,6621/0,8480, thấp hơn 0,7768/0,8905 của 83 ảnh không chạm mép. CVC
không có GT chạm pixel ngoài cùng theo định nghĩa này, nên không suy ra
hiệu ứng chạm mép trên CVC; vùng gần mép vẫn có thể khó.

### 3.5. Nhận nhầm nền sáng

| Domain | FPR nền sáng U-Net | FPR nền còn lại U-Net | FPR nền sáng ResUNet34 | FPR nền còn lại ResUNet34 |
|---|---:|---:|---:|---:|
| Kvasir | 6,97% | 2,78% | 2,83% | 1,79% |
| CVC | 8,81% | 2,11% | 4,66% | 1,15% |

FPR được tính bằng số FP trong loại nền chia số pixel nền loại đó. Nền
sáng được định nghĩa cố định bằng RGB Rec709 ≥0,75 trên ảnh [0,1].
Cả hai có FPR nền sáng cao hơn phần nền còn lại; ResUNet34 giảm cả hai
tỷ lệ. Điều này hỗ trợ nhận xét **có liên hệ giữa nền sáng và lỗi FP**.
Chưa có nhãn mô học cho từng pixel, nên không đồng nhất mọi nền sáng
với niêm mạc/phản sáng và chưa chứng minh độ sáng là nguyên nhân gây lỗi.

### 3.6. Ví dụ ảnh và dạng sai cụ thể

Các ảnh dưới lấy từ đúng hai lần chạy mới. Cột lần lượt là ảnh gốc, GT,
pred và overlay: TP xanh lá, FP đỏ, FN xanh dương. Top-5 được chọn theo
điểm; không đại diện ngẫu nhiên cho toàn bộ test.

![Các lỗi U-Net trên Kvasir của lần chạy mới](../report/results/analysis_new/unet_kvasir_seg_worst.png)

**GT nhỏ nhưng pred quá rộng:** `cju0tl3uz8blh0993wxvn7ly3`, hàng 4 hình
U-Net, có GT 348 pixel. U-Net tạo 8.118 FP và chỉ 2 FN, Dice=0,0785.
ResUNet34 giảm FP còn 3.050 nhưng vẫn nhiều hơn GT, Dice mới đạt 0,1795.
Điểm thấp chủ yếu phù hợp với dự đoán thừa, không phải không tìm thấy GT.

**Chọn nhầm cấu trúc nền:** `cju3ykamdj9u208503pygyuc8`, hàng 1 hình
U-Net, có TP=0, FP=9.385, FN=1.090. ResUNet34 tìm được TP=919 nhưng
còn FP=2.695, Dice=0,3907. Vùng mô có màu/hình khối gần giống mục tiêu
là một giả thuyết giải thích, chưa được cô lập bằng thí nghiệm riêng.

![Các lỗi ResUNet34 trên Kvasir của lần chạy mới](../report/results/analysis_new/unet_resnet34_kvasir_seg_worst.png)

**Dự đoán quá hẹp:** `ck2bxw18mmz1k0725litqq2mc`, hàng 2 hình ResUNet34,
có Dice giảm **0,7513→0,2395** so với U-Net. FP giảm 1.080→64 nhưng FN
tăng 7.330→17.297. Ít FP không đủ tốt nếu mô hình bỏ phần lớn GT.

![Các lỗi ResUNet34 trên CVC của lần chạy mới](../report/results/analysis_new/unet_resnet34_cvc_clinicdb_worst.png)

**Bỏ sót hoàn toàn:** CVC 118, hàng 1, có GT 9.182 pixel nhưng ResUNet34
pred rỗng, Dice/IoU=0, HD95=∞. U-Net cũng kém trên ảnh đó nhưng vẫn có
TP=1.694, Dice=0,3094. Bỏ sót hoàn toàn không chỉ xảy ra với GT rất nhỏ.

Trong [hình lỗi U-Net trên CVC](../report/results/analysis_new/unet_cvc_clinicdb_worst.png),
các ảnh 115/119/121/122/124 có GT kéo dài gần phía phải nhưng pred nằm
ở vùng khác, TP=0. Đây là không giao GT dù có tạo pred, khác với pred
rỗng ở ví dụ ResUNet34 118.

Những ảnh Dice cao của [U-Net](../report/results/analysis_new/unet_kvasir_seg_best.png)
và [ResUNet34](../report/results/analysis_new/unet_resnet34_kvasir_seg_best.png)
cho thấy vùng GT tương đối tập trung và TP phủ gần hết vùng thật. Cùng
ID `cju76erapykj30871x5eaxh4q` đạt Dice **0,9739/0,9832** ở hai mô hình.
Các mô tả “biên rõ”, “vùng mảnh” hay “nền giống polyp” là quan sát ví dụ;
chưa có nhãn đầy đủ để thống kê tần suất theo mọi đặc điểm đó.

## 4. Đối chiếu Precision/Recall/HD95 dưới thiết lập có kiểm soát

| Domain / mô hình | Mean Precision | Số ảnh P xác định | Mean Recall | Số ảnh Recall |
|---|---:|---:|---:|---:|
| Kvasir / U-Net | 0,8025 | 100 | 0,7978 | 100 |
| Kvasir / ResUNet34 | 0,8906 | 100 | 0,9137 | 100 |
| CVC / U-Net | 0,6857 | 587 | 0,6351 | 612 |
| CVC / ResUNet34 | 0,8694 | 587 | 0,8112 | 612 |

ResUNet34 tăng cả Precision và Recall trung bình ở hai domain, phù hợp
với cải thiện Dice/IoU. Nhưng Precision CVC bỏ 25 pred rỗng ở mỗi mô
hình; Recall vẫn tính các ca đó bằng 0. Vì vậy, không đọc Precision riêng
lẻ để đánh giá khả năng tìm đủ polyp.

| Điều kiện | Kvasir U-Net | Kvasir ResUNet34 | CVC U-Net | CVC ResUNet34 |
|---|---:|---:|---:|---:|
| Dice ≥0,8 | 56/100 | 86/100 | 226/612 | 426/612 |
| Dice <0,5 | 12/100 | 5/100 | 213/612 | 71/612 |
| Pred rỗng, GT không rỗng | 0 | 0 | 25 | 25 |
| TP=0, kể cả pred rỗng | 2 | 0 | 58 | 28 |

Hai nhóm pred rỗng CVC chỉ trùng **3 ID: 51, 246, 568**; mỗi mô hình có
22 ID riêng. Dice của ResUNet34 tăng/giảm/hòa trên **84/16/0** ảnh Kvasir
và **506/93/13** ảnh CVC. Không kết luận mô hình luôn tốt hơn ở từng ảnh.

### 4.1. Đường cong train–validation và lựa chọn checkpoint

![Loss và mean Dice train–validation của hai lần chạy mới](../report/results/analysis_new/training_curves.png)

Ở checkpoint chọn, train/validation Dice U-Net là **0,9465/0,7627**;
ResUNet34 là **0,9646/0,8866**. Đến epoch cuối, train Dice tiếp tục tăng
trong khi validation không vượt checkpoint tốt nhất. Đây là dấu hiệu
overfitting, không có cơ sở nói tăng thêm epoch chắc chắn sẽ tốt hơn.

Checkpoint epoch 45/16 được chọn từ Kvasir validation, không từ điểm
test hay CVC. Budget/scheduler/early stopping có cùng quy tắc; số epoch
dừng khác nhau là kết quả của validation. Phép so sánh đổi **cấu hình mô
hình**, giữ loss Dice+BCE và các thiết lập chung; không rút kết luận về
ảnh hưởng thay loss từ hai run này.

## 5. Kết luận và giới hạn

Với hai run mới, ResUNet34 cao hơn về mean Dice/IoU trên Kvasir và CVC,
giảm gap chuyển miền, cải thiện Precision/Recall và HD95 Kvasir. Tuy vậy,
HD95 toàn CVC của cả hai vẫn ∞ do 25 pred rỗng; chỉ mean hữu hạn giảm.
Cả hai có nhóm nhỏ và nhóm lớn khó hơn nhóm vừa; U-Net thể hiện rõ lỗi
thừa vùng nhỏ và thiếu vùng lớn, ResUNet34 giảm nhiều lỗi nhưng còn các
ca bỏ sót hoàn toàn và ảnh kém U-Net.

Kết luận này áp dụng hai cấu hình, một seed và một split theo ảnh tại
256×256. Chưa kiểm chứng độc lập theo bệnh nhân/video, chưa đo biến thiên
giữa nhiều lần train và chưa cô lập riêng pretraining. Các giải thích
về đặc điểm ảnh là giả thuyết dựa trên FP/FN và hình minh họa, không phải
kết luận nhân quả. CI theo ảnh không khắc phục được các giới hạn đó.

### Dữ liệu để kiểm tra và tạo lại biểu đồ

- [Bảng tổng thể](../report/results/analysis_new/overall.csv),
  [bảng nhóm diện tích](../report/results/analysis_new/by_size.csv).
- [Đầy đủ từng ảnh](../report/results/analysis_new/per_image.csv),
  [lịch sử train](../report/results/analysis_new/training_history.csv),
  [cấu hình và metric gốc](../report/results/analysis_new/runs.json).
- Tạo lại các biểu đồ từ dữ liệu đã lưu, không train thêm:
  `python scripts/analyze_segmentation.py`.

Các biểu đồ dùng số liệu được tính từ CSV hiện có; hình mẫu chỉ được
tham khảo về bố cục, không dùng làm nguồn điểm số hoặc khoảng tin cậy.
