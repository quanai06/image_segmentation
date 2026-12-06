# Phân tích U-Net và U-Net encoder ResNet34 theo hai notebook trên GitHub

## 1. Phạm vi và nguồn kết quả

Tài liệu này phân tích **hai notebook đã train đang lưu trên nhánh `nem`**,
phiên bản `8eb477dff702948b4cdeb8af636735f81e3a8e4b`:

- [Unet.ipynb trên GitHub](https://github.com/quanai06/image_segmentation/blob/8eb477dff702948b4cdeb8af636735f81e3a8e4b/notebooks/Unet.ipynb).
- [Unet_ResNet34.ipynb trên GitHub](https://github.com/quanai06/image_segmentation/blob/8eb477dff702948b4cdeb8af636735f81e3a8e4b/notebooks/Unet_ResNet34.ipynb).
- [Số liệu đã trích xuất của cùng phiên bản](https://github.com/quanai06/image_segmentation/blob/8eb477dff702948b4cdeb8af636735f81e3a8e4b/report/results/experiments.json).

Phạm vi là **test Kvasir-SEG, 100 ảnh mỗi mô hình**, đánh giá bằng Dice và
IoU. Không ghép số liệu CVC hoặc các lần chạy khác vào hai notebook này.
Các ảnh minh họa dưới đây cũng lấy từ đúng phiên bản GitHub nói trên.

Dice/IoU trong phần kết quả là **chỉ số đánh giá** trên mask nhị phân.
Loss huấn luyện của cả hai là **0,5 BCEWithLogits + 0,5 soft Dice**, không
phải hai thí nghiệm huấn luyện riêng bằng Dice loss và IoU loss.

## 2. Thiết lập và mức độ công bằng của phép so sánh

| Thành phần | U-Net từ đầu | U-Net ResNet34 pretrained |
|---|---|---|
| Kiến trúc | U-Net tự cài, khởi tạo ngẫu nhiên | Encoder ResNet34 ImageNet, decoder tự cài; fine-tune toàn bộ |
| Dataset | Kvasir-SEG | Kvasir-SEG |
| Split được ghi nhận | 80/20, phần giữ lại chia 50/50; seed 42 | Cùng mô tả cách chia và seed |
| Số ảnh train / val / test | 800 / 100 / 100 | 800 / 100 / 100 |
| Kích thước / batch size | 256×256 / 2 | 256×256 / 2 |
| Chuẩn hóa ảnh | Đưa về [0,1] | Chuẩn hóa ImageNet |
| Loss | 0,5 BCE + 0,5 soft Dice | 0,5 BCE + 0,5 soft Dice |
| Optimizer / learning rate đầu | Adam / 1e-4 | Adam / 1e-4 |
| Ngưỡng sigmoid | 0,5 | 0,5 |
| Epoch đã chạy / checkpoint chọn | 42 / 32 | 30 / 20 |

Đây là so sánh hai cấu hình thực tế, còn khác cả kiến trúc và chuẩn hóa
đầu vào. Vì vậy, chưa thể quy toàn bộ mức cải thiện cho pretrained weights.
Muốn cô lập riêng pretraining cần giữ cùng kiến trúc, decoder, preprocessing
và chỉ đổi khởi tạo random/pretrained.

Thông tin split trong bản kết quả hiện có được tái dựng từ mô tả và thứ
tự manifest; đã đối chiếu năm ID test nhìn thấy ở mỗi notebook, **chưa có
bằng chứng đối chiếu đầy đủ toàn bộ ID của hai lần chạy gốc**. Cùng seed
và cùng số ảnh chưa đủ chứng minh cùng tập test nếu thứ tự đầu vào khác.
Các so sánh dưới đây được trình bày trong giới hạn đó.

## 3. Cách hiểu Dice và IoU

TP là pixel polyp dự đoán đúng; FP là pixel nền bị dự đoán thành polyp;
FN là pixel polyp bị bỏ sót:

```text
Dice = 2TP / (2TP + FP + FN)
IoU  =  TP / ( TP + FP + FN)
```

Cả hai càng gần 1 thì mask dự đoán càng chồng lấp GT tốt. Khi GT không
rỗng, điểm 0 nghĩa là không có phần giao nhau: có thể do không tạo mask
hoặc tạo mask ở sai vị trí. Điểm thấp không tự xác định lỗi là FP hay FN.

Với cùng một ảnh, `Dice = 2IoU/(1+IoU)`, nên IoU thường thấp hơn Dice.
Quan hệ này không áp trực tiếp cho các trung bình theo ảnh.

Hai cách gộp điểm cần phân biệt:

- **Global:** cộng TP/FP/FN của toàn bộ test rồi tính một điểm chung.
- **Mean per-image:** tính điểm từng ảnh rồi lấy trung bình, mỗi ảnh có
  trọng số bằng nhau. Phần phân tích nhóm trong tài liệu dùng cách này.

Global và mean per-image khác nhau không tự có nghĩa code tính sai. Khi
so sánh, phải dùng cùng cách gộp cho cả hai mô hình và ghi rõ trong bảng.

## 4. Kết quả tổng thể trên Kvasir-SEG

| Mô hình | Global Dice | Global IoU | Mean Dice | Mean IoU |
|---|---:|---:|---:|---:|
| U-Net từ đầu | 0,7680 | 0,6233 | 0,7636 | 0,6580 |
| U-Net ResNet34 pretrained | **0,8912** | **0,8038** | **0,8968** | **0,8246** |

Cấu hình ResNet34 cao hơn ở cả hai cách gộp. Mean Dice tăng **13,32 điểm
phần trăm**, mean IoU tăng **16,65 điểm phần trăm**. Mức tăng được tính
bằng `100 × (điểm ResNet34 − điểm U-Net)`, không phải phần trăm tăng tương đối.

Kết quả phù hợp với việc cấu hình encoder pretrained phân đoạn tốt hơn
về trung bình trong hai run đã lưu. Tuy nhiên, kiến trúc, chuẩn hóa và
mức kiểm chứng split ở mục 2 chưa cho phép kết luận nhân quả riêng về
pretraining hoặc khả năng tổng quát hóa sang dataset khác.

## 5. Thường làm tốt hoặc gặp khó ở đâu?

### 5.1. Theo diện tích vùng GT

Diện tích là tỷ lệ pixel GT trên ảnh đã resize 256×256, không phải kích
thước vật lý của polyp. Số lượng nhóm được ghi nhận giống nhau ở hai run.

| Diện tích GT | N mỗi run | Dice U-Net | Dice ResNet34 | IoU U-Net | IoU ResNet34 |
|---|---:|---:|---:|---:|---:|
| 1–<5% | 19 | 0,6052 | 0,8705 | 0,5028 | 0,7856 |
| 5–<20% | 47 | **0,8323** | **0,9168** | **0,7351** | **0,8553** |
| ≥20% | 34 | 0,7571 | 0,8838 | 0,6383 | 0,8038 |

Cả hai có mean Dice/IoU cao nhất ở nhóm **5–<20%**, thấp nhất ở nhóm
**1–<5%**. Khi mask nhỏ, một lượng FP hoặc FN nhất định chiếm tỷ lệ lớn
hơn trong mẫu số Dice/IoU, nên sai lệch có thể làm điểm giảm mạnh.

ResNet34 cải thiện mọi nhóm diện tích được báo cáo, nổi bật là nhóm nhỏ:
mean Dice tăng từ 0,6052 lên 0,8705. Nhóm ≥20% vẫn thấp hơn nhóm 5–<20%,
cho thấy vùng lớn chưa chắc dễ: mô hình có thể chỉ dự đoán phần rõ nhất
và bỏ các phần còn lại. Đó là biểu hiện lỗi, chưa chứng minh nguyên nhân.

Test của hai notebook không có nhóm GT dưới 1% trong bảng đã lưu; không
suy rộng kết luận sang nhóm polyp rất nhỏ hơn mức đó.

### 5.2. Theo việc GT chạm mép ảnh

| Nhóm | N mỗi run | Dice U-Net | Dice ResNet34 | IoU U-Net | IoU ResNet34 |
|---|---:|---:|---:|---:|---:|
| Không chạm mép | 79 | 0,7773 | 0,9095 | 0,6781 | 0,8439 |
| Chạm mép | 21 | 0,7121 | 0,8488 | 0,5825 | 0,7519 |

Cả hai có điểm trung bình thấp hơn ở nhóm chạm mép, ResNet34 vẫn cao hơn
U-Net. Một giả thuyết là vùng sát mép thiếu hình dạng/ngữ cảnh đầy đủ.
Các nhóm có thể khác cả diện tích và hình dạng, nên bảng này chưa cô lập
riêng tác động của việc chạm mép.

### 5.3. Phân bố điểm và lỗi thất bại

| Điều kiện | U-Net | ResNet34 |
|---|---:|---:|
| Dice ≥0,8 | 59/100 | **84/100** |
| Dice <0,5 | 10/100 | **0/100** |
| Có GT nhưng pred rỗng | 0/100 | 0/100 |
| Không có pixel dự đoán giao GT | 2/100 | 0/100 |
| Bỏ sót hơn 50% pixel GT | 12/100 | 2/100 |
| Hơn 50% pixel dự đoán là nền | 7/100 | 1/100 |

ResNet34 có nhiều ảnh đạt Dice cao hơn và ít ca lỗi nghiêm trọng hơn
theo các điều kiện đã thống kê. Các hàng lỗi có thể chồng lấn; không cộng
chúng thành một tổng số ảnh sai. Ngưỡng 0,8/0,5 chỉ dùng mô tả kết quả,
không phải tiêu chuẩn chấp nhận sử dụng thực tế.

## 6. Phân tích ảnh minh họa

Mỗi hình gồm bốn cột: ảnh gốc, GT, mask dự đoán, overlay. Xanh lá là TP,
đỏ là FP, xanh dương là FN. Top-5 được chọn theo điểm, không phải mẫu
ngẫu nhiên đại diện toàn bộ test.

### 6.1. U-Net từ đầu

![Năm ảnh U-Net có Dice cao nhất trong notebook trên GitHub](../report/results/unet_kvasir/test_best_cases.png)

Các ảnh tốt có GT tương đối tập trung, dự đoán phủ gần hết vùng thật,
FP/FN chủ yếu thành dải nhỏ quanh biên. Dice nằm khoảng 0,961–0,981 theo
số hiển thị. Đây là ví dụ mạng học được vị trí và hình dạng ở một số ảnh;
mô tả “biên rõ” chưa được gán nhãn cho toàn bộ test để thống kê tần suất.

![Năm ảnh U-Net có Dice thấp nhất trong notebook trên GitHub](../report/results/unet_kvasir/test_worst_cases.png)

**Hàng 1–2:** pred xuất hiện ở vị trí khác GT, Dice/IoU đều bằng 0. Đây
là chọn sai vùng, không phải mạng không tạo dự đoán. Một giả thuyết là
các cấu trúc mô có màu hoặc hình khối gần giống nhau gây nhầm lẫn.

**Hàng 3 và 5:** pred mở rộng hoặc có nhiều mảnh ở nền, thể hiện bằng
vùng đỏ lớn. Với GT nhỏ, lượng FP này làm Dice/IoU giảm mạnh. Một số
vùng dự đoán nằm gần vùng sáng nhưng chưa có nhãn độ sáng/mô học cho
toàn test để kết luận mọi niêm mạc sáng đều gây lỗi.

**Hàng 4:** GT hẹp, kéo dài; mô hình chỉ giữ một phần nhỏ, Dice khoảng
0,129. Việc resize và giảm độ phân giải trong encoder có thể làm khó
giữ chi tiết mảnh, nhưng chưa có ablation để xác định nguyên nhân này.

### 6.2. U-Net encoder ResNet34 pretrained

![Năm ảnh ResNet34 có Dice cao nhất trong notebook trên GitHub](../report/results/unet_resnet34_kvasir/test_best_cases.png)

Các ảnh tốt cho thấy vùng TP phủ gần hết GT và ít FP/FN quanh biên.
Những ví dụ này hỗ trợ kết quả mean Dice cao và 84 ảnh có Dice ≥0,8,
không có nghĩa mô hình xử lý tốt mọi ảnh hoặc mọi điều kiện.

![Năm ảnh ResNet34 có Dice thấp nhất trong notebook trên GitHub](../report/results/unet_resnet34_kvasir/test_worst_cases.png)

**Hàng 1 và 4:** dự đoán giữ một số phần của GT nhưng bỏ vùng còn lại,
thể hiện bằng nhiều FN. Dice khoảng 0,613/0,652 dù pred có giao GT.

**Hàng 3:** dự đoán lan sang mô liền kề, tạo FP và Dice khoảng 0,634.
Mạng pretrained vẫn có thể dự đoán quá rộng.

**Cùng ảnh ở hàng 1 của hình lỗi U-Net và hàng 2 của hình lỗi ResNet34:**
U-Net chọn sai vị trí với Dice=0; ResNet34 tìm được phần GT nhưng vẫn
còn FP/FN, Dice khoảng 0,617. Đây là cải thiện, chưa phải phân đoạn hoàn hảo.

## 7. Đối chiếu cùng ID: cải thiện và ngoại lệ

Bản tổng hợp hiện có năm dòng preview cho mỗi mô hình. Hai ví dụ sau
được ghép theo đúng ID, không ghép theo thứ hạng trong hình top-5.

| ID ảnh | Dice U-Net | Dice ResNet34 | IoU U-Net | IoU ResNet34 |
|---|---:|---:|---:|---:|
| cju8abobpqbir08189u01huru | 0,9081 | 0,9889 | 0,8316 | 0,9781 |
| cju1brhsj3rls0855a1vgdlen | 0,6990 | 0,6343 | 0,5372 | 0,4645 |

Ở ảnh thứ nhất, ResNet34 giảm FP từ 337 xuống 104 và FN từ 908 xuống 53,
phù hợp với việc cải thiện cả độ bao phủ lẫn độ chính xác vùng dự đoán.

Ở ảnh thứ hai, FP tăng từ 2.253 lên 2.786 và FN từ 2 lên 109; cả Dice
và IoU đều giảm. Đây là bằng chứng trực tiếp rằng **tốt hơn về trung
bình không đồng nghĩa tốt hơn ở mọi ảnh**. Không dùng năm dòng preview
để suy ra số ảnh tăng/giảm điểm của toàn bộ 100 ảnh.

## 8. Kết luận và giới hạn

Trong hai notebook được giữ nguyên trên GitHub, cấu hình ResNet34
pretrained đạt mean Dice/IoU **0,8968/0,8246**, cao hơn **0,7636/0,6580**
của U-Net từ đầu. ResNet34 cải thiện các nhóm diện tích và chạm mép đã
báo cáo, tăng số ảnh Dice ≥0,8 từ 59 lên 84 và giảm các ca bỏ sót lớn.

Cả hai đạt mean Dice/IoU cao nhất với GT chiếm 5–<20% ảnh. GT nhỏ hoặc
chạm mép có điểm thấp hơn; hình minh họa cho thấy các lỗi chọn nhầm vị
trí, dự đoán thừa nền, bỏ vùng mảnh và thiếu phần GT phức tạp. ResNet34
giảm nhiều lỗi nhưng vẫn có ví dụ kém hơn U-Net.

Kết luận cần đi cùng giới hạn: một seed, khác kiến trúc và chuẩn hóa,
chưa xác minh đủ ID split gốc, và chỉ có preview từng ảnh trong bản tổng
hợp. Dice/IoU đo chồng lấp, không tự xác định nguyên nhân sai. Chưa có
đánh giá CVC trong hai notebook này, nên tài liệu không kết luận về
chuyển miền hoặc hiệu quả của các loss chưa được chạy.
