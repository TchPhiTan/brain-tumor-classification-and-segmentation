# Đề cương và phân công đồ án Brain Tumor MRI 2D

**Tên đề tài đề xuất:** Phân loại và phân đoạn u não trên MRI 2D với BRISC 2025 và xây dựng ứng dụng minh họa bằng Streamlit.

## 1. Phạm vi đồ án

- **Task 1 · Classification.** Phân loại một lát cắt MRI não thành **Có u** hoặc **Không có u**.
- **Task 2 · Segmentation.** Phân đoạn nhị phân trên từng lát cắt, với hai nhãn pixel **Vùng u** và **Nền**.
- **Dữ liệu:** Dùng **BRISC 2025** cho cả hai nhánh. Giữ tập test chính thức, tách validation từ tập train và chuẩn bị minh chứng về cách chia tập, nguồn nhãn và chất lượng cặp ảnh–mask.
- **Kỹ thuật môn học:** Áp dụng resize, liên thông pixel, cân bằng histogram và lọc Gaussian miền tần số. Đo tác động của từng kỹ thuật bằng đối chứng. Nhóm có thể thu gọn số lượt huấn luyện hoặc mở rộng kỹ thuật nếu phù hợp. Các bài tập thực hành không nằm trong nội dung phải nộp.
- **Đối chứng:** Giảng viên chấp nhận CNN–ResNet18 và Otsu–U-Net. Báo cáo cần giải thích tiêu chí chọn và câu hỏi mà mỗi cặp đối chứng trả lời.
- **Demo:** Streamlit chạy cục bộ được chấp nhận. Bổ sung Grad-CAM nếu tích hợp được. Đầu ra phân đoạn gồm mask nhị phân và ảnh chồng mask.
- **Hồ sơ nộp:** Việc xử lý mẫu Word và điền phiếu điểm thực hiện sau. Phần phân công ở cuối file là bản làm việc cho nhóm hai người.

PDF yêu cầu đồ án là căn cứ chính. Danh sách đề tài xác định phân loại nhị phân là nhiệm vụ chính, gợi ý Grad-CAM và nêu segmentation là hướng mở rộng. Bốn slide bài giảng cung cấp cơ sở cho các kỹ thuật xử lý ảnh. Phiếu điểm được dùng để lập danh sách minh chứng và người phụ trách vấn đáp.

## 2. Yêu cầu nghiệm thu theo PDF

| Hạng mục | Đầu ra cần có |
|---|---|
| Dataset thực tế | Nguồn, kích thước, định dạng, ý nghĩa và phân bố nhãn, tỉ lệ train/validation/test, ảnh mẫu. Mô tả công cụ và quy trình nếu tự thu thập hoặc bổ sung ảnh. Ghi rõ resize, normalize và augmentation nếu dùng. |
| Pipeline và mô hình | Ít nhất một pipeline hoàn chỉnh. Có sơ đồ, input/output, lý do chọn phương pháp và pseudo-code hoặc mô tả thuật toán. Với học sâu, lưu loss, accuracy, epoch, batch size, optimizer và learning rate. |
| Đánh giá | Có bảng so sánh giữa các mô hình hoặc phương pháp và giữa các cấu hình tiền xử lý. Dùng Accuracy, Precision, Recall và F1 cho classification, Dice và IoU cho segmentation. Kèm ảnh trước/sau, ca lỗi, giới hạn dữ liệu và hướng cải thiện. |
| Demo trực tiếp | Chọn ảnh từ máy, chạy toàn bộ pipeline và hiện kết quả. Với đề tài này, giao diện có ảnh gốc, ảnh trung gian, nhãn, điểm dự đoán, mask và overlay. Camera là tùy chọn. |
| Báo cáo | Ít nhất **40 trang, không tính phụ lục**. Có hình ảnh, sơ đồ, bảng biểu, mô tả thuật toán và trích dẫn **IEEE**. Dùng IEEE vì đáp ứng cả PDF và phiếu điểm. Trình bày theo quy định nhà trường. |

**Tám phần báo cáo theo thứ tự:** Giới thiệu → Tổng quan lý thuyết xử lý ảnh → Mô tả bài toán và dataset → Phương pháp đề xuất/mô hình → Thí nghiệm, kết quả và so sánh → Demo ứng dụng → Kết luận và hướng phát triển → Tài liệu tham khảo. Khi chuẩn bị nộp, xác nhận mẫu Word, cách tính 40 trang, hạn nộp, danh sách tệp và nơi nộp video.

Đã tạo [mẫu cấu trúc báo cáo Word](../reports/Cau_truc_bao_cao_Brain_Tumor_MRI.docx) với các chương/mục chi tiết, bảng phân bổ trang tham khảo, khung kết quả và hướng dẫn cập nhật mục lục. Mẫu này là khung điền nội dung, không thay thế mẫu trình bày chính thức của trường nếu có.

## 3. Dữ liệu BRISC 2025

- Dùng ảnh JPEG và mask PNG của BRISC 2025. Gộp `glioma`, `meningioma` và `pituitary` thành **Có u**. Dùng `no_tumor` cho **Không có u**. [Bài công bố BRISC](https://www.nature.com/articles/s41597-026-06753-y) · [Notebook BRISC trên Kaggle](https://www.kaggle.com/code/briscdataset/getting-started-with-brisc-2025)
- Thành viên 1 chia dữ liệu một lần khi làm bộ nạp. Giữ test chính thức, bỏ các ảnh train trùng pixel với test bằng kiểm tra tự động, rồi tách khoảng 20% phần train còn lại làm validation theo nhãn gốc với seed cố định. Dùng cùng danh sách tên ảnh cho hai nhánh.
- Nhánh phân đoạn lấy ảnh có mask cùng tên. Chọn cấu hình trên validation và đánh giá test sau khi chốt. Báo cáo ghi nguồn dữ liệu, số lượng thực tế theo tập và lớp, kèm một ảnh MRI chồng mask chuẩn. Đơn vị đánh giá là lát cắt.

### 3.1. Mức độ đáp ứng của dữ liệu và notebook

| Task | Dữ liệu và minh chứng hiện có | Việc còn lại |
|---|---|---|
| 1 · Phân loại nhị phân | 3.917 ảnh train, 979 validation, 1.000 test. Notebook 01–04 giải thích nhãn, phân bố và tiền xử lý. Đã chạy các cấu hình C1, CNN_hist, C2, C3 và C3_aug; C3 có lượt đánh giá test sau khi chọn cấu hình. | Hoàn tất tổng hợp kết quả, kiểm tra cấu hình suy luận của demo và trình bày rõ việc chọn mô hình trên validation trước khi dùng test. |
| 2 · Phân đoạn nhị phân | 3.063/766/860 cặp ảnh–mask ở train/validation/test. Notebook 03, 05, 06 minh họa hình học, lọc và baseline Otsu. Đã chạy S2/S4, S2_aug, S2_neg20 và S2_neg20_aug; đã phân tích Dice/IoU, ca u nhỏ và dương tính giả trên validation. | Chưa đánh giá test phân đoạn. Giữ test chưa mở cho tới khi nhóm chốt cấu hình và quy tắc hậu xử lý; sau đó xuất checkpoint, ngưỡng và quy tắc khôi phục mask. |

104 dòng train trùng test được đánh dấu loại. Classification đã có các lượt huấn luyện đầy đủ và một lượt C3 đánh giá test; segmentation đã được so sánh trên validation nhưng chưa chấm test. [Bảng kiểm dữ liệu và giới hạn đánh giá](../reports/kiem_tra_truoc_train.md)

## 4. Áp dụng bài giảng và thiết kế pipeline

| Bài giảng | Áp dụng | Hình hoặc số liệu cần lưu |
|---|---|---|
| **Bài 1 · Tổng quan**, slide 30–40 | Biểu diễn ảnh, tăng cường, nhận dạng và phân đoạn qua pipeline hai nhánh. | Sơ đồ từ ảnh MRI tới nhãn và mask. |
| **Bài 2 · Cơ sở ảnh số**, slide 3–27 | Khảo sát mức xám và độ phân giải. Resize giữ tỉ lệ, đệm biên. Dùng nội suy láng giềng gần nhất cho mask. Hậu xử lý theo liên thông 8. | Ảnh và mask trước/sau resize, ảnh minh họa biên u nhỏ, mask trước/sau lọc thành phần. |
| **Bài 3 · Biến đổi mức xám và miền không gian**, slide 25–33, 41–62 | So sánh tiền xử lý cơ bản với cân bằng histogram toàn cục. Gamma là kỹ thuật minh họa hoặc mở rộng nếu hữu ích. | Ảnh và histogram trước/sau, chỉ số trên cùng mô hình. |
| **Bài 4 · Lọc miền tần số**, slide 12–27, 32–47 | Thử DFT → lọc thông thấp Gaussian → DFT ngược. Phân tích ảnh hưởng lên nhiễu và biên u. | Phổ biên độ, bộ lọc, ảnh sau lọc và bảng đối chứng. |

```text
Ảnh MRI 2D → Đọc ảnh → Tiền xử lý cơ bản / cấu hình thử nghiệm
                      ├─ Phân loại → Có u / Không có u + điểm dự đoán
                      └─ Phân đoạn → Bản đồ xác suất → Mask → Overlay
```

Hai nhánh chạy độc lập. Hợp đồng tích hợp chung gồm cách đọc ảnh, kích thước, thứ tự biến đổi, ánh xạ nhãn, định dạng đầu ra, vị trí trọng số và phép đưa mask về ảnh gốc. Grad-CAM lấy từ nhánh phân loại và được đặt nhãn **Vùng ảnh ảnh hưởng đến dự đoán**. Mask từ nhánh phân đoạn được hiển thị dưới tên **Vùng u dự đoán**.

## 5. Chọn mô hình và thiết kế thực nghiệm

**Tiêu chí chọn:** Phù hợp đầu ra, có vai trò đối chứng rõ, chi phí huấn luyện, khả năng tái lập, khả năng giải thích và tốc độ suy luận khi demo.

| Phương pháp | Vai trò |
|---|---|
| **CNN cơ bản** | Baseline phân loại huấn luyện từ đầu, kiến trúc gọn, dễ giải thích convolution và pooling. |
| **ResNet18 transfer learning** | Phương án phân loại có backbone tiền huấn luyện và kết nối residual, phù hợp ngân sách của đồ án. So với CNN để đánh giá hai phương án hoàn chỉnh. Có thể thêm ResNet18 khởi tạo ngẫu nhiên nếu cần đo riêng lợi ích của trọng số tiền huấn luyện. |
| **Otsu + liên thông** | Baseline phân đoạn dựa trên mức xám. Khóa vùng xử lý, phía của ngưỡng và quy tắc chọn thành phần trên validation. Tạo mask từ ảnh đầu vào, rồi mới dùng mask chuẩn để chấm. |
| **U-Net 2D** | Học dự đoán theo pixel từ cặp ảnh–mask. Phù hợp để phân tích độ khớp vùng u và khả năng giữ chi tiết biên. |

### 5.1. Ma trận thí nghiệm

| Mã | Phương pháp | Cấu hình |
|---|---|---|
| C1 | CNN cơ bản | Resize/đệm biên + chuẩn hóa. |
| C2 | ResNet18 | Tiền xử lý cơ bản, làm mốc tham chiếu cho C3. |
| C3 | ResNet18 | Thêm cân bằng histogram. |
| S1 | Otsu + liên thông | Phân đoạn truyền thống với quy tắc đã khóa. |
| S2 | U-Net 2D | Tiền xử lý cơ bản, làm mốc tham chiếu cho S4. |
| S4 | U-Net 2D | Thêm Gaussian thông thấp miền tần số. |

Giữ dữ liệu, cách chia, cách tính chỉ số và các thiết lập còn lại cố định khi so sánh từng kỹ thuật tiền xử lý. So U-Net **trước/sau hậu xử lý liên thông** trên cùng đầu ra để đo tác động mà không cần huấn luyện lại. Với resize, trước hết minh họa ảnh và mask ở hai kích thước, rồi thêm một lượt U-Net ở kích thước khác nếu đủ thời gian. Đánh giá mask ở cùng hệ tọa độ ảnh.

### 5.2. Chỉ số và quy tắc báo cáo

- **Phân loại:** Accuracy, Precision, Recall, F1 với lớp dương là **Có u**. Dùng F1 trên validation để chọn cấu hình và ngưỡng. Xem thêm Recall, ma trận nhầm lẫn, ca dự đoán đúng/sai và âm tính giả.
- **Phân đoạn:** Dice và IoU vùng u trên ảnh test có mask chuẩn. Dùng Dice trên validation khi chọn cấu hình. Minh họa ca tốt, tô thiếu, tô lan và tác động lên u nhỏ. Với ảnh được xác minh **Không có u**, báo cáo riêng tỉ lệ ảnh phát sinh vùng u dự đoán.
- **Minh chứng tái lập:** Lưu cấu hình dữ liệu, model, số epoch, batch size, optimizer, learning rate, loss và accuracy train/validation. Với phân đoạn, lưu thêm đường Dice validation. Ghi cả trường hợp lọc hoặc hậu xử lý làm giảm kết quả.

## 6. Demo Streamlit và thứ tự triển khai

Demo nhận một ảnh MRI JPG/PNG từ máy và hiển thị ảnh gốc, ảnh sau tiền xử lý, nhãn, điểm dự đoán, mask và overlay. Khi có mask tham chiếu, hiển thị cùng ảnh dự đoán để đối chiếu. Chuẩn bị ca có u, ca không u và một ca lỗi hoặc hai nhánh bất đồng. Nếu hoàn thành Grad-CAM, thêm ảnh chồng heatmap của bộ phân loại. Điểm dự đoán hiển thị theo từng ảnh, còn Accuracy được báo cáo trên tập test. Demo phục vụ mục đích học thuật.

| Thứ tự | Đầu ra |
| --- | --- |
| **1. Chạy bản cơ bản · Đã hoàn thành** | Notebook và ứng dụng đã có luồng classification/segmentation; các lượt smoke test kiểm tra nạp dữ liệu, forward/backward, checkpoint và đầu ra mask/overlay. |
| **2. So sánh và đánh giá · Đã triển khai một phần** | Đã chạy các cấu hình classification C1/C2/C3 cùng biến thể CNN_hist và C3_aug; kết quả C3 có đánh giá test. Phân đoạn đã có Otsu/U-Net, S2/S4 và các đối chứng âm tính/augmentation trên validation. Chưa chấm test segmentation. |
| **3. Demo và nộp · Demo đã triển khai** | Streamlit có classification, segmentation và các bài học xử lý ảnh. Việc hoàn tất báo cáo, rà soát số liệu cuối cùng và nộp theo yêu cầu lớp vẫn do nhóm thực hiện. Grad-CAM là phần mở rộng tùy chọn, chưa được xác nhận là đã triển khai. |

### 6.1. Giao diện trình diễn hai task

Người dùng tải một lát MRI một lần. Hai mô hình ảnh suy luận độc lập để người xem có thể đối chiếu cả trường hợp hai nhánh bất đồng.

| Mục Streamlit | Đầu ra và cách trình diễn |
|---|---|
| Task 1 · Classification | Ảnh gốc và ảnh đã chuẩn hóa, nhãn Có u/Không có u, điểm Có u. Dùng ca minh họa có nhãn để giải thích một dự đoán đúng và một ca sai. |
| Task 2 · Segmentation | Ảnh gốc, bản đồ xác suất, mask và overlay ở kích thước gốc. Khi người dùng cung cấp mask chuẩn, hiện thêm Dice/IoU của ca đó. |

Khi nghiệm thu, chạy ứng dụng từ một phiên mới bằng checkpoint đã chọn. Dùng cùng một ảnh để kiểm tra nhãn, điểm dự đoán và độ khớp của overlay trên ảnh gốc. Lưu ảnh chụp kết quả của hai task cho báo cáo.

## 7. Phân công công việc cho nhóm hai người

| Người | Bắt đầu ngay | Việc tiếp theo và bàn giao |
| --- | --- | --- |
| **Thành viên 1** | Làm bộ nạp BRISC, danh sách train/validation/test dùng chung và tiền xử lý cơ bản. Chạy CNN phân loại. | So sánh CNN với ResNet18, thử cân bằng histogram, lưu Accuracy/Precision/Recall/F1. Tích hợp Streamlit và tổng hợp báo cáo. |
| **Thành viên 2** | Lấy một cặp MRI–mask từ train chính thức để làm Otsu + liên thông 8. Hiển thị mask trên MRI gốc và tính Dice/IoU. | So sánh Otsu với U-Net, thử Gaussian miền tần số và đối chiếu trước/sau lọc liên thông. Bàn giao hàm suy luận phân đoạn, trọng số, số liệu và ảnh overlay. Phụ trách trích dẫn và định dạng báo cáo. |
| **Cả hai** | Thống nhất cách tiền xử lý và thử hai nhánh trên cùng một ca mẫu. | Tích hợp hai checkpoint vào Streamlit, kiểm tra cả hai đầu ra trên cùng ảnh, duyệt bảng kết quả và diễn tập demo. |

### Người phụ trách từng dòng trên phiếu điểm

Mỗi dòng có một người chịu trách nhiệm tổng hợp minh chứng và vấn đáp. Hai người phối hợp khi một tiêu chí cần kết quả của cả hai nhánh. Mỗi mục có 110 điểm thang, trong khi hai sinh viên cộng lại được ghi nhận tối đa 80 điểm sau khi áp trần mục. Phân công đủ 15 dòng vì vậy cần tách thang điểm được giao khỏi điểm thực tế được ghi nhận.

| Mục | Nội dung vấn đáp | Thang điểm | Phụ trách |
|---|---|---:|---|
| 1.1 | Phân tích bài toán, ảnh đầu vào và sơ đồ pipeline | 20 | Thành viên 1 |
| 1.2 | Tiền xử lý, tăng cường ảnh và minh họa trước/sau | 20 | Thành viên 1 |
| 1.3 | Kỹ thuật chính, nguyên lý và tham số mô hình | 30 | Thành viên 2 |
| 1.4 | Cải tiến so với phương pháp gốc | 20 | Thành viên 2 |
| 1.5 | Demo và ảnh trung gian | 20 | Thành viên 1 |
| 2.1 | Dữ liệu, nhãn, phân bố lớp và chia tập | 20 | Thành viên 1 |
| 2.2 | Quy trình thực nghiệm và chỉ số | 25 | Thành viên 2 |
| 2.3 | Kết quả định lượng, định tính và phân tích lỗi | 20 | Thành viên 1 |
| 2.4 | So sánh các phương pháp đối chứng | 20 | Thành viên 1 |
| 2.5 | Độ bền vững hoặc ablation | 25 | Thành viên 2 |
| 3.1 | Cấu trúc và mức độ đầy đủ của báo cáo | 25 | Thành viên 1 |
| 3.2 | Quá trình khảo sát, xây dựng và đánh giá | 20 | Thành viên 2 |
| 3.3 | Hình, bảng, sơ đồ, thuật toán và kết quả | 25 | Thành viên 1 |
| 3.4 | Trích dẫn trong bài và tài liệu tham khảo | 20 | Thành viên 2 |
| 3.5 | Định dạng và trình bày học thuật | 20 | Thành viên 2 |

| Thành viên | Mục 1 thang → trần | Mục 2 thang → trần | Mục 3 thang → trần | Tổng tối đa ghi nhận |
|---|---:|---:|---:|---:|
| Thành viên 1 | 60 → 40 | 60 → 40 | 50 → 40 | **100** |
| Thành viên 2 | 50 → 40 | 50 → 40 | 60 → 40 | **100** |

**Cách tính:** Điểm ghi nhận mỗi mục là `min(40, tổng điểm thực tế giảng viên chấm cho sinh viên trong mục)`. Tổng kết là `min(100, điểm ghi nhận Mục 1 + Mục 2 + Mục 3)`. Các mức 40 và 100 trong bảng là điểm tối đa. Phân công mới chia mỗi mục theo cặp **50/60 điểm thang**, tạo dư địa ít nhất **10 điểm** cho cả hai ở mọi mục trước khi điểm tối đa của mục giảm dưới 40.

**Khi chốt hồ sơ nộp:** Xác nhận phiên bản phiếu và vị trí nộp link video. Sheet *Hướng dẫn* nhắc cột link video, trong khi sheet *Cuối kỳ* hiển thị cột **Chữ ký**. Trong bảng tổng kết hiện có, công thức dưới **Mục 3** cộng Mục 1 và Mục 2, còn cột **Tổng kết** đếm số nội dung được giao.

## 8. Tài liệu đối chiếu

- Yêu cầu đồ án, danh sách đề tài, phiếu điểm và slide Bài 1–4 do giảng viên cung cấp; không đính kèm trong repository public.
- [Bài công bố BRISC, Scientific Data](https://www.nature.com/articles/s41597-026-06753-y)
- [BRISC 2025 trên Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025)
