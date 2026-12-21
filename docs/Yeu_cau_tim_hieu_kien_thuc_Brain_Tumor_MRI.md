# Yêu cầu tìm hiểu kiến thức cho đồ án Brain Tumor MRI 2D

Tài liệu giao phần tìm hiểu cho hai thành viên theo [đề cương và phân công đã chốt](De_cuong_va_phan_cong_Brain_Tumor_MRI.md). Mỗi chủ đề cần có ba đầu ra: **giải thích bằng lời của mình, một ví dụ kiểm chứng và cách áp dụng vào đồ án**. Hai thành viên dùng cùng bộ ảnh mẫu để đối chiếu cách hiểu trước khi huấn luyện.

## 1. Kiến thức nền cả hai cần nắm

| Chủ đề | Hai thành viên cần trả lời được | Kiểm tra nhanh cùng nhau |
|---|---|---|
| **Bài toán và biểu diễn ảnh** | Một lát cắt MRI 2D được biểu diễn thế nào? Kích thước, mức xám, kiểu dữ liệu và số kênh ảnh có ý nghĩa gì? Nhãn cấp ảnh, mask cấp pixel và heatmap Grad-CAM dùng để trả lời câu hỏi nào? | Chọn một ca BRISC, chỉ ra ảnh gốc, nhãn ảnh, mask chuẩn nếu có và đầu ra dự kiến của hai nhánh. Nêu rõ kết quả của đồ án được đánh giá theo lát cắt. |
| **Chia tập và tránh rò rỉ dữ liệu** | Tập train, validation và test được dùng ở bước nào? Vì sao cùng một ảnh ở hai nhánh phải thuộc cùng tập? Tại sao cần gom ảnh liên quan và kiểm tra ảnh trùng? | Diễn giải quy tắc giữ test chính thức, tách validation từ train và chỉ augmentation trên train. Dùng vài dòng mẫu để chỉ ra cách phát hiện một lát cắt xuất hiện ở hai tập. |
| **Tiền xử lý và hình học** | Vì sao giữ tỉ lệ khi resize và cần đệm biên? Ảnh và mask dùng nội suy thế nào? Làm sao đưa mask dự đoán về đúng kích thước và vị trí trên ảnh gốc? | Cùng xem một overlay trước/sau resize, kiểm tra nhãn pixel và biên vùng u. Nêu rõ thứ tự thao tác khi huấn luyện và suy luận. |
| **Thiết kế đối chứng** | Baseline, so sánh phương pháp và ablation trả lời những câu hỏi gì? Biến nào cần giữ cố định? Chọn ngưỡng ở đâu? | Lấy một cặp cấu hình trong đề cương, viết giả thuyết, điều kiện cố định, yếu tố thay đổi, chỉ số chính và giới hạn của kết luận. |

**Tài liệu đọc chung:** PDF yêu cầu đồ án, slide Bài 1–4 và phần *Data Records* / *Methods* trong bài công bố BRISC. Các đường dẫn nằm ở cuối tài liệu.

## 2. Thành viên 1 · Dữ liệu, tiền xử lý, phân loại và demo

**Phần vấn đáp phụ trách:** 1.1, 1.2, 1.5, 2.1, 2.3, 2.4, 3.1 và 3.3. Khi trình bày kết quả phân đoạn hoặc bảng đối chứng chung, dùng ghi chú phương pháp và hình minh chứng do Thành viên 2 bàn giao.

| Chủ đề | Yêu cầu tìm hiểu | Minh chứng bàn giao |
|---|---|---|
| **BRISC và quản lý nhãn** | Đọc manifest, hiểu cách ghép ID ảnh giữa hai nhánh, ánh xạ bốn nhãn gốc sang hai nhãn, phân biệt ảnh thiếu mask và mask rỗng đã xác minh. Tìm hiểu checksum, ảnh gần trùng, chia theo nhóm khi có thông tin bệnh nhân/chuỗi và giới hạn khi thiếu metadata. | Mẫu bảng kê có ảnh từ bốn nhãn gốc, bảng số lượng dự kiến và một ví dụ quyết định khi phát hiện trùng giữa các tập. Giải thích cách kiểm tra hai nhánh dùng cùng split cho cùng một lát cắt. |
| **Tiền xử lý miền không gian** | Đọc Bài 2 và Bài 3 về độ phân giải, mức xám, resize, histogram toàn cục và chuẩn hóa. Giải thích tác động của đệm biên, phép nội suy và khả năng tăng nhiễu khi cân bằng histogram. Tìm hiểu khóa thứ tự xử lý và tham số giữa train, validation, test và demo. | Một chuỗi ảnh gốc → resize/đệm biên → cân bằng histogram, kèm histogram trước/sau và một nhận xét về vùng biên u. Bàn giao quy ước input/output và thứ tự bước cho Thành viên 2. |
| **CNN cơ bản và ResNet18** | Tìm hiểu convolution, kernel, padding, stride, pooling, feature map và lớp phân loại. Với ResNet18, giải thích kết nối residual, transfer learning, đóng băng hoặc tinh chỉnh backbone và cách xử lý ảnh mức xám khi backbone yêu cầu đầu vào ba kênh. Hiểu logits, điểm sau sigmoid hoặc softmax tùy thiết kế, hàm mất mát và ngưỡng phân loại. | Vẽ sơ đồ CNN và một residual block. Ghi dạng đầu vào/đầu ra, lý do chọn hai phương án, các cấu hình cần lưu và điều kiện để đo riêng tác động của tiền huấn luyện. |
| **Đánh giá phân loại và phân tích lỗi** | Tính Accuracy, Precision, Recall và F1 từ TP/FP/TN/FN. Xác định lớp dương là `Có u`. Hiểu cách chọn ngưỡng trên validation, tác động của mất cân bằng và cách đọc ca âm tính giả. Đọc kết quả Dice/IoU ở mức đủ để giải thích bảng đối chứng phân đoạn. | Một ma trận nhầm lẫn tính tay và một bảng đối chứng mẫu. Với mỗi ca lỗi, ghi nhãn chuẩn, dự đoán, điểm dự đoán, quan sát trên ảnh và giả thuyết cần kiểm tra. |
| **Suy luận và demo Streamlit** | Hiểu luồng tải ảnh JPG/PNG, kiểm tra đầu vào, nạp trọng số, áp dụng đúng pipeline, chuyển điểm dự đoán thành nhãn và ghép overlay ở hệ tọa độ gốc. Giải thích điểm dự đoán trên một ảnh và Accuracy trên tập test. | Sơ đồ luồng demo, phác thảo màn hình và bộ ca trình diễn gồm ca có u, không u và ca sai hoặc bất đồng. Kèm checklist đầu vào và kích thước đầu ra. |
| **Grad-CAM nếu khả thi** | Tìm hiểu cách gradient của lớp mục tiêu và feature map ở lớp tích chập tạo heatmap. Giải thích heatmap trên một dự đoán đúng và một dự đoán sai. | Sơ đồ các bước tạo heatmap và mẫu chú thích *Vùng ảnh ảnh hưởng đến dự đoán*. Nếu chưa có mô hình, dùng phác thảo hình để mô tả đầu ra cần tích hợp. |

**Câu hỏi tự kiểm**

1. Nếu hai ảnh khác tên nhưng trùng nội dung và nằm ở train/test, xử lý thế nào để giữ test chính thức?
2. Vì sao chọn CNN cơ bản và ResNet18? Thí nghiệm CNN–ResNet18 cho phép kết luận đến đâu về trọng số tiền huấn luyện?
3. Với lớp dương là `Có u`, ca âm tính giả xuất hiện ở ô nào của ma trận nhầm lẫn và tác động đến chỉ số nào?
4. Nếu demo dự đoán khác notebook trên cùng ảnh, kiểm tra phiên bản trọng số, kích thước, thứ tự kênh, chuẩn hóa và ngưỡng theo thứ tự nào?

## 3. Thành viên 2 · Phân đoạn, lọc miền tần số và thiết kế thực nghiệm

**Phần vấn đáp phụ trách:** 1.3, 1.4, 2.2, 2.5, 3.2, 3.4 và 3.5. Đọc ghi chú CNN–ResNet18 của Thành viên 1 để trình bày được nguyên lý mô hình và các biến thể tiền xử lý của cả hai nhánh.

| Chủ đề | Yêu cầu tìm hiểu | Minh chứng bàn giao |
|---|---|---|
| **Dữ liệu phân đoạn và căn chỉnh mask** | Đọc quy ước cặp ảnh–mask của BRISC. Hiểu nhãn foreground/background, phép kiểm tra kích thước và giá trị pixel, nội suy láng giềng gần nhất, augmentation hình học đồng bộ và phép đưa mask về ảnh gốc. | Một ca ghép đúng, sơ đồ biến đổi ảnh/mask và checklist xử lý ca sai kích thước, lệch vị trí hoặc thiếu annotation. |
| **Otsu và liên thông pixel** | Giải thích cách Otsu tìm ngưỡng dựa trên histogram, điều kiện chọn phía ngưỡng và ảnh hưởng của nền ảnh tới phân đoạn. Phân biệt liên thông 4 và 8. Hiểu cách ngưỡng diện tích ảnh hưởng đến các vùng dự đoán nhỏ. | Vẽ hai pixel nối chéo để minh họa 4/8 và lập chuỗi ảnh → mask Otsu → mask sau liên thông. Chỉ ra một tình huống mô bình thường bị tô nhầm hoặc vùng u nhỏ bị mất. |
| **U-Net 2D** | Tìm hiểu encoder, decoder, skip connection và cách đầu ra trở thành bản đồ xác suất theo pixel. Đọc về BCE, Dice loss hoặc cách kết hợp, mất cân bằng vùng u/nền và chọn ngưỡng trên validation. Phân biệt hàm mất mát tối ưu khi train với chỉ số nghiệm thu. | Sơ đồ kích thước tensor ở các tầng chính, mô tả từ logits đến mask, bảng so Otsu với U-Net theo đầu vào, nguyên lý, chi phí và lỗi thường gặp. |
| **Gaussian thông thấp miền tần số** | Đọc Bài 4 về DFT/DFT ngược, phổ biên độ, dịch phổ, nhân bộ lọc, tần số cắt và ảnh hưởng của đệm biên. Liên hệ giảm thành phần tần số cao với nhiễu và chi tiết biên u. Thống nhất với Thành viên 1 cách đưa cấu hình lọc vào pipeline dùng chung. | Bốn hình ảnh gốc, phổ, bộ lọc và ảnh sau lọc. Ghi tham số và giả thuyết về kết quả khi lọc mạnh. Soạn mô tả cấu hình đối chứng để dùng ở cả hai nhánh. |
| **Dice, IoU và ca rỗng** | Tính chỉ số theo phần giao và hợp của vùng dự đoán với vùng chuẩn. Chốt cách lấy trung bình, hệ tọa độ đo và quy tắc khi dự đoán hoặc mask chuẩn rỗng. Phân biệt ca không u đã xác minh với ảnh thiếu annotation. | Bài tính tay với vùng dự đoán 6 pixel, vùng chuẩn 5 pixel và phần giao 4 pixel. Kết quả cần tái lập là Dice `8/11` và IoU `4/7`. Viết quy tắc báo cáo riêng tỉ lệ tô nhầm trên ảnh không u. |
| **Thiết kế thí nghiệm và ghi chép khoa học** | Lập đối chứng Otsu–U-Net, tiền xử lý cơ bản–histogram–Gaussian và ablation liên thông. Ghi cấu hình, seed, tiêu chí chọn checkpoint, ngưỡng và phiên bản dữ liệu. Tìm hiểu cách trình bày bảng chấm điểm hai nhánh, chú thích hình và dẫn IEEE cho nguồn dữ liệu, kiến trúc, thuật toán. | Mẫu bảng kết quả có mã cấu hình, giả thuyết, điều kiện cố định, chỉ số và kết luận cần kiểm tra. Soạn mẫu chú thích hình, trích dẫn trong bài và mục tài liệu tham khảo cho BRISC và U-Net. |

**Câu hỏi tự kiểm**

1. Trong trường hợp nào Otsu có thể tô cả vùng mô bình thường? Kiểm tra mask chuẩn và ảnh gốc thế nào để nhận ra lỗi?
2. Vì sao cần đưa mask dự đoán và mask chuẩn về cùng hệ tọa độ khi tính Dice/IoU?
3. Khi bật lọc liên thông, chỉ số toàn tập tăng nhưng một số u nhỏ biến mất. Cần trình bày bổ sung minh chứng gì?
4. Nếu Gaussian làm ảnh nhìn mượt hơn nhưng Dice giảm, dựa vào ảnh, phổ và overlay nào để giải thích?

## 4. Thứ tự tìm hiểu và bàn giao chéo

| Mốc theo đề cương | Thành viên 1 bàn giao | Thành viên 2 bàn giao | Cách xác nhận chung |
|---|---|---|---|
| **Chạy bản cơ bản** | Cách chia BRISC, CNN và quy ước tiền xử lý. | Otsu, liên thông 8, cách chồng mask và tính Dice/IoU. | Chạy hai nhánh trên cùng một ca mẫu. |
| **So sánh và đánh giá** | ResNet18, cân bằng histogram, F1 và phân tích lỗi. | U-Net, Gaussian miền tần số, so sánh trước/sau lọc liên thông. | Chọn cấu hình trên validation rồi đánh giá test. |
| **Demo và nộp** | Luồng Streamlit và các ca minh họa. | Minh chứng mask/overlay, cách tái lập chỉ số và trích dẫn IEEE. | Trình bày một ca thành công và một ca thất bại, dẫn nguồn và nêu giới hạn. |

### Kết quả triển khai cần dùng khi ôn tập

Đối chiếu kiến thức với [README của baseline](../README.md), không trình bày số liệu validation như kết quả test. Nhánh classification đã chạy C1, CNN_hist, C2, C3 và C3_aug; lượt C3 có đánh giá test. Nhánh segmentation đã chạy S2, S4, S2_aug, S2_neg20 và S2_neg20_aug trên validation; chưa có đánh giá test phân đoạn. Với S2_neg20_aug, Dice/IoU validation lần lượt là 74,29%/64,84% ở ngưỡng 0,50 và lọc liên thông 8 dưới 16 pixel; cùng cấu hình có 18/766 mask rỗng và 150/213 lát không u bị tô vùng dương. Đây là kết quả ở cấp lát cắt, từ một seed, không phải hiệu năng lâm sàng hay đánh giá độc lập theo bệnh nhân.

**Mẫu một ghi chú kiến thức**
**Chủ đề** → **Nguồn và phần đã đọc** → **Nguyên lý bằng lời của mình** → **Ví dụ kiểm chứng** → **Quyết định hoặc ứng dụng trong đồ án** → **Điểm còn cần kiểm tra**.

## 5. Tài liệu đọc

- [Đề cương và bảng phân công](De_cuong_va_phan_cong_Brain_Tumor_MRI.md)
- Yêu cầu đồ án, phiếu điểm và slide Bài 1–4 do giảng viên cung cấp; không đính kèm trong repository public. Các slide được tham chiếu theo số trang ghi trong từng chủ đề.
- [BRISC · Bài công bố dữ liệu](https://www.nature.com/articles/s41597-026-06753-y), đọc phần xây dựng dataset, gán nhãn, cấu trúc tệp và giới hạn chia tập.
- [He và cộng sự · Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), đọc phần residual learning và bảng kiến trúc.
- [Ronneberger và cộng sự · U-Net](https://arxiv.org/abs/1505.04597), đọc hình kiến trúc và phần mô tả encoder/decoder.
- [Selvaraju và cộng sự · Grad-CAM](https://arxiv.org/abs/1610.02391), đọc nguyên lý tạo heatmap nếu nhánh Grad-CAM được triển khai.
