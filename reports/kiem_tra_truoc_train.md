# BRISC 2025 · Rà soát trước khi train

**Giữ nguyên danh sách chia tập.** Hai bài toán dùng chung 3.917 lát train, 979 lát validation và 1.000 lát test chính thức. Classification dùng mọi lát trong ba tập. Segmentation có 4.689 cặp đang hoạt động. Thêm 1.207 ảnh mang nhãn `no_tumor` dành cho phép đo dương tính giả cấp ảnh. Đơn vị thống kê là lát MRI.

Phạm vi dựa trên yêu cầu môn học và [đề cương, mục 3–5](../docs/De_cuong_va_phan_cong_Brain_Tumor_MRI.md). Các con số kiểm kê dưới đây là kết quả rà soát cục bộ trên bản BRISC và split CSV của nhóm. Repository public không chứa dữ liệu ảnh, split CSV hoặc output theo từng mẫu; việc đọc ảnh test trong kiểm kê ban đầu chỉ phục vụ kiểm tra toàn vẹn, số lượng và rò rỉ.

| Tập | Không có u (0) | Có u (1) | Có mask chuẩn | Có u thiếu annotation | Tổng số ảnh | Tỷ lệ Có u |
|---|---:|---:|---:|---:|---:|---:|
| Train | 854 | 3.063 | 3.063 | 0 | 3.917 | 78,20% |
| Validation | 213 | 766 | 766 | 0 | 979 | 78,24% |
| Test | 140 | 860 | 860 | 0 | 1.000 | 86,00% |
| `excluded_overlap` (loại) | 0 | 104 | 104 | 0 | 104 | 100% |

## Vấn đề và quyết định

| Vấn đề | Bằng chứng | Đã xử lý thế nào | Chặn classification? | Chặn segmentation? |
|---|---|---|---|---|
| Đường dẫn manifest và hai bản JPEG của cùng lát | Manifest dùng dấu `\`; CSV dùng `/`. Có 6.000 JPEG phân loại, 4.793 JPEG phân đoạn và 4.793 PNG. | Chuẩn hóa dấu phân tách khi đọc manifest. Đối chiếu từng tệp với SHA-256 nguồn, kích thước, đường dẫn, stem, `linked_image`, lớp, mặt phẳng và split. JPEG phân loại của mỗi cặp có cùng SHA-256 với JPEG phân đoạn. | Không | Không |
| Mã viết tắt của ảnh Không có u trong README nguồn | README BRISC ghi `nt`. Cả 1.207 JPEG âm trong manifest dùng `no` trong tên tệp và `no_tumor` ở cột nhãn. | Dùng `target` từ split, kiểm chứng bằng `tumor_label` và thư mục. Lấy `no_tumor → 0`, `glioma/meningioma/pituitary → 1`. | Không, đã đối chiếu | Không, đã đối chiếu |
| Trùng train chính thức với test | 104 dòng train chính thức (97 meningioma, 7 pituitary) trùng 98 hash xám riêng biệt bên test. | CSV đã đánh dấu đúng 104 dòng `excluded_overlap`. Giữ test chính thức, bỏ các dòng đánh dấu khi tạo loader. | Không, đã loại | Không, đã loại |
| Giao hash sau chia | Ba giao train–validation, train–test và validation–test đều rỗng theo SHA-256 tệp JPEG, pixel RGB, pixel xám và pixel xám sau letterbox 256². | Kiểm tra toàn tập. Hash pixel gốc gồm cả kích thước, tương thích notebook optional. | Không | Không |
| Lặp trong cùng tập và khác biệt annotation | Train có 3.892 ảnh xám duy nhất trên 3.917 dòng, validation 972/979, test 992/1.000. Cùng hash xám luôn có cùng nhãn gốc. Có 14 nhóm ảnh giống hệt nhau nhưng đường biên mask nhị phân khác nhau (7 train, 2 validation, 5 test). | Giữ các cặp đúng tên theo manifest. Ghi nhận độ biến thiên annotation và việc lát lặp lại có trọng số lớn hơn trong trung bình theo dòng. | Không | Không, giới hạn của nhãn chuẩn |
| Giới hạn định danh | Manifest có chỉ số lát cắt, nhãn, mặt phẳng và kích thước. Thiếu patient ID. | Mô tả kết quả ở cấp lát. Hash xác định ảnh trùng tuyệt đối; mức độc lập theo bệnh nhân và ảnh gần trùng vẫn chưa xác định. | Không | Không |
| Thiên lệch kích thước và mất cân bằng nhãn | Trong train, cạnh dài trung vị là 369 px ở Không có u và 512 px ở Có u. Có 299/854 ảnh âm và 30/3.063 ảnh dương không vuông. | Giữ bảng theo lớp, xem Recall từng lớp, macro-F1, ca FN/FP và bảng lỗi theo đặc điểm ảnh. Baseline luôn đoán Có u đạt Accuracy đúng bằng tỷ lệ Có u trên tập đánh giá. | Không | Không |
| Thiếu `mask_path` và mask rỗng | 1.207 ảnh âm có nhãn đến từ thư mục `no_tumor`, tất cả đều thiếu PNG. Mỗi dòng có u có một mask cùng stem. | Giữ ảnh âm cho classification. Fit U-Net trên cặp có annotation. Báo riêng tỷ lệ ảnh đã xác minh âm có dự đoán dương. Nếu dữ liệu mới thiếu annotation ở ca dương, loại khỏi loss và Dice có giám sát, đếm riêng. | Không | Không |
| Pixel mask gốc có nhiều mức xám | Trong 4.793 PNG có 21 mức xám và 4.171.563 pixel ở khoảng 1–254. Cả 4.793 mask đều còn vùng dương sau ngưỡng ≥128 và sau letterbox 256². | Nhị phân hóa nhất quán trước resize. Dừng kiểm tra annotation nếu gặp ca mang nhãn Có u nhưng mask sau ngưỡng rỗng. | Không | Không, đã kiểm tra |
| Hợp đồng hình học | Notebook 03 và `preprocessing_lab.py` dùng PIL `L`, hộp 256×256, BOX khi thu nhỏ, BILINEAR khi phóng to, NEAREST cho nhãn. | Ảnh xám `float32 / 255` là cấu hình cơ bản; z-score theo ảnh là minh họa riêng. Lưu trái, trên, kích thước vùng đã resize và kích thước gốc; bỏ padding trước khi đưa mask về gốc bằng NEAREST. | Không | Không |
| Kết quả baseline Otsu thấp | Kết quả đã lưu ở 06, mục 2, trên 60 ca validation có mask cho Dice trung bình 0,0725 (Otsu) và 0,0438 (chỉ giữ thành phần lớn nhất). Cả 5 cấu hình sinh vùng dương trên 30/30 lát âm trong mẫu. | Giữ số liệu như minh chứng về ngưỡng mức xám trên mẫu cũ. Trong 08, chạy cả Otsu và U-Net trên cùng danh sách, cùng kích thước gốc để so sánh. | Không | Không |
| Khác biệt giữa yêu cầu các đối chứng | Đề cương mục 5.1 đặt C1 = CNN, C2 = ResNet18, C3 = ResNet18 + histogram. Yêu cầu notebook thêm CNN + histogram. | Gọi cấu hình CNN + histogram là đối chứng bổ sung. Khi xét tác động histogram, so các lượt có cùng kiến trúc và cùng validation. S2/S4 khác nhau ở Gaussian miền tần số tại đầu vào; liên thông đo trên cùng dự đoán. | Không | Không |

### Giá trị và hình học của mask

Mask nguồn là PNG. Quy ước dự án lấy `PIL.convert("L") >= 128`, đưa mask đã nhị phân hóa qua NEAREST, lưu kết quả nhãn 0/1. `preprocessing_lab.overlap` cho Dice/IoU bằng 0 khi chỉ một phía rỗng và trả NaN khi cả hai rỗng. Không đưa lát `no_tumor` thiếu PNG vào trung bình Dice/IoU. Tỷ lệ dương tính giả cấp ảnh lấy số lát âm có ít nhất một pixel dự đoán dương sau khôi phục chia số lát âm được đánh giá.

Lát train `brisc2025_train_02221_me_sa_t1.jpg` minh họa giới hạn của resize. Vùng chuẩn chiếm 23 pixel ở 512×512, còn 6 pixel ở 256×256 và thành 24 pixel khi về gốc. Đường biên thay đổi đủ để Dice giữa hai mask gốc/khôi phục chỉ còn 0,51064. Đây là phép đo hình học trước khi mô hình nhìn thấy ảnh.

Hình đối chiếu annotation trên cùng lát (không phân phối trong repository vì chứa ảnh MRI) cho thấy hai mask gốc có đường biên khác nhau quanh vùng u 23 pixel. Đây là ví dụ về giới hạn của nhãn chuẩn và phép resize.

Ở hàng trên, hai PNG của cùng một MRI train khác nhau rõ nhất ở rìa trái. Hàng dưới phóng to vùng u 23 pixel. Hai mask có diện tích gần bằng nhau nhưng chỉ một phần pixel trùng vị trí. Khung vàng chỉ vùng được phóng to.

## Những hình đã có thể dùng khi vấn đáp

| Câu hỏi | Notebook và tên mục | Cần đọc gì trên hình hoặc bảng? |
|---|---|---|
| Nhãn gốc tới từ đâu? Mask đặt ở đâu? | [01 · Quan sát ảnh MRI và ghép mask](../notebooks/01_kiem_ke_va_chia_tap.ipynb), “1 · Classification — Có u / Không có u” và “Quan sát ảnh gốc, mask và overlay” | Đọc tên bốn thư mục trên đầu cột. Đối chiếu từng hàng MRI–PNG–overlay với vùng tương ứng trên ảnh gốc. |
| Có tín hiệu phụ theo kích thước, mặt phẳng và diện tích u? | [02 · Khám phá ảnh MRI và khai phá đặc trưng](../notebooks/02_kham_pha_va_data_mining.ipynb), “1.2. Ảnh mẫu trông như thế nào?”, “Thành phần của từng cụm”, “3.2. Xem vùng u trên ảnh gốc” | Lưới ảnh, tỉ lệ ảnh, cạnh dài trung vị và u nhỏ được sinh cục bộ khi chạy notebook; ảnh không phân phối trong repository. |
| Vì sao chọn letterbox 256²? | [03 · Resize, nội suy, padding và chuẩn hóa](../notebooks/03_resize_va_chuan_hoa.ipynb), “Chuẩn hóa và hợp đồng đưa vào mô hình” và “2 · Segmentation — Vùng u theo pixel” | Đối chiếu hình kéo giãn với hình giữ tỉ lệ và mask khôi phục. Trong 26/72 ca validation có u dưới 1% trong mẫu cũ, Dice khôi phục trung vị tăng từ 0,9378 (128²) lên 0,9661 (256²). |
| Histogram làm thay đổi phần nào của ảnh? | [04 · Tương phản và lọc miền không gian](../notebooks/04_histogram_va_loc_khong_gian.ipynb), “Đối chứng C2/C3” và “2 · Segmentation — Vùng u theo pixel” | Đọc p95−p05 và vùng bão hòa, so histogram trong vùng ảnh hợp lệ trên cùng ca. |
| Gaussian có thể làm mất chi tiết gì? | [05 · Lọc Gaussian miền tần số](../notebooks/05_gaussian_mien_tan_so.ipynb), “2 · Segmentation — Vùng u theo pixel” và “Nối với S2/S4” | Cùng một MRI, đối chiếu phổ, bộ lọc và gradient tại biên u nhỏ. |
| Vùng sáng có trùng vùng u? | [06 · Otsu, liên thông 4/8 và phân tích u nhỏ](../notebooks/06_otsu_va_lien_thong.ipynb), “2 · Segmentation — Vùng u theo pixel” và “Nối với U-Net và demo” | Xem ca đổi Dice nhiều nhất khi chỉ giữ thành phần lớn nhất. Kiểm tra mô ngoài vùng u cũng có mức xám cao. |
| Quy tắc tạo lại split và ngưỡng mask bắt nguồn từ đâu? | [Optional · Kiểm tra trùng ảnh và tái tạo split BRISC](../notebooks/optional/kiem_tra_trung_va_tao_split.ipynb), “Kiểm tra rò rỉ và khóa split” và “Kiểm tra pixel mask và chọn quy ước nhị phân hóa” | `StratifiedGroupKFold` 5 fold, seed 42, phân tầng theo loại u gốc, nhóm theo hash xám. Xem khác nhau giữa overlay >0 và ≥128. Cell cuối của notebook này ghi lại CSV. |

## Chạy lại kiểm kê trên Mac

Từ thư mục `brain_tumor_baseline/`, dùng Python có NumPy, pandas và Pillow. Lệnh duyệt các tệp gốc và in bảng ra terminal.

```bash
.venv/bin/python scripts/audit_pretrain.py
# Thêm --figure để xuất lại hình hai ca train (cần Matplotlib).
```

Trên Mac, từng tệp trong 15.586 mục của manifest đã được đọc và đối chiếu SHA-256. Một số PNG ban đầu ở trạng thái chỉ lưu trên đám mây. Bản BRISC công khai được tải riêng vào thư mục tạm để chạy đối chiếu độc lập, giữ nguyên dữ liệu và CSV trong dự án. Hai manifest CSV/JSON trong repo đều khớp digest nguồn.

SHA-256 của split CSV cục bộ đã kiểm tra là `1159b82dbaa3f054391a27ea909015a0e376a75fa93453f704b430b6844cabd4`. SHA-256 của `manifest.csv` cục bộ là `4eaa0c3b88ce1fd246d90382c1dcd1010cc126fff1bd3a4a415159661ca8b605`, khớp digest nguồn. Các tệp dữ liệu và CSV không được phân phối trong repository. [Mã kiểm kê](../scripts/audit_pretrain.py) và [hàm tiền xử lý](../src/brain_tumor/preprocessing_lab.py) được giữ lại để tái lập kiểm tra sau khi tải dữ liệu.

## Chạy thử hai notebook

| Task | Cấu hình đã chạy trên CPU, một epoch mỗi lượt | Mẫu cho mỗi lượt | Nội dung đã kiểm chứng |
|---|---|---|---|
| Classification | C1, CNN_hist, C2, C3 | 32 ảnh train và 16 ảnh validation | Forward/backward, nạp lại checkpoint, bảng dự đoán, macro-F1, baseline luôn đoán Có u, PNG và ZIP. C2/C3 dùng trọng số torchvision ResNet18 IMAGENET1K_V1. |
| Segmentation | S2, S4 | 6 cặp train, 6 cặp validation và 2 ảnh validation có nhãn Không có u | Forward/backward, nạp lại checkpoint, Otsu và U-Net trên cùng lát, so trước/sau liên thông 8 trong vùng ảnh hợp lệ, so Gaussian, kiểm tra kích thước và giá trị mask PNG suy luận. |

Cả hai notebook đã được kiểm tra bằng các lượt smoke test và có các lượt huấn luyện đầy đủ. Output nhúng được xóa khỏi bản public để tránh phân phối ảnh MRI. Checkpoint, bảng dự đoán và ảnh overlay của các lượt chạy được giữ cục bộ; không có ZIP kết quả nào được đưa vào repository.

Các bảng tổng hợp trong tài liệu này mô tả kết quả validation đã chạy. Tệp theo từng lát, checkpoint và hình so sánh được tạo cục bộ từ các notebook; không đính kèm trong repository public.
