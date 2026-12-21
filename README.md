# Brain Tumor MRI 2D

Đồ án xử lý ảnh MRI não 2D gồm hai phần: phân loại ảnh và phân đoạn vùng u.

## Nội dung public của repository

Repository chứa mã nguồn, notebook, hướng dẫn và các báo cáo tổng hợp. Không phân phối bộ ảnh BRISC, split CSV dẫn xuất, checkpoint, ZIP kết quả, ảnh MRI/overlay hoặc báo cáo Word có thông tin cá nhân. Bản dataset README dùng trong đồ án không nêu license; hãy xác minh quyền sử dụng và tái phân phối với nguồn cung cấp trước khi tải BRISC từ [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025). Các output đã lưu trong notebook được xóa khỏi bản public; chạy lại notebook để tái tạo hình và bảng cục bộ.

## Vì sao chọn BRISC?

BRISC có hai loại nhãn để trả lời hai câu hỏi khác nhau trên một lát MRI. Nhãn của ảnh cho biết lát đó thuộc nhóm glioma, meningioma, pituitary hay không có u. Với lát có u, mask PNG đánh dấu vị trí u theo từng pixel. Trong đồ án, notebook 07 gộp ba loại u thành nhãn **Có u** để phân loại nhị phân. Notebook 08 dùng các cặp MRI–mask để học tô vùng u. [Fateh và cộng sự, bài công bố bộ dữ liệu BRISC, *Scientific Data*, 2026](https://doi.org/10.1038/s41597-026-06753-y)

Một ví dụ sử dụng BRISC là nghiên cứu của Zakavi và cộng sự. Họ huấn luyện Swin-Tiny trên một bộ MRI khác, sau đó giữ nguyên trọng số và đánh giá trên 6.000 lát BRISC với bốn nhãn gốc. Nhóm tác giả báo cáo Accuracy 97,55% trong phép đánh giá này. Khi trình bày đồ án, dùng nghiên cứu đó để minh họa cách kiểm tra mô hình trên dữ liệu bên ngoài. Để so các cấu hình C1–C3 của nhóm, dùng kết quả nhị phân đo trên cùng tập validation của đồ án. [Zakavi và cộng sự, mục 3.1 và Bảng 6, *Discover Applied Sciences*, 2026](https://doi.org/10.1007/s42452-026-08767-y)

**Giới hạn khi đánh giá.** Nhóm đã loại 104 ảnh train chính thức có pixel xám trùng ảnh test. Hai lát MRI gần giống nhau vẫn có thể mang hash khác nhau, chẳng hạn khi ảnh bị lật hoặc khi hai lát nằm cạnh nhau. Manifest BRISC thiếu mã bệnh nhân nên nhóm chỉ báo cáo kết quả ở cấp lát cắt. Trong thí nghiệm MedNeXt-B trên BRISC, Huang và cộng sự giữ cố định tập test và kích thước tập train. Khi đưa ảnh gần trùng test vào train bằng cách thay thế mẫu, Accuracy tăng trung bình 2,61 điểm phần trăm so với điều kiện đã sàng lọc. Mức chênh này thuộc về thí nghiệm đó. [Nghiên cứu của Huang và cộng sự](https://doi.org/10.3389/fmed.2026.1955863) · [Kiểm kê của đồ án](reports/kiem_tra_truoc_train.md)

## Cấu trúc thư mục

| Thư mục | Nội dung |
| --- | --- |
| `configs/` | Tệp cấu hình các thí nghiệm. |
| `data/raw/brisc2025/` | Vị trí đặt bộ BRISC tải về cục bộ; không có ảnh trong repository. |
| `data/processed/` | Vị trí cục bộ cho split CSV và dữ liệu dẫn xuất; không được commit. |
| `notebooks/` | Notebook khảo sát dữ liệu và trình bày kết quả. |
| `outputs/` | Mô hình, số liệu đánh giá và hình ảnh sinh ra sau mỗi lần chạy. |
| `src/brain_tumor/` | Mã nguồn xử lý ảnh, suy luận phân loại/phân đoạn và bài thực hành. |
| `tests/` | Kiểm thử dự án. |

[Đề cương và phân công đồ án](docs/De_cuong_va_phan_cong_Brain_Tumor_MRI.md) · [Yêu cầu kiến thức](docs/Yeu_cau_tim_hieu_kien_thuc_Brain_Tumor_MRI.md) · [Mẫu cấu trúc báo cáo](reports/Cau_truc_bao_cao_Brain_Tumor_MRI.docx)

## Huấn luyện trên Kaggle

Xem [bảng rà soát trước train](reports/kiem_tra_truoc_train.md). Split CSV được tạo cục bộ bằng [notebook tùy chọn về kiểm tra trùng và chia tập](notebooks/optional/kiem_tra_trung_va_tao_split.ipynb); dữ liệu và CSV không được đưa vào repository.

| Notebook độc lập | Hình nên mở trước khi train | Tiêu chí lưu checkpoint |
| --- | --- | --- |
| [07 · Phân loại Có u / Không có u](notebooks/07_kaggle_classification.ipynb) | Tỷ lệ hai lớp theo split, ảnh gốc → letterbox → tensor, lưới batch kèm nhãn | Macro-F1 cao nhất trên validation |
| [08 · Phân đoạn vùng u](notebooks/08_kaggle_segmentation.ipynb) | Overlay mask trên lát gốc và sau letterbox, đặc biệt với ca u nhỏ | Dice trung bình theo ảnh trên validation có mask chuẩn |
| [09 · Thử đổi độ sáng khi train C3](notebooks/09_kaggle_classification_augmentation.ipynb) | Cùng lát u màng não ở hệ số sáng 1,00 / 0,90 / 1,10 | Macro-F1 cao nhất trên validation |

Notebook 09 là lượt train riêng từ ResNet18 ImageNet. Dùng lại BRISC và CSV tạo bằng notebook tùy chọn. Để so với C3, gắn thêm ZIP của lượt C3 gốc hoặc thư mục kết quả đã giải nén, rồi điền đường dẫn vào `BASELINE`. So hai lượt cùng chế độ qua bảng số ca u màng não bỏ sót, số ảnh không u báo nhầm và macro-F1. Các ảnh tăng cường được tạo khi đọc batch train.

Import riêng notebook muốn chạy. Trong **Add Input**, gắn BRISC 2025 và một input chứa `data/processed/brisc_preprocessing_split.csv` đã tạo cục bộ; có thể để CSV và dữ liệu trong cùng input. Thư mục gốc của BRISC chứa `manifest.csv`, `classification_task/` và `segmentation_task/`. Các hàm dùng trên Kaggle nằm trong từng notebook.

Chạy từ đầu với `MODE = "smoke"` để xem ảnh, bảng và thử trọn một lượt ngắn. Sau khi kiểm tra hình và loss của batch đầu, chọn GPU ở **Settings → Accelerator**, chuyển sang `MODE = "train"` rồi chạy từ kernel mới. Chọn mô hình và các đối chứng bằng validation. Chỉ bật đánh giá test khi nhóm đã chốt phương pháp. Khi muốn giữ kết quả trên Mac, lưu phiên bản Kaggle có output và tải ZIP của lượt chạy từ thẻ **Output**. [Hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## Thực hành mục 1.2

Để **quan sát augmentation trước khi train**, mở [06b · Quan sát augmentation trên MRI](notebooks/06b_quan_sat_augmentation.ipynb) trên Mac sau khi cung cấp BRISC cục bộ. Notebook minh họa mức sáng, phóng to vùng u, mô phỏng tám lần đọc cùng một lát và so cách xoay ảnh–mask. Notebook 09 thực hiện thí nghiệm huấn luyện với phép đổi sáng.

Mở các notebook theo thứ tự dưới đây. Mỗi notebook có **Classification trước, Segmentation sau**. Notebook 01 đọc ảnh và ghép mask trực tiếp từ hai thư mục BRISC gốc. Các notebook 02–06 dùng danh sách chia tập có sẵn tại `data/processed/brisc_preprocessing_split.csv` và giữ cố định seed 42. Khi cần tái tạo danh sách này, mở [notebook tùy chọn về kiểm tra trùng và chia tập](notebooks/optional/kiem_tra_trung_va_tao_split.ipynb).

| Notebook | 1 · Classification | 2 · Segmentation |
| --- | --- | --- |
| [01 · Quan sát ảnh và ghép mask](notebooks/01_kiem_ke_va_chia_tap.ipynb) | Bảng số lượng và lưới ảnh từ bốn thư mục nhãn gốc. | Ghép theo tên trước phần đuôi, đếm cặp và xem ảnh, mask, overlay. |
| [02 · Khám phá và data mining](notebooks/02_kham_pha_va_data_mining.ipynb) | Lưới ảnh theo mặt phẳng, histogram đặc trưng, MAD/IQR, PCA và K-means. | Phân vị diện tích u và overlay mẫu u nhỏ, vừa, lớn theo loại. |
| [03 · Resize và chuẩn hóa](notebooks/03_resize_va_chuan_hoa.ipynb) | So kéo giãn, letterbox, mức padding theo nhãn và ví dụ chuẩn hóa. | Dice/IoU sau khi đổi kích thước mask và khôi phục tọa độ gốc. |
| [04 · Histogram và lọc không gian](notebooks/04_histogram_va_loc_khong_gian.ipynb) | So tương phản và bão hòa theo nhãn; đối chứng C2/C3. | So gradient quanh biên u và overlay của từng phép xử lý. |
| [05 · Gaussian miền tần số](notebooks/05_gaussian_mien_tan_so.ipynb) | So ảnh và năng lượng tần số cao giữa các lớp ở ba giá trị D₀. | Xem phổ, đáp ứng lọc, hai cách đệm và gradient quanh biên u. |
| [06 · Otsu và liên thông](notebooks/06_otsu_va_lien_thong.ipynb) | Quan sát vùng sáng Otsu trên ảnh Có u và Không có u. | So liên thông 4/8, lọc vùng, Dice/IoU và tỉ lệ dương tính giả. |

Mở bằng Jupyter hoặc VS Code với kernel Python có các gói bên dưới. Sau khi tải BRISC, đặt bộ dữ liệu ở `data/raw/brisc2025/`. Có thể bỏ OpenCV nếu chỉ chạy phần bắt buộc; notebook 04 hiện ghi chú khi kernel thiếu gói CLAHE.

```bash
python -m pip install ipykernel numpy pandas pillow scipy matplotlib scikit-learn opencv-python-headless
```

Khi nạp danh sách cho classification, lấy các dòng có `split` là `train`, `validation` hoặc `test`, dùng `target` với 1 là Có u. Khi nạp cho segmentation, lọc thêm `mask_path` có giá trị. Ảnh Không có u được đánh giá riêng theo tỉ lệ dự đoán mask dương. Dòng `excluded_overlap` lưu dấu vết các ảnh train trùng test. Notebook tùy chọn giữ test chính thức và nhóm ảnh có pixel giống nhau khi tách validation. Manifest thiếu mã bệnh nhân nên chia tập được mô tả ở cấp lát cắt.

Khi lấy minh chứng cho mục 1.2, dùng ảnh trước/sau và bảng đo của 03–05 để giải thích kỹ thuật, cùng overlay 06 để giải thích hợp đồng mask và hậu xử lý. Dùng 01–02 để giải thích tại sao nhóm chọn các bước đó. C1/C2/C3 và các biến thể classification đã được huấn luyện; C3 có kết quả test. Các so sánh U-Net và hậu xử lý hiện có dùng validation, chưa chấm test segmentation. Hình và chỉ số chi tiết theo từng lượt được tái tạo cục bộ.

### Kết quả lần chạy trên dữ liệu cục bộ

- **Chia tập.** Trong 5.000 ảnh train chính thức, 104 ảnh có pixel trùng test, gồm 97 meningioma và 7 pituitary. Sau lọc và chia lại, nhóm có 3.917 train, 979 validation và 1.000 test. Số cặp ảnh–mask tương ứng là 3.063, 766 và 860.
- **Data mining.** Trong mẫu 540 lát train, cạnh dài trung vị là 369 px ở nhóm Không có u và 512 px ở cả ba nhóm Có u. K-means tìm hai cụm có cạnh dài trung vị 369 px, trong đó ảnh Không có u chiếm 100% và 90%. PCA giữ khoảng 67,4% phương sai với hai trục đầu. Các kết quả này đặt ra giả thuyết rằng kích thước và dấu vết thu nhận có thể dự báo nhãn. Khi phân tích sai số mô hình, xem riêng các ca theo kích thước gốc và mặt phẳng.
- **Resize.** Trong 72 cặp validation, nhóm 26 vùng u chiếm dưới 1% diện tích ảnh có Dice khôi phục trung vị 0,938 ở 128×128 và 0,966 ở 256×256. Đo này giúp giải thích việc dùng 256×256 làm mốc.
- **Histogram và Gaussian.** Trong 45 cặp validation ở mỗi notebook, cân bằng toàn cục đưa tương phản p95–p05 trung vị từ 127 lên 169. Ở nhóm 16 vùng u dưới 1%, Gaussian miền tần số với D₀ = 0,08 làm gradient biên trung vị giảm từ 161,86 xuống 78,36. Đọc các số này cùng hình để thấy đánh đổi và thiết kế C2/C3, S2/S4.
- **Otsu và liên thông.** Trên 60 ảnh validation có mask, Dice trung bình giảm từ 0,0725 xuống 0,0438 khi chỉ giữ thành phần lớn nhất. Trong mẫu 30 ảnh Không có u, cả năm cấu hình đều sinh vùng dương trên mọi ảnh. Đây là các ca để phân tích giới hạn của ngưỡng mức xám.

## Demo Streamlit trên Mac

Chạy các lệnh từ thư mục `brain_tumor_baseline`.

```bash
python3 -m venv .venv-streamlit
source .venv-streamlit/bin/activate
python -m pip install -r requirements-streamlit.txt
python -m streamlit run app.py
```

Mở địa chỉ Local URL mà Streamlit in trong terminal. Chọn **Tải ảnh lên** để thử JPEG hoặc PNG. Nếu tự đặt ảnh mẫu vào `reports/figures/classification/`, app cũng hiện lựa chọn hai ảnh BRISC validation; các ảnh mẫu không được phân phối. App hiển thị ảnh gốc, ảnh letterbox, nhãn và điểm softmax Có u.

Checkpoint không được phân phối trong repository. Sau khi tải checkpoint từ phiên Kaggle hoặc huấn luyện lại, nhập đường dẫn ZIP hoặc `best.pt` trong thanh bên. App lấy cấu hình tiền xử lý từ checkpoint. Hai tab dùng chung lát MRI đã chọn. Đường dẫn mặc định trong mã chỉ tồn tại ở bản workspace đã có output cục bộ.

Tab **Phân đoạn** dùng cấu hình S2_neg20_aug (epoch 18) trong workspace đã huấn luyện. Với ngưỡng sigmoid 0,60 và lọc thành phần liên thông 8 hướng dưới 16 pixel trong vùng ảnh đã resize, cấu hình này đạt Dice 0,7429 và IoU 0,6491 trên validation. App hiển thị mask phủ lên MRI và cho tải mask PNG theo kích thước ảnh gốc. Nhập đường dẫn ZIP hoặc `best.pt` vào ô **Checkpoint phân đoạn**. Với đường dẫn khác mặc định, app dùng ngưỡng và diện tích tối thiểu ghi trong checkpoint.

Hình, bảng, checkpoint và kết quả theo từng lát được tạo cục bộ và không nằm trong repository public. Kết quả test C3 trong báo cáo thuộc lượt **C3_20261215T084627565036Z**. Hình demo dùng checkpoint **C3_20261215T082355991680Z**.

Trong **Bài học trên ảnh MRI → 5. Hình thái**, chọn phép co, giãn, mở, đóng hoặc đường bao trong. Chọn phần tử cấu trúc chữ thập hoặc vuông, kích thước 3, 5 hoặc 7 pixel trên lưới đầu vào U-Net. Ứng dụng so mask sau LT8 với mask đã biến đổi, tô cam phần thêm và xanh lam phần bỏ trên MRI gốc. Hai nút tải PNG lưu hai mask theo kích thước ảnh gốc. Phần này minh họa nội dung bài giảng hình thái, mục phần tử cấu trúc và các phép co, giãn, mở, đóng (trang PDF 18–19, 39, 45 và 77–78). Hiệu quả Dice/IoU của các phép hình thái cần được đánh giá riêng trên validation.

### Bài tập từ slide trên ảnh MRI

Mở tab **Bài học trên ảnh MRI**. Chọn một ảnh BRISC mẫu hoặc tải MRI một lần ở đầu trang. Mở từng mục theo thứ tự từ giới thiệu ảnh số, lấy mẫu và lượng tử hóa, miền không gian, miền tần số đến hình thái. Các phép trên ảnh đều lấy cùng MRI gốc làm đầu vào. Bài hình thái dùng mask U-Net hoặc mask nhị phân hóa từ cùng MRI để thực hành khi U-Net cho mask rỗng. Kết quả phân loại và phân đoạn nằm ở hai tab riêng.

Trong bài 1, chọn **Hàng y** và **Cột x**. Khung cam theo vị trí này sang bài 2 và 3. Dấu ngoặc vuông chỉ ô giữa. Thử chọn một vùng có cả phần sáng và tối để thấy rõ tác dụng của lọc. Bật **Xem mã Python** để đọc các hàm đang chạy trong bài 1 và 2.

- Bài 2 hiển thị các ma trận 5 × 5 trên lưới thực của từng ảnh. Cùng vị trí tương đối có thể ứng với diện tích khác nhau.
- Bài 3 cho công thức và giá trị tại tâm. Với Gaussian, ứng dụng chuẩn hóa trọng số trong cửa sổ 3 × 3 hoặc 5 × 5 được chọn. Bộ lọc trung vị sắp xếp pixel rồi lấy giá trị giữa.
- Bài 4 dùng một mốc riêng trên phổ. Dịch khung cam để xem quan hệ giữa biên độ vào, hệ số lọc và biên độ ra.
- Bài 5 hiện phần tử cấu trúc, từng bước co hoặc giãn và số pixel sau khi khôi phục kích thước.

| Nội dung slide | Minh họa trong app |
|---|---|
| Ảnh số, trang PDF 8–11 | Đổi kích thước lấy mẫu và số bit lượng tử hóa. Ba ảnh cho thấy riêng phần mất chi tiết không gian và phần giảm số mức xám. |
| Biến đổi mức xám, trang PDF 71–75 | Âm bản, logarit, gamma, kéo giãn tuyến tính từng phần và cân bằng histogram. Đọc ảnh trước/sau cùng biểu đồ số pixel theo mức xám. |
| Lọc không gian | Dùng ảnh MRI để so làm mịn trung bình, trung vị, Gaussian và làm nét Laplace, theo hướng khảo sát trong notebook 04. |
| Lọc miền tần số, trang PDF 78–79 | Quan sát dịch tâm DFT, đáp ứng bộ lọc, phổ sau lọc và ảnh khôi phục. Có Ideal, Butterworth và Gaussian thông thấp/thông cao, cùng Laplace miền tần số. |
| Hình thái, trang PDF 58–63 và 77–78 | Mở **Bài học trên ảnh MRI → 5. Hình thái** để đổi phần tử cấu trúc và so mask trước/sau. |

Các bài lọc tần số trong app minh họa tương tác từng ảnh. Phần xuất mini dataset theo lô trong yêu cầu bài tập trên slide là một đầu ra riêng.

## Đối chứng cải thiện U-Net trên BRISC

Notebook 08 giữ S2/S4 làm mốc. Để chạy đối chứng trên Kaggle, dùng `MODE="train"`, `EXPERIMENT="S2"` và `EVAL_TEST=False`. Bật từng thay đổi trong một lượt riêng.

- **S2_neg20** đặt `NEGATIVE_FRACTION=0.20` và `AUGMENT_TRAIN=False`. Khoảng 20% toàn tập train là các lát Không có u đã xác minh. BCE vẫn phạt vùng dự đoán dương trên ảnh nền. Soft Dice chỉ tính cho ảnh có u.
- **S2_aug** đặt `NEGATIVE_FRACTION=0.0` và `AUGMENT_TRAIN=True`. Train lật ngang ảnh, mask và vùng hợp lệ với xác suất 50%. Chỉ ảnh được đổi độ sáng theo hệ số từ 0,90 đến 1,10. Mục trước train minh họa ảnh và mask biến đổi đồng bộ.

So sánh các lượt bằng Dice/IoU trên cùng validation có mask, Dice theo loại u, số mask rỗng trên ảnh Có u và tỷ lệ tô vùng dương trên ảnh Không có u. Xem số liệu tóm tắt và quy tắc phân tích trong [reports/segmentation_validation](reports/segmentation_validation/); các bảng theo từng lát và overlay được tạo cục bộ, không đưa vào repository.

Để chạy lại phép quét ngưỡng trên Mac từ thư mục `brain_tumor_baseline/`, dùng môi trường có PyTorch, Pillow, NumPy, pandas, SciPy và Matplotlib.

```bash
python scripts/analyze_segmentation_validation.py outputs/segmentation/train/S2_20261216T040546837642Z.zip
```
