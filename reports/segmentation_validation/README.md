# Phân tích checkpoint S2 trên validation

Các bảng theo từng lát và overlay được tạo cục bộ, không đính kèm trong repository public. Các số tóm tắt dưới đây được giữ lại để mô tả kết quả đã chạy; chúng không thay thế việc tái lập trên dữ liệu và checkpoint tương ứng.

Checkpoint `S2_20261216T040546837642Z`, epoch 20. Đã chạy lại suy luận trên 766 lát có mask chuẩn và 213 lát Không có u của đúng split đã train. Không chấm test.

- `S2_overlay_validation.png` minh họa 10 lát glioma và 2 lát Không có u. Xanh lá là phần khớp mask, cam là tô thừa và xanh lam là bỏ sót. Ví dụ có cả ca không ra vùng u, ca tô vùng khác và ca tìm đúng nhưng tô thừa.
- `S2_errors_by_tumor.csv` đếm lỗi ở ngưỡng 0,50 trước liên thông. Trong 229 lát glioma, 20 lát không sinh mask, 24 lát sinh mask ở vùng không giao mask chuẩn và 109 lát có Dice dưới 0,50.
- `S2_thresholds.csv` tổng hợp từng ngưỡng sigmoid và diện tích tối thiểu của vùng liên thông 8. Diện tích lọc tính trên canvas 256 × 256. Cột `negative_fp_ge_1pct` đếm số lát Không có u có tổng vùng tô nhầm từ 1% diện tích ảnh gốc.
- `S2_predictions_thresholds.csv` lưu kết quả theo lát và cấu hình.

Ở ngưỡng 0,30 và diện tích tối thiểu 16 pixel, Dice đạt 73,07%, có 30 mask rỗng trên lát Có u và 125/213 lát Không có u bị tô nhầm. Mốc 0,50 và 16 pixel đạt Dice 72,84%, 36 mask rỗng và 120/213 lát tô nhầm. Tăng diện tích lên 64 pixel ở ngưỡng 0,50 làm số lát Không có u tô nhầm giảm còn 95/213, nhưng tăng số mask rỗng lên 56. Số lát Không có u bị tô nhầm ít nhất 1% diện tích chỉ giảm từ 32 xuống 30. Giữ 0,50 và 16 pixel làm cấu hình tham chiếu cho các lượt train đối chứng tiếp theo.

## So sánh bốn lượt chính thức trên cùng validation

`seg_so_sanh_4_luot.csv` và `seg_so_sanh_4_luot_theo_loai_u.csv` tổng hợp S2, S4, S2_neg20 và S2_aug. Bảng `S2_aug_doi_chieu_tung_lat.csv` ghép kết quả S2 và S2_aug theo cùng ảnh và cùng cách hậu xử lý. Cả bốn lượt dùng chung 766 lát có mask và 213 lát Không có u.

Tại ngưỡng 0,50 với liên thông 16 pixel, S2_aug có Dice cao nhất (74,16%), Dice glioma 54,40% và 18 lát Có u ra mask rỗng. Tuy nhiên, 151/213 lát Không có u bị tô nhầm, trong đó 75 lát có vùng tô nhầm ít nhất 1% ảnh. S2 ở cùng ngưỡng có 120/213 lát bị tô nhầm, trong đó 32 lát đạt mốc 1%.

`S2_aug_thresholds.csv` và `S2_neg20_thresholds.csv` chấm lại hai checkpoint trên validation với ngưỡng 0,50–0,90, giữ liên thông 16 pixel. Mỗi bảng có một dòng đối chiếu 0,50 trước liên thông để kiểm tra khớp kết quả ZIP gốc.

## S2_neg20_aug — augmentation và 20% lát không có u

Checkpoint `S2_neg20_aug_20261216T073600396927Z`, epoch 18/20, được chọn theo Dice validation trước hậu xử lý. Dice tăng từ 39,00% ở epoch 1 lên 74,23% ở epoch 18, rồi về 72,98% ở epoch 20 dù train loss vẫn giảm. Cả năm lượt có cùng split và cùng danh sách 979 lát validation. Dice/IoU là trung bình trên 766 lát có mask. Dương tính giả được đếm trên 213 lát không có u. Đây là kết quả ở cấp lát cắt, với một seed huấn luyện.

| Lượt | Dice | IoU | Mask rỗng / 766 | Dice bằng 0 / 766 | Dương tính giả / 213 | Tô nhầm ≥1% / 213 |
|---|---:|---:|---:|---:|---:|---:|
| S2 | 72,84% | 64,16% | 36 | 58 | 120 | 32 |
| S2_aug | 74,16% | 64,50% | 18 | 37 | 151 | 75 |
| S2_neg20 | 73,15% | 63,25% | 14 | 28 | 144 | 37 |
| **S2_neg20_aug** | **74,29%** | **64,84%** | **18** | **39** | **150** | **24** |
| S4 | 68,52% | 58,61% | 39 | 67 | 140 | 39 |

Tất cả các dòng dùng ngưỡng sigmoid 0,50 và bỏ vùng liên thông 8 dưới 16 pixel trên ảnh 256 × 256. `seg_so_sanh_5_luot.csv` và `seg_so_sanh_5_luot_theo_loai_u.csv` lưu cả kết quả trước và sau lọc.

So với S2_aug, bản kết hợp tăng 0,13 điểm phần trăm Dice. Trên cùng 766 lát, 370 lát tăng Dice, 372 lát giảm và 24 lát bằng nhau. Số lát không có u bị tô nhầm từ 1% diện tích ảnh gốc giảm từ 75 xuống 24, còn số lát có bất kỳ vùng tô nhầm nào chỉ giảm từ 151 xuống 150. So với S2 gốc, bản kết hợp tăng 1,44 điểm phần trăm Dice nhưng tô nhầm trên thêm 30 lát không có u.

Dice của glioma là 51,50% (229 lát), meningioma 86,68% (247 lát) và pituitary 81,73% (290 lát). So với S2_aug, Dice glioma giảm 2,90 điểm phần trăm, meningioma tăng 0,15 và pituitary tăng 2,51. Glioma chiếm 36/39 lát Dice bằng 0, gồm 15 mask rỗng và 21 mask dự đoán không giao với mask chuẩn. Lọc LT8 trên bản kết hợp loại được 18 dương tính giả trên lát không có u và làm thêm 3 lát có u ra mask rỗng.

### Quét ngưỡng cho S2_neg20_aug

| Ngưỡng sigmoid | Dice | Dice glioma | Mask rỗng / 766 | Dương tính giả / 213 | Tô nhầm ≥1% / 213 |
|---|---:|---:|---:|---:|---:|
| 0,50 | 74,29% | 51,50% | 18 | 150 | 24 |
| 0,60 | 74,29% | 51,34% | 19 | 147 | 21 |
| 0,70 | 74,22% | 51,08% | 20 | 140 | 20 |
| 0,80 | 74,14% | 50,70% | 21 | 135 | 20 |
| 0,90 | 73,64% | 49,28% | 25 | 125 | 15 |

Tất cả các ngưỡng trong bảng giữ mức lọc 16 pixel. Mốc 0,80 giảm 15 lát dương tính giả so với 0,50, đổi lại thêm 3 mask rỗng và giảm 0,15 điểm phần trăm Dice chung. Mốc 0,90 tiếp tục giảm dương tính giả nhưng Dice glioma giảm 2,22 điểm phần trăm so với 0,50. Việc chạy lại xác nhận Dice theo lát ở ngưỡng 0,50 trước lọc khớp với ZIP trong dung sai của script. Các số trên dùng validation để so sánh, chưa có điểm test cho cấu hình này.

Các bảng quét ngưỡng, dự đoán từng lát và overlay của lượt này chỉ được lưu cục bộ vì CSV/ảnh có thông tin theo mẫu MRI; chúng không được phân phối trong repository public. Có thể tái tạo kết quả bằng notebook 08 và script phân tích validation sau khi tải BRISC và checkpoint tương ứng.
