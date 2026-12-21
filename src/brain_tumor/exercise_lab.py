"""Các bài thực hành minh họa trên một lát MRI trong Streamlit."""
from inspect import getsource

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
import streamlit as st

from .classification_inference import read_gray
from .preprocessing_lab import letterbox


def display_uint8(pixels):
    return np.rint(np.clip(pixels, 0, 255)).astype(np.uint8)


def source_code(label, *functions):
    if st.checkbox("Xem mã Python · " + label):
        st.code("\n".join(getsource(f) for f in functions), language="python")


def image_info(pixels):
    height, width = pixels.shape
    return {
        "Rộng × cao": f"{width} × {height} px",
        "Số pixel": f"{pixels.size:,}",
        "Kiểu dữ liệu": f"{pixels.dtype} · 1 kênh xám",
        "Nhỏ nhất / lớn nhất": f"{pixels.min()} / {pixels.max()}",
        "Số mức xám xuất hiện": str(np.count_nonzero(np.bincount(pixels.ravel()))),
        "Trung bình / độ lệch chuẩn": f"{pixels.mean():.2f} / {pixels.std():.2f}",
        "Dung lượng ma trận": f"{pixels.nbytes:,} byte",
    }


def neighborhood(array, point, size=5):
    y, x = point
    r = size // 2
    h, w = array.shape
    tile = array[max(y-r, 0):y+r+1, max(x-r, 0):x+r+1]
    padding = ((max(r-y, 0), max(y+r+1-h, 0)), (max(r-x, 0), max(x+r+1-w, 0)))
    return np.pad(tile, padding, mode="symmetric")


def matrix(column, values, title):
    column.caption(title)
    rows = []
    for i, row in enumerate(values):
        cells = []
        for j, value in enumerate(row):
            s = f"{value:5.3f}" if values.dtype.kind == "f" else f"{int(value):3d}"
            cells.append(f"[{s}]" if i == j == len(values)//2 else f" {s} ")
        rows.append("".join(cells))
    column.code("\n".join(rows), language=None)


def picture(column, array, point, title, size=5):
    y, x = point
    photo = Image.fromarray(array).convert("RGB")
    r = size // 2
    draw = ImageDraw.Draw(photo)
    draw.rectangle((x-r-1, y-r-1, x+r+1, y+r+1), outline="#ff8c22")
    if max(photo.size) < 480:
        factor = 480 // max(photo.size)
        photo = photo.resize((photo.width * factor, photo.height * factor), Image.Resampling.NEAREST)
    column.image(photo, caption=title, width="stretch")


def matrix_at(column, array, point, size=5):
    y, x = point
    matrix(column, neighborhood(array, point, size), f"{size} × {size} · hàng {y}, cột {x}")


def introduction(pixels, filename):
    h, w = pixels.shape
    st.write(filename)
    left, right = st.columns(2)
    with right:
        st.table(pd.Series(image_info(pixels), name="Ảnh sau khi đọc về mức xám").to_frame())
        st.caption("Chọn tâm cho bài 1–3. Đếm từ 0 ở góc trên trái. Hàng tăng xuống dưới, cột tăng sang phải.")
        a, b = st.columns(2)
        y = a.number_input("Hàng y", 0, h-1, h//2)
        x = b.number_input("Cột x", 0, w-1, w//2)
    picture(left, pixels, (y, x), f"Khung cam · pixels[{y}, {x}] = {pixels[y,x]}")
    st.caption("0 là đen, 255 là trắng. Dấu [ ] đánh dấu tâm ma trận. Ở sát mép, các ô ngoài ảnh "
               "được phản chiếu qua biên. Khung cam chỉ dùng khi hiển thị.")
    source_code("Đọc ảnh và tính thông tin", read_gray, image_info)
    return y, x


def sample_levels(pixels, side, bits):
    canvas, (x, y, width, height, _, _) = letterbox(pixels, side)
    sampled = canvas[y:y + height, x:x + width]
    levels = 2 ** bits
    codes = np.rint(sampled.astype(float) * (levels - 1) / 255)
    quantized = np.rint(codes * 255 / (levels - 1)).astype(np.uint8)
    return sampled, quantized


def sampling_exercise(pixels, point):
    col_a, col_b = st.columns(2)
    side = col_a.select_slider("Cạnh dài sau lấy mẫu (px)", [32, 64, 128, 256], value=128)
    bits = col_b.select_slider("Độ sâu mức xám (bit)", [1, 2, 3, 4, 6, 8], value=4)
    sampled, quantized = sample_levels(pixels, side, bits)
    new_point = tuple(int((p + .5) * n / old) for p, n, old in zip(point, sampled.shape, pixels.shape))
    columns = st.columns(3)
    cases = [(pixels, point, "Gốc"), (sampled, new_point, "Lấy mẫu"),
             (quantized, new_point, f"Lượng tử hóa {bits} bit")]
    for col, (a, pos, title) in zip(columns, cases):
        picture(col, a, pos, f"{title} · {a.shape[1]} × {a.shape[0]} px")
    for col, (a, pos, _) in zip(columns, cases):
        matrix_at(col, a, pos)
    st.latex(r"L=2^b,\qquad q=\mathrm{round}\left(\frac{r(L-1)}{255}\right),\qquad s=\mathrm{round}\left(\frac{255q}{L-1}\right)")
    r = int(sampled[new_point])
    st.write(f"Tại tâm sau lấy mẫu, mức xám r = {r} chuyển thành mã q = {round(r*(2**bits-1)/255)} "
             f"trong {2**bits} mức, rồi hiển thị thành s = {quantized[new_point]} trên thang 0–255.")
    st.caption("Khung 5 × 5 bám theo cùng vị trí tương đối. Khi thu nhỏ bằng BOX, một ô mới có thể "
               "gộp nhiều pixel gốc. Khi phóng lớn dùng nội suy song tuyến tính. So hai ma trận cuối "
               "để xem riêng tác động của giảm số bit.")
    source_code("Lấy mẫu và lượng tử hóa", sample_levels, letterbox)


def intensity_exercise(pixels, point):
    method = st.selectbox("Biến đổi mức xám", [
        "Âm bản", "Logarit", "Gamma", "Tuyến tính từng phần", "Cân bằng histogram",
    ])
    gray = np.arange(256, dtype=float)
    if method == "Âm bản":
        lut = 255 - gray
        formula = "s=255-r"
    elif method == "Logarit":
        lut = 255 * np.log1p(gray) / np.log1p(255)
        formula = r"s=255\frac{\ln(1+r)}{\ln 256}"
    elif method == "Gamma":
        gamma = st.slider("Gamma", 0.2, 3.0, 0.7, 0.1)
        lut = 255 * (gray / 255) ** gamma
        formula = rf"s=255(r/255)^{{{gamma:g}}}"
    elif method == "Tuyến tính từng phần":
        low, high = st.slider("Khoảng mức xám được kéo giãn", 0, 255, (30, 200))
        if low < high:
            lut = np.interp(gray, [low, high], [0, 255])
            formula = rf"s=255\,\mathrm{{clip}}\left(\frac{{r-{low}}}{{{high}-{low}}},0,1\right)"
        else:
            lut = np.where(gray >= high, 255, 0)
            formula = rf"s=255\,\mathbf{{1}}_{{r\ge {high}}}"
    else:
        cdf = np.bincount(pixels.ravel(), minlength=256).cumsum()
        first = cdf[cdf > 0][0]
        lut = 255 * (cdf - first) / (pixels.size - first) if first < pixels.size else gray
        formula = r"s=255\frac{C(r)-C_{min}}{N-C_{min}}" if first < pixels.size else "s=r"
        st.caption("C(r) đếm các pixel có mức xám ≤ r trên toàn ảnh. C_min là số đếm tích lũy "
                   "dương đầu tiên, N là tổng số pixel. Ảnh một mức xám được giữ nguyên.")
    st.latex(formula)
    processed = display_uint8(lut)[pixels]
    before, after = st.columns(2)
    picture(before, pixels, point, "Trước biến đổi")
    picture(after, processed, point, method)
    matrix_at(before, pixels, point)
    matrix_at(after, processed, point)
    st.write(f"Ô giữa có đầu vào r = {pixels[point]}. Công thức cho {lut[pixels[point]]:.3f}, "
             f"làm tròn thành mức xám s = {processed[point]}.")
    counts = pd.DataFrame({
        "Ảnh gốc": np.bincount(pixels.ravel(), minlength=256),
        "Ảnh biến đổi": np.bincount(processed.ravel(), minlength=256),
    }).rename_axis("Mức xám")
    st.line_chart(counts, x_label="Mức xám", y_label="Số pixel")
    st.caption("Hai ảnh dùng cùng thang 0–255. Quan sát vùng nào sáng hơn và histogram dịch về đâu.")


def spatial_exercise(pixels, point):
    st.caption("Bắt đầu lại từ ảnh gốc. Mỗi ô đầu ra được tính từ các ô lân cận quanh nó.")
    method = st.selectbox("Bộ lọc không gian", ["Trung bình", "Trung vị", "Gaussian", "Làm nét Laplace"])
    size = 3 if method == "Làm nét Laplace" else st.selectbox("Cạnh cửa sổ (px)", [3, 5], index=1)
    patch = neighborhood(pixels, point, size)
    if method == "Trung vị":
        st.latex(r"s=\mathrm{median}(W)")
        result = ndimage.median_filter(pixels, size=size)
        ordered = np.sort(patch.ravel())
        summary = f"Sắp tăng dần {patch.size} số, lấy số thứ {patch.size//2+1} được {result[point]}."
    else:
        if method == "Trung bình":
            kernel = np.ones((size, size)) / size**2
            st.latex(r"K_{ij}=1/n^2")
        elif method == "Gaussian":
            sigma = st.slider("Độ rộng Gaussian σ (px)", 0.4, 2.0, 1.2, 0.1)
            axis = np.arange(size) - size//2
            weights = np.exp(-axis**2 / (2*sigma**2))
            kernel = np.outer(weights, weights) / weights.sum()**2
            st.latex(r"K_{ij}=\frac{1}{Z}e^{-(i^2+j^2)/(2\sigma^2)}")
            st.caption("i, j là khoảng cách theo hàng và cột tới tâm. Z chuẩn hóa tổng trọng số về 1.")
        else:
            kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
            st.latex(r"s=r-\nabla^2r")
        result = ndimage.correlate(pixels.astype(float), kernel, mode="reflect")
        st.latex(r"s=\sum_{i,j} W_{ij}K_{ij}")
        summary = (f"Nhân từng ô W với trọng số cùng vị trí trong K rồi cộng được {result[point]:.3f}. "
                   f"Cắt về 0–255 và làm tròn được {display_uint8(result[point])}.")
    output = display_uint8(result)
    a, b = st.columns(2)
    picture(a, pixels, point, "Ảnh gốc", size)
    picture(b, output, point, method, size)
    a, b, c = st.columns(3)
    matrix(a, patch, "1 · Cửa sổ gốc W")
    if method == "Trung vị":
        matrix(b, ordered.reshape(size, size), "2 · Đọc từ trái qua phải, từ trên xuống")
    else:
        matrix(b, kernel, "2 · Trọng số K, làm tròn khi hiển thị")
    matrix(c, neighborhood(output, point, size), "3 · Sau lọc")
    if method == "Trung bình":
        summary = f"Tổng {int(patch.sum())} chia cho {patch.size} ô được {result[point]:.3f}, làm tròn thành {output[point]}."
    if method == "Làm nét Laplace":
        center = int(patch[1, 1])
        neighbors = int(patch[0, 1]) + int(patch[1, 0]) + int(patch[1, 2]) + int(patch[2, 1])
        summary = f"5 × {center} − {neighbors} = {result[point]:.0f}. Sau khi giới hạn về 0–255 còn {output[point]}."
    st.write("Tính ô giữa. " + summary)
    st.caption("Muốn tính ô bên cạnh, dịch cửa sổ một pixel rồi lặp lại phép tính.")


def frequency_response(shape, family, mode, cutoff, order):
    dy = np.arange(shape[0]) - shape[0] // 2
    dx = np.arange(shape[1]) - shape[1] // 2
    radius2 = dy[:, None] ** 2 + dx[None, :] ** 2
    if family == "Laplace":
        fy = dy[:, None] / shape[0]
        fx = dx[None, :] / shape[1]
        return -4 * np.pi**2 * (fy**2 + fx**2)
    if family == "Ideal":
        response = (radius2 <= cutoff**2).astype(float)
    elif family == "Butterworth":
        response = 1 / (1 + (radius2 / cutoff**2) ** order)
    else:
        response = np.exp(-radius2 / (2 * cutoff**2))
    return 1 - response if mode == "Thông cao" else response


def frequency_exercise(pixels):
    col_a, col_b, col_c = st.columns(3)
    mode = col_a.radio("Mục đích", ["Thông thấp", "Thông cao"])
    families = ["Ideal", "Butterworth", "Gaussian"]
    if mode == "Thông cao":
        families.append("Laplace")
    family = col_b.selectbox("Họ bộ lọc", families)
    cutoff = col_c.selectbox("D₀ (ô tần số)", [10, 30, 60], index=1) if family != "Laplace" else None
    orders = [2, 4] if mode == "Thông thấp" else [1, 2]
    order = st.selectbox("Bậc Butterworth", orders) if family == "Butterworth" else 1

    canvas, (x, y, width, height, _, _) = letterbox(pixels, 256)
    tile = canvas[y:y + height, x:x + width].astype(float)
    spectrum = np.fft.fftshift(np.fft.fft2(tile))
    response = frequency_response(tile.shape, family, mode, cutoff, order)
    filtered = spectrum * response
    result = np.fft.ifft2(np.fft.ifftshift(filtered)).real
    st.latex(r"F=\mathrm{shift}(\mathrm{DFT}(f)),\qquad G=F\cdot H,\qquad g=\mathrm{IDFT}(\mathrm{unshift}(G))")
    st.caption("Tâm phổ là thành phần trung bình. Càng xa tâm, mức xám thay đổi càng nhanh. "
               "H nhân riêng vào từng hệ số F để tạo phổ G.")
    st.markdown("**Theo dõi một ô trên phổ**")
    vertical = height > width
    limit = max(height, width) // 2
    offset = st.slider("Khoảng cách từ tâm (ô tần số)", 0, limit, min(cutoff or 30, limit))
    pos = (height//2 - offset, width//2) if vertical else (height//2, width//2 - offset)
    st.caption("Khung cam đánh dấu cùng một ô trên hai phổ. Thay đổi khoảng cách để xem biên độ bên dưới.")
    a, b, c = st.columns(3)
    a.image(display_uint8(tile), caption="Ảnh trên vùng hợp lệ", width="stretch")
    log_before, log_after = np.log1p(np.abs(spectrum)), np.log1p(np.abs(filtered))
    scale = 255 / max(float(log_before.max()), float(log_after.max()), 1e-8)
    picture(b, display_uint8(log_before * scale), pos, "Phổ DFT đã dịch tâm")
    picture(c, display_uint8(log_after * scale), pos, f"Phổ sau lọc · {family}")
    d, e = st.columns(2)
    d.image(display_uint8(255 * response if family != "Laplace" else
                          255 * np.abs(response) / max(float(np.abs(response).max()), 1e-8)),
            caption="Đáp ứng bộ lọc · độ lớn với Laplace")
    preview = result if mode == "Thông thấp" else 127.5 + result
    e.image(display_uint8(preview), caption="Ảnh sau lọc" if mode == "Thông thấp" else
            "Thành phần chi tiết · xám giữa biểu thị 0")
    if mode == "Thông cao":
        st.image(display_uint8(tile - result if family == "Laplace" else tile + result),
                 caption="Minh họa làm nét từ thành phần chi tiết")
    st.caption("DFT thực hiện trên phần MRI sau resize, bỏ vùng đệm. Phổ trước và sau dùng chung thang log.")

    st.caption(f"Đi từ tâm {'lên trên' if vertical else 'sang trái'} đến hàng {pos[0]}, cột {pos[1]}. "
               "Các số dưới đây là biên độ thật trước khi lấy log để vẽ phổ.")
    a, b, c = st.columns(3)
    a.metric("Biên độ vào |F|", f"{abs(spectrum[pos]):,.3f}")
    b.metric("Hệ số H", f"{response[pos]:.5f}")
    c.metric("Biên độ ra |G|", f"{abs(filtered[pos]):,.3f}")
    st.caption("Thử khoảng cách 0 rồi tăng dần. H = 0 loại bỏ thành phần này, H = 1 giữ nguyên. "
               "Với Laplace, H âm đảo dấu hệ số và |H| có thể lớn hơn 1.")
    source_code("Tạo đáp ứng H", frequency_response)


def show_exercises(pixels, filename):
    st.caption(
        "Mỗi bài lấy cùng ảnh gốc đã chọn để so sánh. "
        "Phân loại và phân đoạn dùng tiền xử lý ghi trong checkpoint."
    )
    with st.expander("1. Giới thiệu · nhận ảnh và xem đầu vào", expanded=True):
        point = introduction(pixels, filename)
    with st.expander("2. Ảnh số · lấy mẫu và lượng tử hóa"):
        sampling_exercise(pixels, point)
    with st.expander("3. Miền không gian · mức xám, histogram và lọc"):
        st.markdown("**Biến đổi theo từng pixel**")
        intensity_exercise(pixels, point)
        st.markdown("**Lọc theo vùng lân cận**")
        spatial_exercise(pixels, point)
    with st.expander("4. Miền tần số · DFT, làm mịn và làm nét"):
        frequency_exercise(pixels)
