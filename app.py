"""Demo Streamlit cho đồ án MRI 2D."""
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from zipfile import BadZipFile

from PIL import Image, UnidentifiedImageError
import numpy as np
import streamlit as st

from src.brain_tumor import classification_inference, segmentation_inference
from src.brain_tumor.preprocessing_lab import letterbox, restore_mask
from src.brain_tumor.exercise_lab import matrix, show_exercises, source_code

ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSIFICATION = ROOT / "outputs/classification/train/C3_20261215T082355991680Z.zip"
DEFAULT_SEGMENTATION = ROOT / "outputs/segmentation/train/S2_neg20_aug_20261216T073600396927Z.zip"
DEFAULT_SEGMENTATION_THRESHOLD = 0.60
REPORT_FIGURES = ROOT / "reports/figures/classification"
CHECKPOINT_ERRORS = (OSError, ValueError, RuntimeError, KeyError, EOFError, BadZipFile, UnpicklingError)


@st.cache_resource
def cached_checkpoint(path, modified_ns, task):
    inference = classification_inference if task == "classification" else segmentation_inference
    return inference.load_checkpoint(path)


@st.cache_data(max_entries=8, show_spinner=False)
def segment_image(path, modified_ns, pixels, threshold):
    model, config, _ = cached_checkpoint(path, modified_ns, "segmentation")
    return segmentation_inference.predict_canvas(model, config, pixels, threshold)


def mask_png(mask):
    buffer = BytesIO()
    Image.fromarray(mask.astype("uint8") * 255).save(buffer, format="PNG")
    return buffer.getvalue()


def show_morphology(pixels, mask, canvas_mask, geometry, original_label):
    operations = {
        "Mở": ("opening", "Co rồi giãn. Quan sát các đốm hoặc nhánh mảnh bị xóa."),
        "Đóng": ("closing", "Giãn rồi co. Quan sát khe hẹp được nối hoặc lỗ nhỏ được lấp."),
        "Co": ("erosion", "Quan sát vùng dương thu nhỏ và các chi tiết mảnh biến mất."),
        "Giãn": ("dilation", "Quan sát vùng dương mở rộng quanh biên."),
        "Đường bao trong": ("boundary", "Lấy hiệu giữa mask và mask sau phép co."),
    }
    if not mask.any():
        st.info("Mask đang rỗng. Chọn ngưỡng mức xám khác hoặc thử ảnh mẫu Có u.")
        return
    choice, shape, size = st.columns(3)
    label = choice.selectbox("Phép hình thái", list(operations))
    kernel = shape.selectbox("Phần tử cấu trúc", ["Chữ thập", "Vuông"])
    width = size.selectbox("Kích thước kernel (px trên lưới mô hình)", [3, 5, 7])
    operation, explanation = operations[label]
    st.caption(explanation)
    structure, stages = segmentation_inference.morphology_steps(
        canvas_mask, geometry, operation, width, "cross" if kernel == "Chữ thập" else "square"
    )
    formulas = {
        "erosion": r"A\ominus B", "dilation": r"A\oplus B",
        "opening": r"(A\ominus B)\oplus B", "closing": r"(A\oplus B)\ominus B",
        "boundary": r"A\setminus(A\ominus B)",
    }
    left, right = st.columns([2, 3])
    matrix(left, structure, "Phần tử cấu trúc B · [1] là tâm")
    right.latex(formulas[operation])
    right.write("Đặt tâm B lên từng pixel của mask A. Chỉ xét các ô ghi 1. "
                "Phép co cần tất cả các ô đó nằm trên vùng trắng. "
                "Phép giãn chỉ cần ít nhất một ô chạm vùng trắng.")
    right.caption("Tính trên vùng ảnh hợp lệ của lưới 256 × 256. Ngoài biên coi là 0. "
                  "Ảnh và số pixel bên dưới được đưa về kích thước gốc.")
    changed = stages[-1][1]
    added, removed = changed & ~mask, mask & ~changed
    difference = np.repeat(pixels[..., None], 3, axis=2)
    difference[added] = (255, 137, 37)
    difference[removed] = (56, 180, 233)
    columns = st.columns(len(stages) + 2)
    columns[0].image(mask.astype("uint8") * 255, caption=f"{original_label} · {mask.sum():,} px")
    for index, (action, stage) in enumerate(stages, 1):
        columns[index].image(stage.astype("uint8") * 255,
                             caption=f"Bước {index} · {action} · {stage.sum():,} px")
    columns[-1].image(difference, caption="Cam thêm · Xanh lam bỏ")
    source_code("Các bước hình thái", segmentation_inference.morphology_steps)
    st.caption(f"Trên ảnh gốc · thêm {added.sum():,} px · bỏ {removed.sum():,} px")
    st.download_button("Tải mask sau hình thái", mask_png(changed),
                       "mask_hinh_thai.png", "image/png")


st.set_page_config(page_title="Phân tích MRI 2D", layout="wide")
st.title("Phân tích lát cắt MRI 2D")
st.caption("Demo đồ án Xử lý ảnh số · BRISC 2025")

with st.sidebar:
    classification_checkpoint = st.text_input("Checkpoint phân loại", str(DEFAULT_CLASSIFICATION))
    st.caption("ZIP train hoặc best.pt từ notebook 07 hoặc 09.")
    segmentation_checkpoint = st.text_input("Checkpoint phân đoạn", str(DEFAULT_SEGMENTATION))
    st.caption("ZIP train hoặc best.pt từ notebook 08.")

examples = {
    "Có u · glioma": REPORT_FIGURES / "demo_glioma.jpg",
    "Không có u": REPORT_FIGURES / "demo_no_tumor.jpg",
}
if all(path.is_file() for path in examples.values()):
    source = st.radio("Nguồn ảnh", ["Ảnh mẫu BRISC", "Tải ảnh lên"], horizontal=True)
    if source == "Ảnh mẫu BRISC":
        image_source = examples[st.selectbox("Chọn lát MRI", list(examples))]
    else:
        image_source = st.file_uploader("Chọn lát MRI", type=["jpg", "jpeg", "png"])
else:
    st.info("Ảnh mẫu BRISC không đi kèm repository. Tải ảnh MRI lên để bắt đầu.")
    image_source = st.file_uploader("Chọn lát MRI", type=["jpg", "jpeg", "png"])

if image_source is None:
    st.info("Tải một ảnh MRI JPG hoặc PNG để bắt đầu các bài thực hành.")
    st.stop()

try:
    pixels = classification_inference.read_gray(image_source)
except (OSError, UnidentifiedImageError, Image.DecompressionBombError, ValueError) as error:
    st.error(f"Không thể đọc ảnh. {error}")
    st.stop()

original_caption = f"MRI gốc · {pixels.shape[1]} × {pixels.shape[0]} px"
exercises, classification, segmentation = st.tabs(["Bài học trên ảnh MRI", "Phân loại", "Phân đoạn"])
segmentation_result = None

with classification:
    try:
        path = Path(classification_checkpoint.strip()).expanduser().resolve()
        model, config, epoch = cached_checkpoint(path, path.stat().st_mtime_ns, "classification")
        canvas, label, score = classification_inference.predict(model, config, pixels)
    except CHECKPOINT_ERRORS as error:
        st.error(f"Không thể chạy phân loại. {error}")
    else:
        original, prepared, result = st.columns(3)
        original.image(pixels, caption=original_caption)
        prepared.image(canvas, caption=f"Ảnh sau tiền xử lý · {canvas.shape[1]} × {canvas.shape[0]} px")
        result.metric("Nhãn dự đoán", label)
        result.metric("Điểm Có u", f"{score:.1%}")
        result.caption(f"{config['experiment']} · epoch {epoch} · {config['run_id']}")
        result.caption("Điểm softmax của mô hình trên lát ảnh này.")

with segmentation:
    try:
        path = Path(segmentation_checkpoint.strip()).expanduser().resolve()
        modified_ns = path.stat().st_mtime_ns
        _, config, epoch = cached_checkpoint(path, modified_ns, "segmentation")
        threshold = DEFAULT_SEGMENTATION_THRESHOLD if path == DEFAULT_SEGMENTATION else config["threshold"]
        canvas_mask, geometry = segment_image(path, modified_ns, pixels, threshold)
        mask = restore_mask(canvas_mask, geometry)
    except CHECKPOINT_ERRORS as error:
        st.error(f"Không thể chạy phân đoạn. {error}")
    else:
        mask_image = Image.fromarray(mask.astype("uint8") * 255)
        overlay = Image.composite(
            Image.new("RGB", mask_image.size, "#ff631f"),
            Image.fromarray(pixels).convert("RGB"),
            mask_image.point(lambda value: int(value * 0.55)),
        )
        original, combined, binary = st.columns(3)
        original.image(pixels, caption=original_caption)
        combined.image(overlay, caption="Mask phủ lên MRI")
        binary.image(mask_image, caption="Mask dự đoán")
        st.caption(
            f"{path.stem} · {config['experiment']} · epoch {epoch} · "
            f"ngưỡng {threshold:.2f} · LT8 ≥ {config['min_area']} px trên ảnh đầu vào"
        )
        if not mask.any():
            st.info("Mô hình trả về mask rỗng ở ngưỡng hiện tại.")
        st.download_button("Tải mask PNG", mask_png(mask), "mask_phan_doan.png", "image/png")
        segmentation_result = (mask, canvas_mask, geometry)

with exercises:
    show_exercises(pixels, image_source.name)
    with st.expander("5. Hình thái · hậu xử lý mask của ảnh này"):
        options = ["Nhị phân hóa theo mức xám"]
        if segmentation_result is not None and segmentation_result[0].any():
            options.insert(0, "Mask U-Net sau liên thông")
        mask_source = st.radio("Ảnh nhị phân đầu vào", options, horizontal=True)
        if mask_source == "Mask U-Net sau liên thông":
            show_morphology(pixels, *segmentation_result, mask_source)
        else:
            cutoff = st.slider("Ngưỡng mức xám cho bài tập", 1, 255, 128)
            canvas, geometry = letterbox(pixels)
            x, y, width, height, _, _ = geometry
            roi = np.s_[y:y + height, x:x + width]
            binary_mask = np.zeros_like(canvas, dtype=bool)
            binary_mask[roi] = canvas[roi] >= cutoff
            st.caption("Mask này biểu diễn các pixel vượt ngưỡng mức xám trong bài tập.")
            show_morphology(pixels, restore_mask(binary_mask, geometry), binary_mask, geometry,
                            "Mask nhị phân hóa từ ảnh gốc")
