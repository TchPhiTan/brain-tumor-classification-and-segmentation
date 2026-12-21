"""Đối chiếu manifest, split và pixel của toàn bộ BRISC. Chỉ đọc dữ liệu."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from brain_tumor import preprocessing_lab as lab

LABELS = {"no_tumor": ("no", 0), "glioma": ("gl", 1),
          "meningioma": ("me", 1), "pituitary": ("pi", 1)}
ACTIVE = ("train", "validation", "test")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(raw):
    file = raw / "manifest.csv"
    require(sha256(file.read_bytes()).hexdigest() ==
            (raw / "manifest.csv.sha256").read_text().split()[0], "SHA-256 manifest.csv sai")
    manifest = pd.read_csv(file, keep_default_na=False)
    for col in ("relative_path", "linked_image"):
        manifest[col] = manifest[col].str.replace("\\", "/", regex=False)
    require(manifest.relative_path.is_unique, "Lặp đường dẫn trong manifest")
    paths = set(manifest.relative_path)
    on_disk = {p.relative_to(raw).as_posix()
               for folder in ("classification_task", "segmentation_task")
               for p in (raw / folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    require(on_disk == paths, f"Sai khác danh sách tệp: {sorted(on_disk ^ paths)[:5]}")
    def verify_file(r):
        rel = PurePosixPath(r.relative_path)
        require(not rel.is_absolute() and ".." not in rel.parts and rel.name == r.filename,
                f"Đường dẫn không hợp lệ: {rel}")
        payload = (raw / rel).read_bytes()
        require(len(payload) == r.file_size_bytes and sha256(payload).hexdigest() == r.sha256,
                f"Sai kích thước tệp hoặc SHA-256: {rel}")

    # Đọc đồng thời giới hạn số tệp đang mở, kể cả trên ổ đồng bộ theo yêu cầu.
    with ThreadPoolExecutor(max_workers=8) as reader:
        for _ in reader.map(verify_file, manifest.itertuples()):
            pass
    print(f"Đã đối chiếu danh sách tệp, số byte và SHA-256 của {len(manifest):,} tệp.")
    return manifest


def verify_index(manifest):
    split = lab.read_split(ROOT)
    classes = manifest[manifest.task.eq("classification")].set_index("relative_path")
    seg = manifest[manifest.task.eq("segmentation")]
    masks = seg[seg.is_mask].set_index("relative_path")
    images = seg[~seg.is_mask].set_index("relative_path")
    require(not classes.is_mask.any() and len(classes) + len(seg) == len(manifest),
            "Kiểu tệp hoặc task trong manifest không hợp lệ")
    require(split.image_path.is_unique and split.filename.is_unique and
            set(split.image_path) == set(classes.index), "Khóa ảnh giữa split và manifest sai")
    mask_paths = split.mask_path[split.mask_path.ne("")]
    require(mask_paths.is_unique and set(mask_paths) == set(masks.index),
            "Mask lặp, thất lạc hoặc không xuất hiện trong split")
    require(masks.linked_image.is_unique and set(masks.linked_image) == set(images.index),
            "Ghép cặp linked_image không 1–1")
    for r in split.itertuples():
        c = classes.loc[r.image_path]
        fields = ("filename", "tumor_label", "plane_code", "width", "height")
        require(all(c[k] == getattr(r, k) for k in fields) and c.split == r.official_split,
                f"Metadata phân loại sai: {r.filename}")
        code, target = LABELS[r.tumor_label]
        parts = PurePosixPath(r.image_path).parts
        tokens = Path(r.filename).stem.split("_")
        require(parts[:-1] == ("classification_task", c.split, r.tumor_label)
                and tokens[1] == c.split and tokens[3:] == [code, c.plane_code, "t1"]
                and c.tumor_code == code and target == r.target, f"Nhãn sai: {r.filename}")
        if r.mask_path:
            m = masks.loc[r.mask_path]
            s = images.loc[m.linked_image]
            require(c.sha256 == s.sha256 and c.filename == s.filename and
                    Path(m.filename).stem == Path(c.filename).stem and
                    all(m[k] == s[k] == c[k] for k in ("width", "height", "plane_code",
                                                       "tumor_label", "split")),
                    f"Mask, JPEG phân đoạn và JPEG phân loại không khớp: {r.filename}")
    print("SHA-256 split", sha256((ROOT / lab.SPLIT_FILE).read_bytes()).hexdigest())
    return split, classes.sha256


def scan_pixels(raw, split):
    records, histogram, modes = [], np.zeros(256, dtype=np.int64), Counter()
    for r in split.itertuples():
        with Image.open(raw / r.image_path) as source:
            modes[("MRI", source.mode)] += 1
            require(source.size == (r.width, r.height), f"Kích thước JPEG sai: {r.filename}")
            prefix = f"{source.width}x{source.height}:".encode()
            rgb_hash = sha256(prefix + source.convert("RGB").tobytes()).hexdigest()
            gray = np.asarray(source.convert("L"))
        gray_hash = sha256(prefix + gray.tobytes()).hexdigest()
        require(gray_hash == r.pixel_gray_sha256, f"Sai hash pixel xám: {r.filename}")
        canvas, geometry = lab.letterbox(gray)
        tensor = canvas.astype(np.float32) / 255
        require(canvas.shape == (256, 256) and tensor.dtype == np.float32 and
                0 <= tensor.min() <= tensor.max() <= 1, f"Sai ảnh đầu vào: {r.filename}")
        values = {"rgb_sha256": rgb_hash, "canvas_sha256": sha256(canvas.tobytes()).hexdigest()}
        if r.mask_path:
            with Image.open(raw / r.mask_path) as annotation:
                modes[("mask", annotation.mode)] += 1
                levels = np.asarray(annotation.convert("L"))
            counts = np.bincount(levels.ravel(), minlength=256)
            histogram += counts
            target = levels >= lab.MASK_THRESHOLD
            mapped, mask_geometry = lab.letterbox(target, mask=True)
            restored = lab.restore_mask(mapped, mask_geometry)
            require(mask_geometry == geometry and gray.shape == target.shape == restored.shape
                    and mapped.dtype == restored.dtype == np.bool_, f"Sai hình học: {r.mask_path}")
            values.update(mask_sha256=sha256(target.tobytes()).hexdigest(),
                          intermediate=int(counts[1:255].sum()),
                          foreground_px=int(target.sum()),
                          area=target.mean(), lost=bool(target.any() and not mapped.any()),
                          roundtrip_dice=lab.overlap(restored, target)[0])
        records.append(values)
    print("Mode khi mở tệp:", dict(modes))
    print(f"Mask mức xám 0 / 1–254 / 255 (px): {histogram[0]:,} / "
          f"{histogram[1:255].sum():,} / {histogram[255]:,}; "
          f"{np.count_nonzero(histogram)} mức xuất hiện")
    return pd.concat([split, pd.DataFrame(records)], axis=1)


def compare_hashes(table):
    train = table[table.official_split.eq("train")]
    test = table[table.official_split.eq("test")]
    require(set(table.split) == {*ACTIVE, "excluded_overlap"} and
            set(table.official_split) == {"train", "test"} and
            set(test.filename) == set(table.loc[table.split.eq("test"), "filename"]),
            "Danh sách test chính thức hoặc tên split sai")
    excluded = train.pixel_gray_sha256.isin(test.pixel_gray_sha256)
    require(excluded.equals(train.split.eq("excluded_overlap")), "Sai dòng excluded_overlap")
    print("Lát train chính thức bị loại theo lớp:", train[excluded].tumor_label.value_counts().to_dict())
    keys = ["file_sha256", "rgb_sha256", "pixel_gray_sha256", "canvas_sha256"]
    checks = {}
    for key in keys:
        per_split = {s: set(table.loc[table.split.eq(s), key]) for s in ACTIVE}
        overlap = {f"{a}/{b}": len(per_split[a] & per_split[b]) for a, b in combinations(ACTIVE, 2)}
        checks[key] = {"train gốc trùng test (ảnh)": int(train[key].isin(test[key]).sum()), **overlap}
        require(not any(overlap.values()), f"Giao hash giữa tập hoạt động: {key}, {overlap}")
    print(pd.DataFrame(checks).T.to_string())
    require(table.groupby("pixel_gray_sha256").tumor_label.nunique().max() == 1,
            "Cùng ảnh xám nhưng nhãn gốc mâu thuẫn")
    print("Trùng trong cùng tập (dòng vượt quá hash xám duy nhất):")
    print(table.groupby("split").pixel_gray_sha256.agg(lambda x: x.size - x.nunique()).to_string())


def summarize(table, raw):
    print(pd.crosstab(table.split, table.tumor_label).to_string())
    annotated = table.mask_path.ne("")
    groups = np.select([annotated, table.target.eq(0)],
                       ["có mask", "no_tumor theo nhãn"], "có u thiếu mask")
    summary = pd.crosstab(table.split, groups).reindex(
        columns=["có mask", "no_tumor theo nhãn", "có u thiếu mask"], fill_value=0)
    print(summary.to_string())
    pairs = table[annotated]
    print("Mask rỗng ≥128, u biến mất sau letterbox, mask chứa pixel trung gian:",
          int(pairs.foreground_px.eq(0).sum()), int(pairs.lost.sum()), int(pairs.intermediate.gt(0).sum()))
    print("Dice khôi phục do hình học, tại 256 × 256:")
    print(pairs.groupby(["split", pairs.area.lt(.01).rename("u dưới 1%")])
          .roundtrip_dice.agg(["size", "median", "min"]).round(5).to_string())
    train = table[table.split.eq("train")].copy()
    train["long_side"] = train[["width", "height"]].max(axis=1)
    train["non_square"] = train.width.ne(train.height)
    print("Kích thước ảnh train theo nhãn nhị phân:")
    print(train.groupby("target").agg(canh_dai_trung_vi_px=("long_side", "median"),
                                       anh_khong_vuong=("non_square", "sum")).to_string())
    # Cùng lát cắt có thể tương ứng với hai lần vẽ biên khác nhau.
    for name in (*ACTIVE, "tất cả (gồm excluded_overlap)"):
        selected = pairs if name.startswith("tất cả") else pairs[pairs.split.eq(name)]
        different = selected.groupby("pixel_gray_sha256").mask_sha256.nunique()
        scores = []
        for key in different[different.gt(1)].index:
            rows = selected[selected.pixel_gray_sha256.eq(key)].drop_duplicates("mask_sha256")
            for a, b in combinations(rows.mask_path, 2):
                with Image.open(raw / a) as source_a, Image.open(raw / b) as source_b:
                    mask_a = np.asarray(source_a.convert("L")) >= lab.MASK_THRESHOLD
                    mask_b = np.asarray(source_b.convert("L")) >= lab.MASK_THRESHOLD
                dice, _ = lab.overlap(mask_a, mask_b)
                scores.append((dice, Path(a).name, Path(b).name))
        print(f"{name}: {different.gt(1).sum()} nhóm ảnh xám có mask nhị phân khác nhau",
              f"· cặp khác nhau có Dice thấp nhất: {min(scores)}" if scores else "")
    require(not (pairs.target.eq(0) & pairs.foreground_px.gt(0)).any(),
            "Ảnh no_tumor có mask chứa pixel u")
    require(not (pairs.target.eq(1) & pairs.foreground_px.eq(0)).any(),
            "Ảnh có u nhưng mask chuẩn rỗng. Kiểm tra trước khi train phân đoạn.")


def draw_boundary_examples(table, raw, destination):
    """Hai ví dụ train cho báo cáo, tất cả tọa độ theo pixel MRI gốc."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    training = table[table.split.eq("train") & table.mask_path.ne("")].set_index("filename")
    names = ("brisc2025_train_01276_me_ax_t1.jpg", "brisc2025_train_01277_me_ax_t1.jpg")
    first, second = (training.loc[name] for name in names)
    require(first.pixel_gray_sha256 == second.pixel_gray_sha256, "Hai MRI minh họa khác pixel")

    def load(path, mask=False):
        with Image.open(raw / path) as im:
            gray = np.asarray(im.convert("L"))
        return gray >= lab.MASK_THRESHOLD if mask else gray

    tiny = training.loc[training.roundtrip_dice.idxmin()]
    tiny_mask = load(tiny.mask_path, mask=True)
    mapped, geometry = lab.letterbox(tiny_mask, mask=True)
    restored = lab.restore_mask(mapped, geometry)
    examples = [
        ("Hai annotation trên cùng MRI", f"Train · {names[0][:-4]} và {names[1][:-4]}",
         load(first.image_path), load(first.mask_path, True), load(second.mask_path, True),
         "PNG thứ nhất", "PNG thứ hai"),
        ("Khôi phục một vùng u nhỏ", f"Train · {tiny.name[:-4]} · "
         f"{tiny_mask.sum()} px gốc → {mapped.sum()} px tại 256² → {restored.sum()} px về gốc",
         load(tiny.image_path), tiny_mask, restored, "Mask gốc", "Mask khôi phục"),
    ]
    green, orange, blue = "#16774e", "#d55e00", "#0072b2"
    fig = plt.figure(figsize=(10.6, 7.4), layout="constrained")
    for panel, (title, detail, image, a, b, name_a, name_b) in zip(fig.subfigures(2, 1), examples):
        axes = panel.subplots(1, 3)
        panel.suptitle(f"{title}   ·   Dice {lab.overlap(a, b)[0]:.3f}\n{detail}", fontsize=12)
        ys, xs = np.nonzero(a | b)
        margin = max(4, round(0.18 * max(np.ptp(xs), np.ptp(ys))))
        x0, x1 = max(0, xs.min()-margin), min(image.shape[1], xs.max()+margin+1)
        y0, y1 = max(0, ys.min()-margin), min(image.shape[0], ys.max()+margin+1)
        roi = np.s_[y0:y1, x0:x1]
        for ax, pixels in zip(axes, [image, image[roi], image[roi]]):
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_axis_off()
        axes[0].add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0,
                                   fill=False, edgecolor="#f0cf43", linewidth=1.7))
        axes[0].set_title(f"MRI gốc · {image.shape[1]}×{image.shape[0]} px", fontsize=10)
        axes[1].set_title(f"Phóng to khung vàng · {x1-x0}×{y1-y0} px", fontsize=10)
        axes[1].contour(a[roi], levels=[.5], colors=[blue], linewidths=1.5)
        axes[1].contour(b[roi], levels=[.5], colors=[orange], linestyles="--", linewidths=1.5)
        handles = [Line2D([], [], color=blue, label=name_a),
                   Line2D([], [], color=orange, ls="--", label=name_b)]
        axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 0), ncol=2, fontsize=8)
        rgba = np.zeros((*image[roi].shape, 4))
        categories = [(a & b, green, "Chung"), (a & ~b, blue, f"Chỉ {name_a.lower()}"),
                      (b & ~a, orange, f"Chỉ {name_b.lower()}")]
        for mask, color, _ in categories:
            rgba[mask[roi]] = to_rgba(color, .88)
        axes[2].imshow(rgba, interpolation="nearest")
        axes[2].set_title("Phần giao và phần khác", fontsize=10)
        axes[2].legend(handles=[Patch(color=c, label=s) for _, c, s in categories],
                       loc="upper center", bbox_to_anchor=(.5, 0), ncol=3, fontsize=7)
    fig.savefig(destination, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", action="store_true", help="Lưu hình minh họa hai ca train vào reports/")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / lab.RAW,
                        help="Thư mục chứa manifest.csv và hai thư mục task của BRISC")
    args = parser.parse_args()
    raw = args.raw_dir
    manifest = inventory(raw)
    split, file_hash = verify_index(manifest)
    result = scan_pixels(raw, split)
    result["file_sha256"] = result.image_path.map(file_hash)
    compare_hashes(result)
    summarize(result, raw)
    if args.figure:
        draw_boundary_examples(result, raw, ROOT / "reports/bien_mask_tren_cung_lat.png")
