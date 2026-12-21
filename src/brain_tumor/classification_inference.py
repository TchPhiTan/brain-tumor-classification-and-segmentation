"""Suy luận với checkpoint chính thức từ notebook 07 hoặc 09."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Sequential):
    def __init__(self):
        super().__init__()
        self.block1 = conv_block(1, 16)
        self.block2 = conv_block(16, 32)
        self.block3 = conv_block(32, 64)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.flatten = nn.Flatten()
        self.head = nn.Linear(64 * 2 * 2, 2)


def load_checkpoint(path: Path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            candidates = [name for name in archive.namelist() if Path(name).name == "best.pt"]
            if len(candidates) != 1:
                raise ValueError("Chọn ZIP train chứa đúng một file best.pt.")
            saved = torch.load(BytesIO(archive.read(candidates[0])), map_location="cpu", weights_only=True)
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)

    config = saved["config"]
    if config["mode"] != "train" or config["pipeline_version"] != "BRISC-03-letterbox-04-hist-v1":
        raise ValueError("Cần checkpoint train chính thức từ notebook 07 hoặc 09.")
    arch = config["preprocess"]["arch"]
    if arch == "resnet18":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif arch == "cnn":
        model = SmallCNN()
    else:
        raise ValueError(f"Kiến trúc chưa hỗ trợ: {arch}")
    model.load_state_dict(saved["state_dict"])
    return model.eval(), config, saved["epoch"]


def read_gray(source):
    with Image.open(source) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError("Chọn ảnh JPEG hoặc PNG.")
        return np.asarray(image.convert("L"))


def preprocess(pixels, spec):
    size = spec["size"]
    height, width = pixels.shape
    scale = size / max(height, width)
    shape = (max(1, round(width * scale)), max(1, round(height * scale)))
    rule = Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
    tile = np.asarray(Image.fromarray(pixels).resize(shape, rule))

    if spec["histogram"]:
        cdf = np.bincount(tile.ravel(), minlength=256).cumsum()
        first = cdf[cdf > 0][0]
        if first != tile.size:
            lookup = np.rint(255 * (cdf - first) / (tile.size - first)).clip(0, 255)
            tile = lookup.astype(np.uint8)[tile]

    height, width = tile.shape
    y, x = (size - height) // 2, (size - width) // 2
    canvas = np.zeros((size, size), dtype=np.uint8)
    canvas[y:y + height, x:x + width] = tile
    tensor = torch.from_numpy(canvas).unsqueeze(0).float().div(255)
    if spec["arch"] == "resnet18":
        mean, std = (torch.tensor(spec[key])[:, None, None] for key in ("mean", "std"))
        tensor = (tensor.repeat(3, 1, 1) - mean) / std
    return canvas, tensor


@torch.inference_mode()
def predict(model, config, pixels):
    canvas, tensor = preprocess(pixels, config["preprocess"])
    logits = model(tensor.unsqueeze(0))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("Mô hình trả về điểm số không hữu hạn.")
    return canvas, config["labels"][int(logits.argmax())], float(logits.softmax(0)[1])
