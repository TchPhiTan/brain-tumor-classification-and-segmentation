"""Suy luận U-Net với checkpoint huấn luyện từ notebook 08."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from .preprocessing_lab import letterbox, restore_mask


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = conv_block(1, channels)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), conv_block(channels, 2 * channels))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), conv_block(2 * channels, 4 * channels))
        self.bottom = nn.Sequential(nn.MaxPool2d(2), conv_block(4 * channels, 8 * channels))

    def forward(self, image):
        first = self.first(image)
        second = self.down1(first)
        third = self.down2(second)
        return (first, second, third), self.bottom(third)


class DecoderStep(nn.Module):
    def __init__(self, wide, narrow):
        super().__init__()
        self.up = nn.ConvTranspose2d(wide, narrow, kernel_size=2, stride=2)
        self.fuse = conv_block(2 * narrow, narrow)

    def forward(self, low, skip):
        return self.fuse(torch.cat([self.up(low), skip], dim=1))


class UNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = Encoder(channels)
        self.decoders = nn.ModuleList([
            DecoderStep(8 * channels, 4 * channels),
            DecoderStep(4 * channels, 2 * channels),
            DecoderStep(2 * channels, channels),
        ])
        self.head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, image):
        skips, features = self.encoder(image)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            features = decoder(features, skip)
        return self.head(features)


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
    if config["mode"] != "train" or config["experiment"] not in {"S2", "S4"}:
        raise ValueError("Chọn checkpoint U-Net S2 hoặc S4 từ notebook 08, chế độ train.")
    if config["size"] < 8 or config["size"] % 8:
        raise ValueError("Kích thước đầu vào U-Net phải là bội số dương của 8.")
    if config.get("normalize", "uint8 / 255") not in {"uint8 / 255", "zscore"}:
        raise ValueError("Kiểu chuẩn hóa của checkpoint chưa được hỗ trợ.")
    model = UNet(config["base_channels"])
    model.load_state_dict(saved["state"])
    return model.eval(), config, saved["epoch"]


def gaussian_fft(image, cutoff, pad):
    padded = np.pad(image, pad, mode="reflect")
    fy = np.fft.fftfreq(padded.shape[0])[:, None]
    fx = np.fft.fftfreq(padded.shape[1])[None, :]
    response = np.exp(-(fx**2 + fy**2) / (2 * cutoff**2))
    smoothed = np.fft.ifft2(np.fft.fft2(padded) * response).real
    height, width = image.shape
    return np.clip(smoothed[pad:pad + height, pad:pad + width], 0, 255)


@torch.inference_mode()
def predict_canvas(model, config, pixels, threshold=None):
    canvas, geometry = letterbox(pixels, size=config["size"])
    x, y, width, height, _, _ = geometry
    roi = np.s_[y:y + height, x:x + width]
    image = canvas.astype(np.float32)
    if config["experiment"] == "S4":
        image[roi] = gaussian_fft(image[roi], config["fft_cutoff"], config["fft_pad"])
    if config.get("normalize") == "zscore":
        tile = image[roi]
        mean, std = float(tile.mean()), float(tile.std())
        image[roi] = (tile - mean) / std if std > 1e-6 else 0.0
    else:
        image /= 255

    logits = model(torch.from_numpy(image)[None, None])[0, 0]
    if not torch.isfinite(logits).all():
        raise ValueError("Mô hình phân đoạn trả về điểm số không hữu hạn.")
    cutoff = config["threshold"] if threshold is None else threshold
    mask = logits.sigmoid().numpy() >= cutoff
    components, _ = ndimage.label(mask[roi], structure=np.ones((3, 3), dtype=np.uint8))
    keep = np.bincount(components.ravel()) >= config["min_area"]
    keep[0] = False
    mask = np.zeros_like(mask)
    mask[roi] = keep[components]
    return mask, geometry


def predict(model, config, pixels, threshold=None):
    mask, geometry = predict_canvas(model, config, pixels, threshold)
    return restore_mask(mask, geometry)


def morphology_steps(mask, geometry, operation, size, shape):
    """Apply binary morphology inside the letterbox ROI, then restore the original size."""
    x, y, width, height, _, _ = geometry
    roi = np.s_[y:y + height, x:x + width]
    if size < 3 or size % 2 == 0 or shape not in {"square", "cross"}:
        raise ValueError("Chọn kernel kích thước lẻ và dạng vuông hoặc chữ thập.")
    structure = np.ones((size, size), dtype=bool)
    if shape == "cross":
        structure[:] = False
        structure[size // 2, :] = True
        structure[:, size // 2] = True

    foreground = mask[roi]
    steps = {
        "erosion": ("co",), "dilation": ("giãn",),
        "opening": ("co", "giãn"), "closing": ("giãn", "co"),
        "boundary": ("co", "lấy hiệu"),
    }
    stages = []
    current = foreground
    for action in steps[operation]:
        if action == "co":
            current = ndimage.binary_erosion(current, structure=structure)
        elif action == "giãn":
            current = ndimage.binary_dilation(current, structure=structure)
        else:
            current = foreground & ~current
        result = np.zeros_like(mask, dtype=bool)
        result[roi] = current
        stages.append((action, restore_mask(result, geometry)))
    return structure, stages


def apply_morphology(mask, geometry, operation, size, shape):
    _, stages = morphology_steps(mask, geometry, operation, size, shape)
    return stages[-1][1]
