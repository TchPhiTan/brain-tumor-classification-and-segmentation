"""Chạy từ brain_tumor_baseline để chấm ngưỡng trên validation của checkpoint S2."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np,pandas as pd,torch
from torch import nn
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
torch.set_num_threads(4)
SIZE=256
require=lambda ok,msg: None if ok else (_ for _ in ()).throw(ValueError(msg))
# Reuse the notebook definitions so scoring follows the same geometry and filter.
notebook = Path("notebooks/08_kaggle_segmentation.ipynb")
cells = json.loads(notebook.read_text())["cells"]
needed = {"geometry", "region", "boxed", "restore", "gaussian_fft", "prepare",
          "overlap_scores", "conv_block", "Encoder", "DecoderStep", "UNet",
          "cc_filter", "filter_valid"}
for cell in cells:
    if cell["cell_type"] == "code":
        definitions = ast.parse("".join(cell["source"]))
        definitions.body = [node for node in definitions.body if getattr(node, "name", None) in needed]
        exec(compile(definitions, str(notebook), "exec"))
raw=Path('data/raw/brisc2025')
split=Path('data/processed/brisc_preprocessing_split.csv')
out=Path('reports/segmentation_validation');out.mkdir(exist_ok=True)
rows=pd.read_csv(split,keep_default_na=False).query("split == 'validation'")
def read(path):
 with Image.open(raw/path) as img:return np.asarray(img.convert('L'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path, help="ZIP train chứa best.pt và predictions_validation.csv")
args = parser.parse_args()
with ZipFile(args.checkpoint) as z:
 saved=torch.load(io.BytesIO(z.read('best.pt')),weights_only=True,map_location='cpu')
 reference=pd.read_csv(z.open('predictions_validation.csv'))
cfg=saved['config']
if cfg["mode"] != "train" or cfg["experiment"] != "S2" or cfg["size"] != SIZE:
    raise ValueError("Chọn checkpoint S2 chính thức, kích thước 256 × 256.")
if cfg["threshold"] != 0.5 or cfg["mask_threshold"] != 128:
    raise ValueError("Chọn checkpoint họ S2 ở ngưỡng sigmoid 0,50 và ngưỡng mask 128.")
assert cfg['split_sha256']==hashlib.sha256(split.read_bytes()).hexdigest()
assert set(rows.image_path)==set(reference.image_path)
net=UNet(cfg['base_channels']).eval()
net.load_state_dict(saved['state'])
variant = "S2"
negative_fraction = cfg.get("negative_fraction", 0)
if negative_fraction:
    variant += f"_neg{round(100 * negative_fraction)}"
if cfg["augmentation"]:
    variant += "_aug"
if cfg.get("small_glioma_weight"):
    variant += f'_smallglioma{cfg["small_glioma_weight"]:g}x'
baseline = variant == "S2"
cutoffs = [.3, .4, .5, .6, .7] if baseline else [.5, .6, .7, .8, .9]
area_controls = [(.5, 0), (.5, 32), (.5, 64)] if baseline else [(.5, 0)]
details=[]
selected=reference.query("method == 'U-Net'").set_index('image_path')
gl=selected.loc[selected.index.str.contains('/glioma/')]
negative=selected.query('target == 0 and pred_pixels > 0')
def spread(frame, count, column="dice"):
    ordered = frame.sort_values(column)
    if len(ordered) <= count:
        return list(ordered.index)
    positions = np.linspace(0, len(ordered) - 1, count, dtype=int)
    return list(ordered.iloc[positions].index)


examples = (
    spread(gl.query("dice == 0"), 2, "pred_pixels")
    + spread(gl.query("0 < dice <= .5"), 4)
    + spread(gl.query("dice > .8"), 4)
    + list(negative.nlargest(2, "pred_pixels").index)
)
fig, axes = plt.subplots(len(examples), 5, figsize=(12, 2.1 * len(examples)),
                         layout="constrained", squeeze=False)
for first in range(0,len(rows),8):
 batch=rows.iloc[first:first+8]
 images=[read(r.image_path) for r in batch.itertuples()]
 xs,gs=zip(*(prepare(a,cfg) for a in images))
 with torch.inference_mode(): probs=net(torch.stack(xs)).sigmoid().numpy()[:,0]
 for r,a,g,prob in zip(batch.itertuples(),images,gs,probs):
  gt=read(r.mask_path)>=128 if r.target else None
  for cutoff,area in [(c,16) for c in cutoffs]+area_controls:
   mask=prob>=cutoff
   pred=restore(filter_valid(mask,g,area) if area else mask,g)
   dice,iou=overlap_scores(pred,gt) if gt is not None else (np.nan,np.nan)
   details.append((r.image_path,r.tumor_label,r.target,cutoff,area,dice,iou,int(pred.sum()),float(pred.mean())))
  if r.image_path in examples:
   pred=restore(prob>=.5,g)
   truth=gt if gt is not None else np.zeros_like(pred)
   rgba=np.zeros((*a.shape,4))
   for mask,color in [(pred & truth,'#009E73'),(pred & ~truth,'#D55E00'),(~pred & truth,'#56B4E9')]:rgba[mask]=to_rgba(color,.7)
   ax=axes[examples.index(r.image_path)]
   for k,(im,title) in enumerate(zip([a,truth,restore(prob,g,True),pred,a],[r.tumor_label,'Mask chuẩn' if gt is not None else 'Nền theo nhãn','Sigmoid 0–1',f'Mask · {pred.sum():,} px','Xanh lá đúng · cam thừa · lam sót'])):
    ax[k].imshow(im,cmap='magma' if k==2 else 'gray',vmin=0,vmax=255 if k in (0,4) else 1);ax[k].set_title(title,fontsize=8);ax[k].axis('off')
   ax[4].imshow(rgba)
   ax[0].set_title(f'{r.filename}\nDice {selected.loc[r.image_path,"dice"]:.3f}' if gt is not None else r.filename,fontsize=7)
fig.savefig(out/f"{variant}_overlay_validation.png",dpi=140)
data=pd.DataFrame(details,columns=['image_path','tumor_label','target','threshold','min_area','dice','iou','pred_pixels','pred_fraction'])
base=data.query('threshold == .5 and min_area == 0').set_index('image_path')
assert np.allclose(base.dice,selected.loc[base.index,'dice'],atol=.002,equal_nan=True)
data.to_csv(out/f"{variant}_predictions_thresholds.csv",index=False)
summary=[]
for (t,m),g in data.groupby(['threshold','min_area']):
 p=g[g.target.eq(1)];n=g[g.target.eq(0)]
 summary.append(dict(threshold=t,min_area=m,dice=p.dice.mean(),iou=p.iou.mean(),glioma_dice=p.loc[p.tumor_label.eq('glioma'),'dice'].mean(),empty_masks=p.pred_pixels.eq(0).sum(),negative_fp=n.pred_pixels.gt(0).sum(),negative_fp_ge_1pct=n.pred_fraction.ge(.01).sum()))
summary=pd.DataFrame(summary)
summary.to_csv(out/f"{variant}_thresholds.csv",index=False)
print(summary.to_string(index=False))
