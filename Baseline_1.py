# baseline_fp32_resnet18.py
import os, io, time, json
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

IMAGENET_VAL_DIR = r"/datasets/imagenet_hf/val"

@torch.no_grad()
def evaluate_top1_top5(model, loader, device):
    model.eval()
    top1 = 0
    top5 = 0
    total = 0
    for images, targets in tqdm(loader, desc="eval"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        _, pred = logits.topk(5, dim=1)
        total += targets.size(0)
        top1 += (pred[:, 0] == targets).sum().item()
        top5 += pred.eq(targets[:, None]).any(dim=1).sum().item()
    return 100.0 * top1 / total, 100.0 * top5 / total

def build_imagenet_val_loader(data_root, batch_size=128, workers=4):
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    root = data_root
    if os.path.isdir(os.path.join(root, "val")):
        root = os.path.join(root, "val")
    ds = torchvision.datasets.ImageFolder(root, transform=tfm)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available()
    )

def state_dict_size_mb(state_dict) -> float:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return len(buf.getvalue()) / (1024 * 1024)

def main():
    assert IMAGENET_VAL_DIR and os.path.isdir(IMAGENET_VAL_DIR), f"Bad IMAGENET_VAL_DIR: {IMAGENET_VAL_DIR}"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = build_imagenet_val_loader(IMAGENET_VAL_DIR, batch_size=128, workers=4)

    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device)

    t0 = time.time()
    top1, top5 = evaluate_top1_top5(model, loader, device)
    t1 = time.time()

    model_mb = state_dict_size_mb(model.state_dict())
    compressed_mb = model_mb  # no coding baseline
    cr = 1.0

    out = {
        "baseline": "FP32",
        "model": "ResNet-18",
        "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
        "top1": top1,
        "top5": top5,
        "model_size_mb": model_mb,
        "compressed_size_mb": compressed_mb,
        "cr_vs_fp32": cr,
        "eval_seconds": (t1 - t0),
        "device": device,
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
    
    
    
    
    

####################################
# LOAD dataset and save it locally
####################################


import os
from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = os.path.expanduser("~/datasets/imagenet_hf/val")
os.makedirs(OUT_DIR, exist_ok=True)

ds_val = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)

count = 0
for ex in tqdm(ds_val, total=50000):
    img = ex["image"]          # PIL image
    label = ex["label"]        # 0..999
    cls_dir = os.path.join(OUT_DIR, f"{label:04d}")  # numeric class folders
    os.makedirs(cls_dir, exist_ok=True)

    # ImageNet val images have standard names sometimes; we make our own safe name
    fname = os.path.join(cls_dir, f"val_{count:08d}.jpg")
    img.convert("RGB").save(fname, quality=95)

    count += 1
    if count >= 50000:
        break

print("Saved", count, "validation images to", OUT_DIR)