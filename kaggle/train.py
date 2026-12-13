"""PDC Assignment 2 - Food-101 classifier (FA23-BCS-062).

Runs on Kaggle (GPU T4 x2). Two modes, picked automatically:
  * First run  - no model.pt in the checkpoint dataset: fine-tune an
                 ImageNet-pretrained ResNet-50 on all of train.txt.
  * Retrain    - checkpoint dataset has model.pt: load it and train 5 more
                 epochs on the new batch rows + 30,000 random train.txt images.
Always evaluates top-1 accuracy on test.txt and writes model.pt + metrics.json
to /kaggle/working (downloaded later by Jenkins with `kaggle kernels output`).

Benchmark mode (for the Speedup section of the report): set the environment
variable BENCH_GPUS=1 or BENCH_GPUS=2 to time ONE epoch of train.txt on that
many GPUs. Nothing is saved in that mode.
"""
import csv
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ----------------------------------------------------------------- settings
STUDENT_ID = "FA23-BCS-062"
SEED = 798704340              # from config/fa23-bcs-062.json
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2
RUN_TAG = "manual"            # Jenkins replaces this with build-<N> before pushing

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_OUT", "/kaggle/working"))

FIRST_EPOCHS = int(os.environ.get("FIRST_EPOCHS", 18))
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000         # random train.txt images mixed into every retrain
FIRST_TIME_BUDGET_MIN = 80    # stop the first run early rather than run past ~90 min
BATCH_PER_GPU = 64
IMG = 224
FIRST_LR = 0.02               # SGD, per 64 images per GPU (scaled by GPU count)
RETRAIN_LR = 0.002
PRETRAINED = os.environ.get("NO_PRETRAINED") != "1"   # only turned off in local smoke tests

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------- same code as split.py
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):  # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)  # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ------------------------------------------------------- find input data
def glob_depth(pattern, max_depth=6):
    """Look for INPUT/<up to max_depth dirs>/pattern without walking 101k images."""
    hits = []
    for d in range(max_depth + 1):
        hits += glob.glob(str(INPUT / ("*/" * d) / pattern))
    return sorted(set(hits))


def find_food_root():
    for f in glob_depth("meta/classes.txt"):
        root = Path(f).parent.parent
        if (root / "images").is_dir():
            return root
    os.system(f"find {INPUT} -maxdepth 4 -not -path '*/images/*' | head -100")
    sys.exit("Could not find Food-101 (a folder with meta/classes.txt and images/)")


def find_checkpoint():
    hits = [h for h in glob_depth("model.pt") if "food-101" not in h.lower()]
    return Path(hits[0]) if hits else None


def find_batch():
    hits = glob_depth("batch_*.csv")
    return Path(hits[-1]) if hits else None


# ---------------------------------------------------------------- data
def load_rgb(path):
    im = Image.open(path)
    im.draft("RGB", (320, 320))   # fast JPEG decode at reduced size (still >= 320 px)
    return im.convert("RGB")


TRAIN_TF = T.Compose([
    T.RandomResizedCrop(IMG, scale=(0.35, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2),
    T.PILToTensor(),               # uint8; normalised on the GPU (saves CPU)
])
EVAL_TF = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.PILToTensor()])


class FoodSet(Dataset):
    def __init__(self, items, img_dir, tf):
        self.items, self.img_dir, self.tf = items, Path(img_dir), tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        return self.tf(load_rgb(self.img_dir / f"{image_id}.jpg")), y


def loader(items, img_dir, tf, batch, shuffle):
    workers = max(2, os.cpu_count() or 2)
    return DataLoader(FoodSet(items, img_dir, tf), batch_size=batch, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, drop_last=shuffle,
                      persistent_workers=False, prefetch_factor=4)


# --------------------------------------------------------------- model
def build_model(n_classes):
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if PRETRAINED else None
    m = torchvision.models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def wrap(model, n_gpus):
    model = model.to(DEVICE).to(memory_format=torch.channels_last)
    if n_gpus > 1:
        model = nn.DataParallel(model, device_ids=list(range(n_gpus)))
    return model


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN_T = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1) * 255
STD_T = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1) * 255


def to_input(x):
    x = x.to(DEVICE, non_blocking=True).float()
    return ((x - MEAN_T) / STD_T).contiguous(memory_format=torch.channels_last)


def train_epochs(model, dl, epochs, lr, time_budget_min=None, warmup=True):
    """Plain SGD + cosine schedule with 1 warm-up epoch, mixed precision."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-5)
    steps = epochs * len(dl)
    warm = min(len(dl), steps // 10) if warmup else 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else
        0.5 * (1 + torch.cos(torch.tensor((s - warm) / max(1, steps - warm) * 3.14159265)).item()))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    epoch_times, t_start = [], time.time()
    for ep in range(epochs):
        model.train()
        t0, seen, correct, loss_sum = time.time(), 0, 0, 0.0
        for x, y in dl:
            x, y = to_input(x), y.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen += y.numel()
            loss_sum += loss.item() * y.numel()
            correct += (out.argmax(1) == y).sum().item()
        dt = time.time() - t0
        epoch_times.append(dt)
        log(f"epoch {ep + 1}/{epochs}  loss={loss_sum / seen:.3f}  train_acc={correct / seen:.3f}  "
            f"time={dt / 60:.2f} min  ({seen / dt:.0f} img/s)")
        if time_budget_min and ep + 1 < epochs:
            elapsed = (time.time() - t_start) / 60
            if elapsed + dt / 60 > time_budget_min:
                log(f"time budget reached after {ep + 1} epochs - stopping early")
                break
    return epoch_times


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    correct = total = 0
    for x, y in dl:
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            pred = model(to_input(x)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


# ---------------------------------------------------------------- main
def main():
    t_all = time.time()
    n_gpus = torch.cuda.device_count()
    log(f"GPU count: {n_gpus}")
    for i in range(n_gpus):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    log(f"CPU cores: {os.cpu_count()}   run tag: {RUN_TAG}")

    food = find_food_root()
    img_dir = food / "images"
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"Food-101 at {food}: {len(classes)} classes, train={len(train_ids)} test={len(test_ids)}")
    lab = lambda iid: (iid, cidx[iid.split("/")[0]])

    # ---- benchmark mode: time one epoch on 1 or 2 GPUs, then exit
    bench = os.environ.get("BENCH_GPUS")
    if bench:
        g = int(bench)
        model = wrap(build_model(len(classes)), g)
        dl = loader([lab(i) for i in train_ids], img_dir, TRAIN_TF, BATCH_PER_GPU * g, True)
        t = train_epochs(model, dl, 1, FIRST_LR * g)[0]
        log(f"BENCHMARK: one epoch of train.txt on {g} GPU(s) = {t / 60:.2f} min")
        return

    ckpt_path = find_checkpoint()
    g = max(1, n_gpus)
    test_dl = loader([lab(i) for i in test_ids], img_dir, EVAL_TF, BATCH_PER_GPU * g * 2, False)

    if ckpt_path is None:
        # ------------------------------------------------ first run
        log("No checkpoint found -> FIRST RUN (ImageNet-pretrained ResNet-50, full train.txt)")
        model = wrap(build_model(len(classes)), n_gpus)
        dl = loader([lab(i) for i in train_ids], img_dir, TRAIN_TF, BATCH_PER_GPU * g, True)
        epoch_times = train_epochs(model, dl, FIRST_EPOCHS, FIRST_LR * g, FIRST_TIME_BUDGET_MIN)
        acc = evaluate(model, test_dl)
        minutes = (time.time() - t_all) / 60
        metrics = {
            "accuracy": round(acc, 4),
            "model_version": "build-0",
            "trained_on_batch": "none",
            "gpus": n_gpus,
            "train_minutes": round(minutes, 1),
            "student_id": STUDENT_ID,
            "run_tag": RUN_TAG,
            "mode": "first",
            "epochs": len(epoch_times),
            "epoch_minutes": [round(t / 60, 2) for t in epoch_times],
            "run_minutes": round(minutes, 1),
        }
    else:
        # ------------------------------------------------ retrain
        batch_path = find_batch()
        if batch_path is None:
            sys.exit("Checkpoint found but no batch_*.csv in the batch dataset")
        batch_name = batch_path.stem
        log(f"Checkpoint {ckpt_path} -> RETRAIN on {batch_path.name}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ck["classes"] == classes, "class list mismatch"
        base = torchvision.models.resnet50(weights=None)
        base.fc = nn.Linear(base.fc.in_features, len(classes))
        base.load_state_dict(ck["state_dict"])
        model = wrap(base, n_gpus)

        old_metrics = {}
        mfile = ckpt_path.parent / "metrics.json"
        if mfile.exists():
            old_metrics = json.load(open(mfile))

        rows = []
        with open(batch_path, newline="") as f:
            for r in csv.DictReader(f):
                iid, label = r["image_id"].strip(), r["label"].strip()
                if label in cidx and (img_dir / f"{iid}.jpg").exists():
                    rows.append((iid, cidx[label]))   # class always from the label column
        test_set = set(test_ids)
        rows = [r for r in rows if r[0] not in test_set]  # never train on test images
        extra = random.Random(int(time.time())).sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        items = rows + [lab(i) for i in extra]
        log(f"batch rows used: {len(rows)}  + {len(extra)} train.txt images = {len(items)}")

        dl = loader(items, img_dir, TRAIN_TF, BATCH_PER_GPU * g, True)
        epoch_times = train_epochs(model, dl, RETRAIN_EPOCHS, RETRAIN_LR * g, warmup=False)
        acc = evaluate(model, test_dl)
        minutes = (time.time() - t_all) / 60
        metrics = {
            "accuracy": round(acc, 4),
            "model_version": RUN_TAG,          # Jenkins sets build-<N>
            "trained_on_batch": batch_name,
            "gpus": old_metrics.get("gpus", n_gpus),               # first-run values kept
            "train_minutes": old_metrics.get("train_minutes", 0),  # first-run values kept
            "student_id": STUDENT_ID,
            "run_tag": RUN_TAG,
            "mode": "retrain",
            "epochs": len(epoch_times),
            "epoch_minutes": [round(t / 60, 2) for t in epoch_times],
            "run_minutes": round(minutes, 1),
            "previous_accuracy": old_metrics.get("accuracy"),
        }

    torch.save({"arch": "resnet50", "classes": classes,
                "state_dict": {k: v.cpu() for k, v in unwrap(model).state_dict().items()}},
               OUT / "model.pt")
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    log(f"TEST ACCURACY (top-1 on test.txt): {acc:.4f}")
    log("metrics.json:\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
