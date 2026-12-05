"""Phase 1, run locally: PatchCore (anomalib 2.8.0) on one MVTec AD category.

Same logic as ``phase1_patchcore_colab.ipynb``, adapted to a Windows PC with a small GPU:

    1. download the category archive (per-category MVTec URL, fallback = anomalib full download)
    2. train PatchCore on train/good (one pass + coreset subsampling)
    3. evaluate image / pixel AUROC (anomalib Evaluator)
    4. raw scores + anomaly maps of every test image (post-processor bypassed, like vision/inspector.py)
    5. good-only threshold (percentile of test/good raw scores), escape / false-reject rates
    6. heatmaps of 8 test images -> results/heatmaps/
    7. latency, batch 1, after warm-up (mean / p95)
    8. export model.pt + inspection_config.json -> models/<category>/  (format read by vision/inspector.py)
    9. metrics JSON -> results/phase1_<category>.json

Usage (from the project root, with the venv)::

    .\\.venv\\Scripts\\python.exe scripts\\phase1_train.py
    .\\.venv\\Scripts\\python.exe scripts\\phase1_train.py --backbone resnet18          # lighter
    .\\.venv\\Scripts\\python.exe scripts\\phase1_train.py --coreset-ratio 0.05 --eval-batch 2

If the GPU runs out of memory the script exits with code 3 and says what to lower.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MVTEC_CATEGORY_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/{category}.tar.xz"


# --------------------------------------------------------------------------- args
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train / evaluate / export PatchCore on one MVTec AD category")
    p.add_argument("--category", default="bottle")
    p.add_argument("--backbone", default="wide_resnet50_2", help="wide_resnet50_2 (paper default) or resnet18")
    p.add_argument("--layers", nargs="+", default=["layer2", "layer3"])
    p.add_argument("--coreset-ratio", type=float, default=0.1)
    p.add_argument("--image-size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--train-batch", type=int, default=8)
    p.add_argument("--eval-batch", type=int, default=4,
                   help="kept small: the NN distance matrix is (batch*patches) x memory-bank")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    p.add_argument("--good-percentile", type=float, default=99.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--n-heatmaps", type=int, default=8)
    p.add_argument("--n-warmup", type=int, default=10)
    p.add_argument("--n-latency", type=int, default=50, help="minimum number of timed images")
    p.add_argument("--data-root", type=Path, default=ROOT / "datasets" / "MVTecAD")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models")
    return p.parse_args(argv)


# ------------------------------------------------------------------------ dataset
def ensure_dataset(data_root: Path, category: str) -> Path:
    cat_dir = data_root / category
    if (cat_dir / "train" / "good").is_dir():
        print("Dataset already present:", cat_dir)
    else:
        data_root.mkdir(parents=True, exist_ok=True)
        archive = data_root / f"{category}.tar.xz"
        try:
            if not archive.is_file():
                url = MVTEC_CATEGORY_URL.format(category=category)
                print("Downloading", url)
                tmp = archive.with_suffix(".xz.part")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(archive)
            print("Extracting", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(data_root, filter="data")   # "data" filter: no absolute paths / links out
            archive.unlink()
        except Exception as e:  # noqa: BLE001
            print("Per-category download failed:", e, "-> anomalib full download (~4.9 GB)")
            from anomalib.data import MVTecAD
            MVTecAD(root=data_root, category=category).prepare_data()
    for sub in sorted(p for p in cat_dir.glob("*/*") if p.is_dir()):
        print(f"  {str(sub.relative_to(cat_dir)):30s} {len(list(sub.glob('*.png')))} images")
    return cat_dir


# ----------------------------------------------------------------------- helpers
def gpu_mem(torch) -> str:
    if not torch.cuda.is_available():
        return ""
    return (f"GPU mem: peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB allocated, "
            f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB reserved")


def oom_exit(stage: str, args, torch, err: BaseException):
    print(f"\nCUDA OUT OF MEMORY during {stage}: {err}".splitlines()[0])
    print(gpu_mem(torch))
    if args.backbone != "resnet18":
        print("Try, in order: --eval-batch 1 / --train-batch 2, --coreset-ratio 0.05, then --backbone resnet18")
    else:
        print("Try --eval-batch 1, --coreset-ratio 0.05, or --device cpu")
    sys.exit(3)


def overlay(img_rgb: np.ndarray, amap: np.ndarray, vis_min: float, vis_max: float, alpha: float = 0.45):
    """Same fixed colour scale as vision/inspector.py (jet)."""
    from PIL import Image
    import matplotlib.pyplot as plt
    amap = np.asarray(Image.fromarray(amap.astype(np.float32)).resize(img_rgb.shape[1::-1], Image.BILINEAR))
    norm = np.clip((amap - vis_min) / (vis_max - vis_min), 0, 1)
    heat = (plt.get_cmap("jet")(norm)[..., :3] * 255).astype(np.uint8)
    return (img_rgb * (1 - alpha) + heat * alpha).astype(np.uint8)


# -------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import anomalib
    from PIL import Image
    from lightning.pytorch import seed_everything
    from lightning.pytorch.callbacks import TQDMProgressBar
    from anomalib.data import MVTecAD
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from torchvision.transforms.v2.functional import pil_to_tensor

    category = args.category
    out_dir = args.out_dir
    heat_dir = out_dir / "heatmaps"
    export_dir = args.models_dir / category
    out_dir.mkdir(parents=True, exist_ok=True)
    heat_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = args.device in ("auto", "cuda") and torch.cuda.is_available()
    if args.device == "cuda" and not use_cuda:
        print("WARNING: --device cuda requested but torch.cuda.is_available() is False -> CPU")
    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else f"CPU ({platform.processor() or 'x86_64'})"
    print(f"anomalib {anomalib.__version__} | torch {torch.__version__} | device {device_name}")
    print(f"backbone {args.backbone} {args.layers} | coreset {args.coreset_ratio} | "
          f"train batch {args.train_batch} | eval batch {args.eval_batch}")

    # 1. data ---------------------------------------------------------------
    ensure_dataset(args.data_root, category)
    seed_everything(args.seed, workers=True)
    datamodule = MVTecAD(root=args.data_root, category=category, train_batch_size=args.train_batch,
                         eval_batch_size=args.eval_batch, num_workers=args.num_workers, seed=args.seed)
    datamodule.prepare_data()
    datamodule.setup()
    print("train images:", len(datamodule.train_data), "| test images:", len(datamodule.test_data))

    # 2. train ---------------------------------------------------------------
    model = Patchcore(
        backbone=args.backbone, layers=args.layers, pre_trained=True,
        coreset_sampling_ratio=args.coreset_ratio, num_neighbors=9,
        pre_processor=Patchcore.configure_pre_processor(image_size=tuple(args.image_size)),
    )
    engine = Engine(default_root_dir=out_dir, logger=False,
                    accelerator="gpu" if use_cuda else "cpu", devices=1,
                    callbacks=[TQDMProgressBar(refresh_rate=5)])
    t0 = time.perf_counter()
    try:
        engine.fit(model=model, datamodule=datamodule)
    except torch.cuda.OutOfMemoryError as e:
        oom_exit("training (feature extraction / coreset)", args, torch, e)
    t_train = time.perf_counter() - t0
    print(f"trained in {t_train:.0f} s | memory bank {tuple(model.model.memory_bank.shape)} | {gpu_mem(torch)}")

    # 3. evaluate ------------------------------------------------------------
    try:
        test_results = engine.test(model=model, datamodule=datamodule)[0]
    except torch.cuda.OutOfMemoryError as e:
        oom_exit("evaluation", args, torch, e)
    image_auroc = float(test_results["image_AUROC"])
    pixel_auroc = float(test_results["pixel_AUROC"])
    print(f"Image AUROC: {image_auroc:.4f}   Pixel AUROC: {pixel_auroc:.4f}")

    # 4. raw scores + maps (same path as vision/inspector.py) ----------------
    # Full-resolution image -> pre_processor.transform (Resize antialias=True + normalisation) -> PatchCore.
    # NOT model.pre_processor(x): in anomalib 2.8 forward() uses the export transform (antialias=False),
    # which does not match the memory bank. The test dataloader is not used here because the datamodule
    # silently adds the model's Resize to its own augmentations.
    model = model.to(device).eval()
    preprocess = getattr(model.pre_processor, "transform", None)
    if preprocess is None:
        preprocess = model.pre_processor

    def load_tensor(path):
        return (pil_to_tensor(Image.open(path).convert("RGB")).float() / 255.0).unsqueeze(0)

    @torch.inference_mode()
    def raw_predict(images):
        out = model.model(preprocess(images.to(device)))
        return out.pred_score.flatten(), out.anomaly_map.reshape(images.shape[0], *out.anomaly_map.shape[-2:])

    test_root = args.data_root / category / "test"
    test_files = sorted(p for p in test_root.rglob("*.png") if p.is_file())
    scores, labels, paths, maps = [], [], [], []
    try:
        for p in test_files:
            s, m = raw_predict(load_tensor(p))
            scores.append(float(s[0]))
            labels.append(0 if p.parent.name == "good" else 1)
            paths.append(str(p))
            maps.append(m[0].float().cpu().numpy())
    except torch.cuda.OutOfMemoryError as e:
        oom_exit("raw scoring", args, torch, e)
    scores, labels = np.array(scores), np.array(labels)
    good_scores, bad_scores = scores[labels == 0], scores[labels == 1]
    print(f"{len(good_scores)} good test images: raw score {good_scores.min():.3f} .. {good_scores.max():.3f}")
    print(f"{len(bad_scores)} defective test images: raw score {bad_scores.min():.3f} .. {bad_scores.max():.3f}")

    # 5. good-only threshold -------------------------------------------------
    threshold = float(np.percentile(good_scores, args.good_percentile))
    n_escape = int((bad_scores < threshold).sum())
    n_reject = int((good_scores >= threshold).sum())
    escape_rate = n_escape / len(bad_scores) if len(bad_scores) else float("nan")
    false_reject_rate = n_reject / len(good_scores)
    adaptive_raw = float(model.post_processor.image_threshold)
    adaptive_escape = float((bad_scores < adaptive_raw).mean()) if len(bad_scores) else float("nan")
    adaptive_frr = float((good_scores >= adaptive_raw).mean())
    print(f"Good-only threshold (p{args.good_percentile:g} of {len(good_scores)} test/good): {threshold:.4f}")
    print(f"   escape rate      : {escape_rate:6.1%} ({n_escape}/{len(bad_scores)} defective accepted)")
    print(f"   false-reject rate: {false_reject_rate:6.1%} ({n_reject}/{len(good_scores)} good rejected)")
    print(f"anomalib adaptive threshold (saw defects, comparison only): {adaptive_raw:.4f} "
          f"-> escape {adaptive_escape:.1%} | FRR {adaptive_frr:.1%}")

    good_pix = np.concatenate([m.ravel() for m, lab in zip(maps, labels) if lab == 0])
    vis_min = float(np.median(good_pix))
    vis_max = float(max(threshold * 1.25, vis_min + 1e-6))

    # score histogram
    plt.figure(figsize=(8, 3.5))
    bins = np.linspace(scores.min(), scores.max(), 40)
    plt.hist(good_scores, bins=bins, alpha=0.6, label="good (test)")
    plt.hist(bad_scores, bins=bins, alpha=0.6, label="defective (test)")
    plt.axvline(threshold, color="k", ls="--", label=f"good-only threshold {threshold:.2f}")
    plt.axvline(adaptive_raw, color="r", ls=":", label=f"anomalib adaptive {adaptive_raw:.2f}")
    plt.xlabel("raw PatchCore anomaly score"); plt.ylabel("images"); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / f"score_histogram_{category}.png", dpi=120); plt.close()

    # 6. heatmaps ------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    half = args.n_heatmaps // 2
    idx_good = rng.choice(np.where(labels == 0)[0], size=min(half, int((labels == 0).sum())), replace=False)
    idx_bad = rng.choice(np.where(labels == 1)[0], size=min(args.n_heatmaps - half, int((labels == 1).sum())),
                         replace=False)
    chosen = [int(i) for i in list(idx_good) + list(idx_bad)]
    cat_dir = args.data_root / category
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3 * len(chosen)))
    for row, i in enumerate(chosen):
        p = Path(paths[i])
        img = np.array(Image.open(p).convert("RGB"))
        mask_p = cat_dir / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"
        mask = (np.array(Image.open(mask_p).convert("L")) > 0) if mask_p.is_file() else np.zeros(img.shape[:2], bool)
        ov = overlay(img, maps[i], vis_min, vis_max)
        verdict = "NOK" if scores[i] >= threshold else "OK"
        truth = "defective" if labels[i] else "good"
        title = f"{p.parent.name}/{p.name} ({truth})"
        axes[row, 0].imshow(img); axes[row, 0].set_title(title, fontsize=9)
        axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=1); axes[row, 1].set_title("ground-truth mask", fontsize=9)
        axes[row, 2].imshow(ov); axes[row, 2].set_title(f"score {scores[i]:.2f} -> {verdict}", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
        # one file per image too: image | mask | overlay
        f1, a1 = plt.subplots(1, 3, figsize=(9, 3.2))
        a1[0].imshow(img); a1[0].set_title(title, fontsize=8)
        a1[1].imshow(mask, cmap="gray", vmin=0, vmax=1); a1[1].set_title("ground truth", fontsize=8)
        a1[2].imshow(ov); a1[2].set_title(f"score {scores[i]:.2f} (thr {threshold:.2f}) -> {verdict}", fontsize=8)
        for ax in a1:
            ax.axis("off")
        f1.tight_layout(); f1.savefig(heat_dir / f"{p.parent.name}_{p.stem}.png", dpi=110); plt.close(f1)
    fig.tight_layout(); fig.savefig(heat_dir / "grid.png", dpi=90); plt.close(fig)
    print(f"heatmaps: {len(chosen)} images -> {heat_dir}")

    # 7. latency (batch 1, after warm-up, GPU-synchronised) -----------------
    n_measure = max(args.n_latency, len(paths))
    bench = [load_tensor(paths[i % len(paths)]) for i in range(n_measure)]
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for t in bench[: args.n_warmup]:
        raw_predict(t)
    sync()
    times_ms = []
    for t in bench:
        t0 = time.perf_counter()
        raw_predict(t)
        sync()
        times_ms.append((time.perf_counter() - t0) * 1000)
    lat_mean, lat_p95 = float(np.mean(times_ms)), float(np.percentile(times_ms, 95))
    print(f"latency on {device_name}: mean {lat_mean:.1f} ms | p95 {lat_p95:.1f} ms "
          f"over {len(times_ms)} images (batch 1, {args.n_warmup} warm-up) | {gpu_mem(torch)}")

    # 8. export ---------------------------------------------------------------
    model = model.cpu()   # CPU tensors in the pickle: loads anywhere, the Inspector moves it to CUDA
    if use_cuda:
        torch.cuda.empty_cache()
    pt_path = engine.export(model=model, export_type=ExportType.TORCH, export_root=out_dir / "anomalib_export")
    export_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(pt_path, export_dir / "model.pt")
    config = {
        "format_version": 1,
        "category": category,
        "model": "patchcore",
        "backbone": args.backbone,
        "layers": args.layers,
        "coreset_sampling_ratio": args.coreset_ratio,
        "image_size": list(args.image_size),
        "input": "RGB float tensor in [0,1], shape 1x3xHxW; resize + normalisation are done inside model.pt",
        "normalization": {"type": "imagenet", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                          "applied_inside_model": True},
        "score_type": "raw PatchCore nearest-neighbour distance (anomalib post-processor bypassed)",
        "threshold": threshold,
        "threshold_method": f"p{args.good_percentile:g} of raw scores of {len(good_scores)} "
                            f"MVTec test/good images (good-only)",
        "anomalib_adaptive_threshold_raw": adaptive_raw,
        "anomaly_map_vis": {"min": vis_min, "max": vis_max},
        "score_stats": {"good_min": float(good_scores.min()), "good_max": float(good_scores.max()),
                        "bad_min": float(bad_scores.min()) if len(bad_scores) else None,
                        "bad_max": float(bad_scores.max()) if len(bad_scores) else None},
        "metrics": {"image_auroc": image_auroc, "pixel_auroc": pixel_auroc,
                    "escape_rate": escape_rate, "false_reject_rate": false_reject_rate,
                    "latency_ms_mean": lat_mean, "latency_ms_p95": lat_p95, "latency_device": device_name},
        "versions": {"anomalib": anomalib.__version__, "torch": torch.__version__,
                     "python": platform.python_version()},
        "trained_on": "local PC (scripts/phase1_train.py)",
    }
    (export_dir / "inspection_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for f in sorted(export_dir.iterdir()):
        print(f"  {f.name:28s} {f.stat().st_size / 1e6:8.1f} MB")

    # 9. metrics for RESULTS.md ----------------------------------------------
    summary = {
        **config["metrics"],
        "category": category, "backbone": args.backbone, "layers": args.layers,
        "coreset_ratio": args.coreset_ratio, "train_batch": args.train_batch, "eval_batch": args.eval_batch,
        "threshold": threshold, "good_percentile": args.good_percentile,
        "n_good_test": int(len(good_scores)), "n_bad_test": int(len(bad_scores)),
        "n_escape": n_escape, "n_false_reject": n_reject,
        "adaptive_threshold_raw": adaptive_raw, "adaptive_escape_rate": adaptive_escape,
        "adaptive_false_reject_rate": adaptive_frr,
        "n_latency": len(times_ms), "n_warmup": args.n_warmup,
        "train_time_s": t_train, "memory_bank": list(model.model.memory_bank.shape),
        "heatmaps": [f"{Path(paths[i]).parent.name}/{Path(paths[i]).name}" for i in chosen],
        "versions": config["versions"],
    }
    (out_dir / f"phase1_{category}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"metrics -> {out_dir / f'phase1_{category}.json'}")
    print(f"model   -> {export_dir}")


if __name__ == "__main__":
    main()
