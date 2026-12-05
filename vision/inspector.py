"""Local PatchCore inference for the visual-inspection station.

Loads the artefacts exported by ``phase1_patchcore_colab.ipynb``::

    MODEL_DIR/
        model.pt                  anomalib 2.8 torch export (pre-processor + PatchCore + memory bank)
        inspection_config.json    category, image size, raw-score threshold, heatmap colour scale, ...

and turns one image into an OK / NOK verdict with a heatmap.

The score is the *raw* PatchCore score (nearest-neighbour distance of the most
abnormal patch). anomalib's post-processor (min-max normalisation calibrated on
a validation set that contains defects) is deliberately bypassed, so the score
lives in the same units as the good-only threshold computed in the notebook.

CLI::

    python -m vision.inspector MODEL_DIR image.png [more.png ...] [--device cpu] [--threshold 0.5]

Security note: ``model.pt`` is a pickle. Loading it can execute code; only load
files you produced yourself (same anomalib version: 2.8.0).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image

log = logging.getLogger("vision.inspector")

ImageLike = Union[Image.Image, np.ndarray, str, Path]

CONFIG_NAME = "inspection_config.json"
MODEL_NAME = "model.pt"


@dataclass
class InspectionResult:
    """Result of one inspection."""

    score: float                 # raw PatchCore anomaly score (higher = more abnormal)
    is_nok: bool                 # score >= threshold
    threshold: float             # threshold used for this verdict
    anomaly_map: np.ndarray      # HxW float32, raw patch distances, at the input image resolution
    overlay: np.ndarray          # HxWx3 uint8 RGB, heatmap blended on the image
    latency_ms: float            # total time of predict() (conversion + model + heatmap)
    latency_model_ms: float = 0.0  # model only (pre-processor + PatchCore), GPU-synchronised
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return "NOK" if self.is_nok else "OK"


def _jet(x: np.ndarray) -> np.ndarray:
    """Jet colormap for x in [0, 1] -> uint8 RGB (no matplotlib needed)."""
    x = np.clip(x, 0.0, 1.0)[..., None]
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.concatenate([r, g, b], axis=-1) * 255).astype(np.uint8)


def to_rgb_array(image: ImageLike) -> np.ndarray:
    """Convert PIL / numpy / path to an HxWx3 uint8 RGB array.

    numpy input is assumed to be RGB (OpenCV users: convert BGR->RGB first).
    Accepted numpy shapes: HxW, HxWx1, HxWx3, HxWx4; dtype uint8, or float in [0, 1].
    """
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB")).copy()
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Unsupported image type: {type(image).__name__}")
    arr = image
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max(initial=0) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    elif not (arr.ndim == 3 and arr.shape[2] == 3):
        raise ValueError(f"Unsupported image shape {image.shape}")
    return np.ascontiguousarray(arr)


class Inspector:
    """PatchCore inspector built from an exported model directory.

    Args:
        model_dir: folder containing ``model.pt`` and ``inspection_config.json``.
        device: ``"auto"`` (CUDA if available, else CPU), ``"cuda"``, ``"cuda:0"`` or ``"cpu"``.
        threshold: optional override of the exported threshold (raw-score units).
        warmup: number of dummy inferences at load time (first CUDA calls are slow).
    """

    def __init__(self, model_dir: str | Path, device: str = "auto",
                 threshold: float | None = None, warmup: int = 2):
        import torch  # imported here so `--help` stays fast

        self._torch = torch
        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / CONFIG_NAME
        pt_path = self.model_dir / MODEL_NAME
        if not cfg_path.is_file():
            raise FileNotFoundError(f"{cfg_path} not found (export it with the Colab notebook)")
        if not pt_path.is_file():
            raise FileNotFoundError(f"{pt_path} not found (export it with the Colab notebook)")
        self.config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.device = self._pick_device(device)
        self.model = self._load_model(pt_path)
        self.threshold = float(threshold if threshold is not None else self.config["threshold"])
        vis = self.config.get("anomaly_map_vis") or {}
        self.vis_min = float(vis.get("min", 0.0))
        self.vis_max = float(vis.get("max", self.threshold * 1.25))
        if self.vis_max <= self.vis_min:
            self.vis_max = self.vis_min + 1e-6

        log.info("Inspector ready: category=%s device=%s threshold=%.4f",
                 self.category, self.device, self.threshold)
        size = tuple(self.config.get("image_size", (256, 256)))
        for _ in range(max(0, warmup)):
            self._forward(torch.rand(1, 3, *size))

    # ------------------------------------------------------------------ setup
    def _pick_device(self, device: str):
        torch = self._torch
        if device in (None, "", "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA requested but not available (CPU-only torch or driver issue) -> using CPU")
            return torch.device("cpu")
        return dev

    def _load_model(self, pt_path: Path):
        torch = self._torch
        try:
            import anomalib  # noqa: F401  (classes needed to unpickle model.pt)
        except ImportError as e:
            raise ImportError("anomalib must be installed to load model.pt "
                              "(pip install anomalib==2.8.0)") from e
        want = (self.config.get("versions") or {}).get("anomalib")
        if want and want != getattr(anomalib, "__version__", None):
            log.warning("model exported with anomalib %s but %s is installed: loading may fail",
                        want, anomalib.__version__)
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)  # trusted local file
        model = ckpt["model"] if isinstance(ckpt, dict) else ckpt
        if not hasattr(model, "pre_processor") or not hasattr(model, "model"):
            raise TypeError("model.pt does not contain an anomalib AnomalibModule")
        return model.eval().to(self.device)

    # -------------------------------------------------------------- inference
    @property
    def category(self) -> str:
        return str(self.config.get("category", "?"))

    def _sync(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def _preprocess(self, x):
        """Resize + ImageNet normalisation, exactly as during training.

        anomalib 2.8's ``PreProcessor.forward()`` applies ``export_transform``: a copy of the
        transform with ``Resize(antialias=False)`` (made for ONNX export). The memory bank was
        built with ``pre_processor.transform`` (``antialias=True``). On 900x900 MVTec images the
        non-antialiased path raises good-image scores by ~2-7 points (55 % false rejects at the
        exported threshold instead of 5 %), so use the training transform when it is there.
        """
        pp = self.model.pre_processor
        tf = getattr(pp, "transform", None)
        return tf(x) if tf is not None else pp(x)

    def _forward(self, x):
        """x: 1x3xHxW float in [0,1] (CPU). Returns (raw score, raw map hxw numpy)."""
        torch = self._torch
        with torch.inference_mode():
            x = x.to(self.device, non_blocking=True)
            x = self._preprocess(x)                  # resize (antialiased) + ImageNet normalisation
            out = self.model.model(x)                # PatchcoreModel -> InferenceBatch (raw)
            score = float(out.pred_score.flatten()[0])
            amap = out.anomaly_map.reshape(-1, *out.anomaly_map.shape[-2:])[0]
            return score, amap.float().cpu().numpy()

    def predict(self, image: ImageLike, threshold: float | None = None) -> InspectionResult:
        """Inspect one image (PIL image, RGB numpy array or file path)."""
        torch = self._torch
        t0 = time.perf_counter()
        rgb = to_rgb_array(image)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)

        self._sync()
        t1 = time.perf_counter()
        score, amap_small = self._forward(x)
        self._sync()
        t_model = (time.perf_counter() - t1) * 1000

        h, w = rgb.shape[:2]
        amap = np.asarray(Image.fromarray(amap_small.astype(np.float32))
                          .resize((w, h), Image.BILINEAR), dtype=np.float32)
        overlay = self.make_overlay(rgb, amap)
        thr = float(self.threshold if threshold is None else threshold)
        return InspectionResult(
            score=score, is_nok=bool(score >= thr), threshold=thr, anomaly_map=amap,
            overlay=overlay, latency_ms=(time.perf_counter() - t0) * 1000, latency_model_ms=t_model,
        )

    def make_overlay(self, rgb: np.ndarray, amap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        """Blend a jet heatmap on the image using the fixed (exported) colour scale."""
        norm = (amap - self.vis_min) / (self.vis_max - self.vis_min)
        heat = _jet(norm)
        return (rgb.astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha).astype(np.uint8)


# ---------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="PatchCore OK/NOK inspection of image files")
    p.add_argument("model_dir", help="folder with model.pt + inspection_config.json")
    p.add_argument("images", nargs="+", help="image file(s)")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--threshold", type=float, default=None, help="override exported threshold")
    p.add_argument("--save-overlay", metavar="DIR", help="write <name>_overlay.png files here")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")

    insp = Inspector(a.model_dir, device=a.device, threshold=a.threshold)
    print(f"category={insp.category} device={insp.device} threshold={insp.threshold:.4f}")
    out_dir = Path(a.save_overlay) if a.save_overlay else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.images:
        r = insp.predict(path)
        print(f"{path}: score={r.score:.4f} verdict={r.verdict} "
              f"latency={r.latency_ms:.1f} ms (model {r.latency_model_ms:.1f} ms)")
        if out_dir:
            Image.fromarray(r.overlay).save(out_dir / f"{Path(path).stem}_overlay.png")


if __name__ == "__main__":
    main()
