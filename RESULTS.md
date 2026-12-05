# Phase 1 results - PatchCore on MVTec AD (local run)

Produced by `scripts/phase1_train.py` on the station PC (Windows 11, NVIDIA GeForce RTX 2050 4 GB,
anomalib 2.8.0, torch 2.14.1+cu130, Python 3.12.1). Raw numbers: `results/phase1_bottle.json`;
full log: `results/phase1_train.log`.

| category | backbone | image AUROC | pixel AUROC | latency mean / p95 (device) | threshold (raw, good-only) | escape rate | false-reject rate |
|---|---|---|---|---|---|---|---|
| bottle | wide_resnet50_2 (layer2+layer3, coreset 10 %) | 1.0000 | 0.9857 | 66.1 / 73.8 ms (RTX 2050, CUDA) | 28.382 | 0.0 % (0/63) | 5.0 % (1/20) |

* **Threshold** = 99th percentile of the raw PatchCore scores of the 20 MVTec `test/good` images.
  Raw score range: good 21.07 - 28.44, defective 38.02 - 75.99. So there is a clear gap between the two classes.
* **Escape rate** = defective parts scored below the threshold (accepted as OK).
  **False-reject rate** = good parts scored at or above the threshold (ejected by the pusher).
* For comparison only: anomalib's adaptive F1 threshold is 38.024 (raw). It gives 1.6 % escape (1/63) and 0 % false
  reject. It was chosen using the defective images, so it is not used for decisions.
* **Latency** = one image at a time (batch 1). Each run covers transfer to the GPU, antialiased resize to 256x256,
  ImageNet normalisation and PatchCore, synchronised with `torch.cuda.synchronize()`. Measured over 83 images after
  10 warm-up runs. Image decoding from disk and drawing the heatmap are not included. The app reports end-to-end
  time, which is higher.
* Training: 209 `train/good` images, a single pass + coreset subsampling. It took 230 s, and the memory bank is
  21 401 x 1536 patches. Peak GPU memory was 2.6 GB allocated (3.3 GB reserved), so the paper-default
  WideResNet50 fits in 4 GB with train batch 8 / eval batch 4 and needed no fallback to resnet18.
* Heatmaps of 8 test images (4 good, 4 defective) are in `results/heatmaps/` (`grid.png` + one file per image),
  with the same fixed colour scale as the app. The score histogram is `results/score_histogram_bottle.png`.
* Scores, threshold and latency are computed with exactly the inference path of `vision/inspector.py`:
  full-resolution image -> `pre_processor.transform` (Resize with antialiasing) -> PatchCore. anomalib 2.8's
  `pre_processor.forward()` resizes *without* antialiasing (an ONNX-export variant). That does not match the
  memory bank, and it would have given a 55 % false-reject rate at this threshold.

## Caveat on the threshold

MVTec AD has no separate validation set of good images, so **the threshold was computed from the MVTec `test/good`
images, and the same 20 images are then used to report the false-reject rate**. That FRR is therefore not an
independent measurement: it is fixed by construction. With 20 images the 99th percentile falls between the two highest
good scores, so exactly one good image (5 %) ends up above it. The 0 % escape rate is a fair measurement, because the
defective images played no part in choosing the threshold. Still, 63 images are a small sample. On the real station,
set the threshold from a separate batch of good parts (e.g. 100+ photos) that is used for nothing else. Then measure
FRR and escape rate on other images. The model only knows MVTec bottle photos: your own camera, lighting and parts
need retraining.

Dataset: MVTec AD (CC BY-NC-SA 4.0, non-commercial). Bergmann et al., *MVTec AD - A Comprehensive Real-World Dataset
for Unsupervised Anomaly Detection*, CVPR 2019.
