# Visual inspection station - AI / vision part

PatchCore (anomalib) learns what a **good** part looks like, scores every new image, and the
OK/NOK verdict is sent to the CODESYS soft PLC over OPC UA (`PlcLink`), which drives the
Factory I/O line (pusher ejects NOK parts).

```
Colab (T4)                          Windows PC (RTX 2050)
-----------                         -----------------------------------------------
phase1_patchcore_colab.ipynb  -->   models/export_bottle/{model.pt, inspection_config.json}
  train + evaluate + export            |
                                       v
                                    vision/inspector.py  (Inspector.predict -> score, heatmap)
                                       |
                                    app/streamlit_app.py --> app/plc_bridge.py --> plc_link.py
                                                                       (OPC UA) --> CODESYS --> Factory I/O
```

## Folder layout

Vision side of the repository. The PLC program, the Factory I/O scene and the full layout are described in
[README.md](README.md).

```
<project root>/
├── phase1_patchcore_colab.ipynb   # Phase 1: train/evaluate/export in Google Colab
├── scripts/
│   └── phase1_train.py            # Phase 1 locally (same logic as the notebook)
├── vision/
│   ├── __init__.py
│   └── inspector.py               # Inspector + InspectionResult + CLI
├── app/
│   ├── streamlit_app.py           # upload UI, PLC panel, history, line simulation
│   └── plc_bridge.py              # persistent asyncio loop thread around PlcLink
├── plc_link.py                    # OPC UA client (PlcLink), imported by the app
├── tools/                         # OPC UA diagnostics: run_endpoints.bat, run_plc_link.bat (keyboard test)
├── models/
│   └── bottle/                    # written by scripts/phase1_train.py (a Colab zip gives export_bottle/)
│       ├── model.pt               # not in git (~231 MB): regenerate it
│       └── inspection_config.json
├── tests/
│   ├── make_synthetic_dataset.py  # tiny fake MVTec-style dataset (offline smoke test)
│   ├── test_plc_bridge.py         # bridge tests: fake PlcLink + real PlcLink vs fake OPC UA server
│   └── test_streamlit_app.py      # headless Streamlit test with a fake PLC
├── requirements.txt
└── README_vision.md
```

`plc_link.py` is **imported, not copied**: it sits in the project root and the app imports it from there.
To use another copy, set `PLC_LINK_DIR` to its folder. Its `certs/` folder (the OPC UA client certificate and
private key, never committed) is created next to `plc_link.py`. Keep the file in the project root, otherwise
it creates a new certificate that CODESYS does not trust yet.

## Dataset and licence

MVTec AD (default category `bottle`), downloaded per category from the official MVTec page.
Licence: **CC BY-NC-SA 4.0** - non-commercial use only, give attribution, share derivatives
under the same licence. Cite: P. Bergmann et al., *MVTec AD - A Comprehensive Real-World Dataset
for Unsupervised Anomaly Detection*, CVPR 2019. Do not redistribute the images or a model trained
on them commercially.

## 1. Phase 1 - Google Colab

1. Open `phase1_patchcore_colab.ipynb` in Colab (`File > Upload notebook`).
2. `Runtime > Change runtime type > T4 GPU`.
3. `Runtime > Run all`. Restart the session if Colab asks after the `pip install`, then run all again.
4. To change the category, edit `CATEGORY` in step 3 (e.g. `"screw"`). For speed, uncomment the
   `resnet18` lines.
5. The last cells print the results table and download `export_<category>.zip`.

Threshold: the notebook exports a **good-only** threshold = 99th percentile of the raw scores of
held-out good images (MVTec `test/good` is used as that held-out set - see the caveat in the
notebook). anomalib's adaptive F1 threshold (computed with defective images) is reported only for
comparison (`anomalib_adaptive_threshold_raw` in the JSON).

### 1b. Phase 1 locally instead of Colab (what this PC uses)

```powershell
.\.venv\Scripts\python.exe scripts\phase1_train.py            # bottle, WideResNet50, CUDA if available
```

Same steps as the notebook. It downloads `datasets\MVTecAD\bottle`, trains, evaluates, writes heatmaps to
`results\heatmaps\` and metrics to `results\phase1_bottle.json`, and exports to **`models\bottle\`**. Results: `RESULTS.md`.
Options: `--backbone resnet18`, `--coreset-ratio 0.05`, `--train-batch/--eval-batch`, `--device cpu`, `--category screw`.

## 2. Copy the model to the PC (Colab only)

Unzip `export_bottle.zip` into the `models\` folder of the project root, giving
`models\export_bottle\model.pt` and `inspection_config.json`. Not needed after a local run of
`scripts\phase1_train.py`, which writes `models\bottle\` directly.

## 3. Windows venv (Python 3.12)

In PowerShell, from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 1) PyTorch with CUDA FIRST (otherwise pip installs a CPU-only torch)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
#    CUDA 13 wheels need a recent NVIDIA driver (580 or newer). With an older driver, or if pip finds
#    no matching version, use cu126 instead (...whl/cu126), or copy the exact command given by the
#    selector on https://pytorch.org/get-started/locally/ (Windows / Pip / CUDA).

# 2) everything else
python -m pip install -r requirements.txt

# 3) check the GPU is seen
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

The RTX 2050 (4 GB) is enough for inference (the model is ~100-300 MB). The Intel UHD GPU is not
used by PyTorch; if CUDA is not available the app falls back to CPU (slower, ~0.3-1 s/image).

## 4. Run

Command-line test of the model:

```powershell
python -m vision.inspector models\bottle datasets\MVTecAD\bottle\test\broken_large\000.png --save-overlay out
```

prints `score=... verdict=OK/NOK latency=... ms`.

Upload interface:

```powershell
streamlit run app/streamlit_app.py
```

* Sidebar: model folder, PLC URL / user / password, **Secure** (keep it ticked for CODESYS SP22),
  *Connect PLC*, *Send verdicts to PLC* (leave off to work offline), threshold slider (default =
  exported threshold).
* Tab **Inspect images**: upload one or more images, or point to a local folder and pick files, then
  click *Inspect*. Each image shows the heatmap, score, OK/NOK and latency; with the PLC toggle on,
  the verdict is sent and the PLC acknowledgement is shown.
* **PLC live status**: `xVisionFault` and counters (refresh button or 2 s auto-refresh), counter reset.
* Tab **Simulate the line**: one image of a folder every N seconds (parts on the conveyor).
* Tab **History**: score-over-time chart with the threshold line, table, CSV download.

Typical demo order: start CODESYS (login + run) and Factory I/O, start the app, *Connect PLC*,
wait ~2 s (the PLC must see the heartbeat), switch on *Send verdicts*, then simulate the line with
a folder mixing `good` and defective images.

How the asyncio part works: `PlcLink` needs a long-lived event loop (its heartbeat task toggles
`xHeartbeat` every 0.5 s). Streamlit re-runs the script on every click, so `app/plc_bridge.py` runs
**one** event loop forever in a background thread (kept with `st.cache_resource`), creates PlcLink
inside it, and the app submits coroutines with `asyncio.run_coroutine_threadsafe`. The heartbeat
therefore keeps running between clicks. *Disconnect* (or stopping Streamlit) cancels the heartbeat
and closes the OPC UA session.

## 5. Tests (no PLC, no GPU needed)

```powershell
python tests\test_plc_bridge.py                                   # fake PlcLink + real PlcLink vs a fake OPC UA server
python tests\test_streamlit_app.py models\bottle datasets\MVTecAD\bottle\test   # headless app, fake PLC

# CPU smoke test of the whole train -> export -> inspect path on a tiny synthetic dataset
python tests\make_synthetic_dataset.py C:\tmp\synthetic
python scripts\phase1_train.py --device cpu --backbone resnet18 --image-size 128 128 --data-root C:\tmp\synthetic --out-dir C:\tmp\synth_results --models-dir C:\tmp\synth_models
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is False | CPU-only torch got installed. `python -m pip uninstall torch torchvision`, reinstall with the `--index-url .../cu130` (or cu126) command. Update the NVIDIA driver. |
| `ModuleNotFoundError: anomalib...` / `AttributeError` while loading `model.pt` | anomalib version differs from Colab. Install exactly `anomalib==2.8.0` on both sides, re-export if you changed it. |
| `model.pt not found` | The model folder must directly contain `model.pt` and `inspection_config.json` (check you did not get `export_bottle\export_bottle\`). |
| `plc_link.py not found` | Keep `plc_link.py` in the project root (next to `app/`), or `set PLC_LINK_DIR=C:\path\to\folder`. |
| Connection refused / `BadSecurityChecksFailed` | In CODESYS: *Security Screen > Devices*, move the `vision-plclink` certificate to *Trusted*; check user/password; keep *Secure* ticked (SP22 has no unencrypted endpoint). `tools\run_endpoints.bat` lists the policies the server offers. |
| `GVL_Vision not found` | Tick `GVL_Vision` in the Symbol Configuration, build, login with download. |
| Verdict "NO" (not acknowledged) | PLC not in RUN, FIFO full, or `xVisionFault` still TRUE: wait ~2 s after connecting so the PLC sees the heartbeat. |
| `xVisionFault` goes TRUE while the app is open | Heartbeat stopped: the Streamlit server was stopped or the PC went to sleep. Reconnect. |
| Good MVTec images score ~2-7 points higher than in training (many false rejects) | anomalib 2.8's `pre_processor.forward()` resizes without antialiasing (ONNX variant), unlike training. `Inspector` therefore uses `pre_processor.transform` (antialiased). Keep that if you edit `inspector.py`. |
| Every good image is NOK on your own photos | The model only knows MVTec images. Lighting/camera/background differ: retrain with your own good images and recompute the threshold. |
| Too many false rejects / escapes | Move the threshold slider and watch the history chart; then retrain/export with a larger held-out good set. |
| Colab: `RecursionError` in the progress bar | Already avoided (TQDM bar); if it happens, add `enable_progress_bar=False` to `Engine(...)`. |
| Colab download of the zip is slow | Use the Google Drive lines in the last export cell. |
| Out of GPU memory on the RTX 2050 | Close other GPU apps; or export a `resnet18` model; or select `cpu` in the sidebar. |
