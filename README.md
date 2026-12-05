
# Real-time visual inspection station — AI + PLC + digital twin
https://github.com/user-attachments/assets/67657662-e01e-4de5-8463-ebe416e7dd59

An inspection station that runs from image to actuator: an anomaly-detection model decides whether each part
is **OK** or **NOK**, a **CODESYS PLC** (Ladder) tracks the part along the line, and the pusher of a
**Factory I/O** simulated conveyor ejects the bad ones. The model is trained on **good parts only**: it never
sees a defect during training.

![Heatmaps on MVTec AD bottle](results/heatmaps/grid.png)

## Results (Phase 1 — PatchCore on MVTec AD *bottle*)

| Backbone | Image AUROC | Pixel AUROC | Latency mean / p95 | Escape rate | False-reject rate |
|---|---|---|---|---|---|
| WideResNet50 (layer2+3, coreset 10 %) | **1.000** | **0.986** | **66 / 74 ms** (RTX 2050) | 0 % (0/63) | 5 % (1/20)* |

\* The threshold is the 99th percentile of good-image scores only; on MVTec the same 20 good test images set it
and measure the false-reject rate, so that figure is fixed by construction. Details and caveats: [RESULTS.md](RESULTS.md).

## Architecture

```
 Image (upload / camera)                       CODESYS Control Win (soft PLC, Ladder, 20 ms scan)
        │                                        ┌──────────────────────────────────────────┐
        ▼                                        │ watchdog · handshake · FIFO part tracking │
 PatchCore (anomalib) ── verdict ──OPC UA──────► │ indexing gate · reject cycle · counters   │
 Streamlit app          (encrypted, user/pass)   └───────────────┬──────────────────────────┘
        ▲                                                         │ Modbus TCP (127.0.0.1:502)
        └──────────── counters / status ◄────────────────────────┘
                                                 Factory I/O scene: emitter, 2 conveyors,
                                                 2 sensors, pusher + limit switches, removers
```

* **Python → PLC (OPC UA, port 4840):** `xVerdictNOK`, `xNewPart`, `xHeartbeat`, `xReset`; the PLC answers
  `xAck`, `xVisionFault` and counters. Request / acknowledge handshake, heartbeat every 0.5 s.
* **PLC ↔ Factory I/O (Modbus TCP):** 4 discrete inputs (sensors and pusher limits), 4 coils (2 conveyors, pusher, emitter).
* **Fail-safe by design:** no heartbeat for 2 s, or a box arriving with no verdict → the box is rejected.
* **Part tracking:** a 16-slot FIFO (`FB_FifoBool`) applies the *n*-th verdict to the *n*-th box at the pusher.

## Repository layout

| Path | Content |
|---|---|
| `app/` | Streamlit interface: upload images, heatmap + verdict, send to PLC, live counters, history, line simulation |
| `vision/inspector.py` | Local inference on the exported PatchCore model |
| `scripts/phase1_train.py` | Download MVTec AD, train PatchCore, evaluate, export (`models/<category>/`) |
| `phase1_patchcore_colab.ipynb` | Same pipeline as a Colab notebook |
| `plc_link.py` | OPC UA client (`PlcLink`): handshake, heartbeat, encrypted connection |
| `tools/` | OPC UA diagnostics: list the server's security policies (`run_endpoints.bat`), keyboard test of the PLC loop without the AI (`run_plc_link.bat`) |
| `plc/` | PLC program: `InspectionStation.project` (CODESYS V3.5 SP22), `InspectionStation.xml` (PLCopenXML export, readable without CODESYS), `.st` sources, ST reference of the first version |
| `factoryio/` | Factory I/O scene |
| `tests/` | Synthetic dataset and tests of the PLC bridge and app |
| `RESULTS.md`, `results/` | Metrics, heatmaps, score histogram |
| `README_vision.md` | Detailed setup and troubleshooting for the vision side |

## Stack

PatchCore (anomalib 2.8, PyTorch, CUDA) · Streamlit · CODESYS V3.5 SP22 (IEC 61131-3 Ladder + ST) ·
OPC UA (asyncua, Basic256Sha256 / AES policies) · Modbus TCP · Factory I/O

## Run it

1. **Model:** create the venv (Python 3.12), install PyTorch with CUDA, then `python -m pip install -r requirements.txt`.
   Train and export: `python scripts/phase1_train.py` (downloads MVTec *bottle*, writes `models/bottle/`).
2. **PLC:** open `plc/InspectionStation.project` in CODESYS SP22, create the OPC UA server certificate
   (*Security Screen*), log in, download, run.
3. **Factory I/O:** open `factoryio/inspection_station.factoryio`, driver *Modbus TCP/IP Server* on
   127.0.0.1:502, slave ID matching the CODESYS server device, then Play.
4. **App:** `streamlit run app/streamlit_app.py`, connect with *Secure* on, trust the `vision-plclink`
   certificate in CODESYS the first time.

## Lessons learned

- **Factory I/O must listen on 127.0.0.1, not on the Wi-Fi IP.** CODESYS connects to 127.0.0.1:502. A server bound
  to the Wi-Fi address refuses that connection, and the Wi-Fi address changes from one network to the next.
- **The Modbus Unit ID in CODESYS must match Factory I/O's Slave ID**, otherwise no I/O is exchanged.
- **CODESYS SP22's OPC UA server only offers encrypted endpoints.** It needs a server certificate (*Security
  Screen*), and the client certificate (`vision-plclink`) must be moved to *Trusted* once.
- **The emitter timing must give exactly one box per accepted verdict.** Otherwise boxes and verdicts drift apart
  in the FIFO, and parts are sorted with another part's verdict.
- **Inference must resize exactly like training.** anomalib 2.8's `pre_processor.forward()` resizes without
  antialiasing (an ONNX-export variant). That raised good-part scores and would have rejected 55 % of good bottles.
  `vision/inspector.py` uses the training transform instead.
- **Streamlit reruns the whole script on every click,** so the OPC UA session and its heartbeat live in a persistent
  asyncio thread (`app/plc_bridge.py`). Otherwise the PLC watchdog would trip between clicks.

Vision-side setup and troubleshooting: [README_vision.md](README_vision.md).

## Roadmap

- [x] PLC chain: Ladder program, FIFO tracking, watchdog, OPC UA + Modbus, Factory I/O twin
- [x] Phase 1: PatchCore validated on MVTec AD
- [x] Upload interface linked to the PLC
- [ ] PLC interlock "one part in the line at a time" + emitter confirmation sensor
- [ ] Own dataset (webcam, fixed lighting) and real-time camera trigger
- [ ] Supervision: drift monitoring and alerts (n8n)
- [ ] 90-second demo video

## Credits

Dataset: **MVTec AD**, Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly
Detection*, CVPR 2019, licensed CC BY-NC-SA 4.0. The dataset and the trained weights are not included: regenerate
them with `scripts/phase1_train.py`. The example images in `results/heatmaps/` are derived from MVTec AD and remain
under CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike). Method: Roth et al., *Towards Total
Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022, via [anomalib](https://github.com/open-edge-platform/anomalib).

Author: Mokhtar Ben Jemaa — engineering student, Industrial Computing & Automation, INSAT (Tunisia).
