"""Visual-inspection station - upload interface + PLC link.

    streamlit run app/streamlit_app.py

Images -> PatchCore (vision.inspector) -> OK/NOK -> optional verdict to the CODESYS
PLC over OPC UA (PlcLink, through app/plc_bridge.py).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for p in (PROJECT_ROOT, APP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from plc_bridge import PlcBridge  # noqa: E402

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

st.set_page_config(page_title="Visual inspection station", layout="wide")


# ----------------------------------------------------------------- resources
@st.cache_resource
def get_bridge() -> PlcBridge:
    """One background asyncio loop + PlcLink per Streamlit server process."""
    return PlcBridge()


@st.cache_resource(show_spinner="Loading PatchCore model...")
def load_inspector(model_dir: str, device: str):
    from vision.inspector import Inspector
    return Inspector(model_dir, device=device)


def default_model_dir() -> str:
    # models/<category>/ (local training script) or models/export_<category>/ (Colab zip)
    found = sorted((PROJECT_ROOT / "models").glob("*/inspection_config.json"))
    return str(found[0].parent if found else PROJECT_ROOT / "models" / "bottle")


def list_images(folder: str, limit: int = 2000) -> list[Path]:
    f = Path(folder).expanduser()
    if not folder or not f.is_dir():
        return []
    files = [p for p in sorted(f.rglob("*")) if p.suffix.lower() in IMAGE_EXT and p.is_file()]
    return files[:limit]


# ------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("history", [])          # list of dict rows
ss.setdefault("last_batch", [])       # results shown in the Inspect tab
ss.setdefault("sim_running", False)
ss.setdefault("sim_files", [])
ss.setdefault("sim_idx", 0)
ss.setdefault("sim_last", None)

bridge = get_bridge()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Model")
    model_dir = st.text_input("Model folder", value=default_model_dir(),
                              help="Folder with model.pt + inspection_config.json (unzipped from Colab)")
    device = st.selectbox("Device", ["auto", "cuda", "cpu"], index=0,
                          help="auto = NVIDIA GPU if PyTorch sees it, otherwise CPU")

    st.header("PLC (OPC UA)")
    plc_url = st.text_input("Server URL", value="opc.tcp://localhost:4840")
    plc_user = st.text_input("User", value="")
    plc_pwd = st.text_input("Password", value="", type="password")
    plc_secure = st.checkbox("Secure (Sign & Encrypt)", value=True,
                             help="CODESYS SP22 only offers encrypted endpoints")
    c1, c2 = st.columns(2)
    if c1.button("Connect PLC", width="stretch"):
        with st.spinner("Connecting..."):
            try:
                bridge.connect(plc_url, plc_user, plc_pwd, plc_secure)
                st.toast("PLC connected")
            except Exception as e:
                st.error(f"Connection failed: {e}")
    if c2.button("Disconnect", width="stretch", disabled=not bridge.connected):
        bridge.disconnect()
        st.toast("PLC disconnected")
    if bridge.connected:
        st.success(f"Connected to {bridge.params.get('url')}")
    else:
        st.info("PLC not connected (offline mode)")
    send_to_plc = st.toggle("Send verdicts to PLC", value=False,
                            help="Off = the app works fully offline")

# ------------------------------------------------------------- model loading
inspector, model_error = None, None
try:
    inspector = load_inspector(model_dir, device)
except Exception as e:
    model_error = f"{type(e).__name__}: {e}"

with st.sidebar:
    st.header("Decision")
    if inspector is not None:
        cfg = inspector.config
        exp_thr = float(cfg["threshold"])
        stats = cfg.get("score_stats") or {}
        hi = max(v for v in [exp_thr * 2, stats.get("bad_max") or 0, stats.get("good_max") or 0] if v is not None)
        threshold = st.slider("Threshold (raw score)", 0.0, float(round(hi * 1.2, 3)), exp_thr,
                              step=float(max(hi / 500, 1e-4)), format="%.4f",
                              help=f"Exported good-only threshold = {exp_thr:.4f} ({cfg.get('threshold_method', '')})")
        st.caption(f"Category **{inspector.category}** · device **{inspector.device}** · "
                   f"image AUROC {cfg.get('metrics', {}).get('image_auroc', float('nan')):.3f}")
    else:
        threshold = None

st.title("Visual inspection station")


# ---------------------------------------------------------------- PLC panel
def plc_panel():
    cols = st.columns([1, 1, 1, 1, 1, 1, 1.2])
    if not bridge.connected:
        cols[0].caption("PLC offline")
        return
    try:
        s = bridge.status()
    except Exception as e:
        st.warning(f"status() failed: {e}")
        return
    fault = bool(s.get("xVisionFault"))
    cols[0].metric("Vision fault", "FAULT" if fault else "ok")
    for col, key, label in zip(cols[1:6], ["iCountOK", "iCountNOK", "iCountFailSafe", "iQueueLen", "iPending"],
                               ["OK", "NOK", "Fail-safe", "Queue", "Pending"]):
        col.metric(label, s.get(key, "-"))
    cols[6].caption(f"updated {datetime.now():%H:%M:%S}")


with st.expander("PLC live status", expanded=bridge.connected):
    b1, b2, b3 = st.columns([1, 1, 3])
    b1.button("Refresh")
    auto_refresh = b2.checkbox("Auto (2 s)", value=False)
    if b3.button("Reset PLC counters", disabled=not bridge.connected):
        try:
            bridge.reset()
            st.toast("Counters and queue reset")
        except Exception as e:
            st.error(f"reset failed: {e}")
    st.fragment(run_every=2.0 if (auto_refresh and bridge.connected) else None)(plc_panel)()

if inspector is None:
    st.error(f"Model not loaded from `{model_dir}`: {model_error}")
    st.stop()


# --------------------------------------------------------------- inspection
def inspect_and_send(name: str, image: Image.Image, source: str) -> dict:
    """Run the model, optionally send the verdict to the PLC, append to history."""
    res = inspector.predict(image, threshold=threshold)
    ack = "offline"
    if send_to_plc:
        if not bridge.connected:
            ack = "not connected"
        else:
            try:
                ack = "yes" if bridge.send_verdict(res.is_nok) else "NO"
            except Exception as e:
                ack = f"error: {e}"
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "source": source, "file": name,
           "score": round(res.score, 5), "threshold": round(res.threshold, 5), "verdict": res.verdict,
           "ack": ack, "latency_ms": round(res.latency_ms, 1)}
    ss.history.append(row)
    return {"row": row, "image": np.asarray(image.convert("RGB")), "overlay": res.overlay}


def show_result(item: dict, width: int = 300):
    r = item["row"]
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.image(item["image"], caption=r["file"], width=width)
    c2.image(item["overlay"], caption="anomaly heatmap", width=width)
    with c3:
        if r["verdict"] == "NOK":
            st.error("NOK - reject")
        else:
            st.success("OK - accept")
        st.metric("Score", f"{r['score']:.4f}", delta=f"{r['score'] - r['threshold']:+.4f} vs thr.",
                  delta_color="inverse")
        st.write(f"Latency: **{r['latency_ms']:.0f} ms**")
        if r["ack"] == "yes":
            st.write("PLC: acknowledged")
        elif r["ack"] == "offline":
            st.caption("PLC: not sent (offline mode)")
        else:
            st.warning(f"PLC: {r['ack']}")
    st.divider()


tab_inspect, tab_sim, tab_hist = st.tabs(["Inspect images", "Simulate the line", "History"])

with tab_inspect:
    up_col, dir_col = st.columns(2)
    with up_col:
        uploads = st.file_uploader("Upload image(s)", type=[e[1:] for e in IMAGE_EXT], accept_multiple_files=True)
        if st.button(f"Inspect {len(uploads or [])} uploaded image(s)", disabled=not uploads):
            batch = []
            for f in uploads:
                try:
                    batch.append(inspect_and_send(f.name, Image.open(f), "upload"))
                except Exception as e:
                    st.error(f"{f.name}: {e}")
            ss.last_batch = batch
    with dir_col:
        folder = st.text_input("...or a local test-images folder", value="",
                               placeholder=r"C:\datasets\MVTecAD\bottle\test")
        files = list_images(folder)
        if folder and not files:
            st.caption("No images found in this folder.")
        if files:
            labels = [str(p.relative_to(Path(folder).expanduser())) for p in files]
            chosen = st.multiselect(f"{len(files)} images found - pick some", labels, max_selections=50)
            if st.button(f"Inspect {len(chosen)} selected", disabled=not chosen):
                batch = []
                for lab in chosen:
                    try:
                        batch.append(inspect_and_send(lab, Image.open(Path(folder).expanduser() / lab), "folder"))
                    except Exception as e:
                        st.error(f"{lab}: {e}")
                ss.last_batch = batch
    if send_to_plc and not bridge.connected:
        st.warning("'Send verdicts to PLC' is on but the PLC is not connected.")
    for item in ss.last_batch:
        show_result(item)


# ---------------------------------------------------------- line simulation
def sim_step():
    if ss.sim_running and ss.sim_idx < len(ss.sim_files):
        path = ss.sim_files[ss.sim_idx]
        ss.sim_idx += 1
        try:
            ss.sim_last = inspect_and_send(Path(path).name, Image.open(path), "simulation")
        except Exception as e:
            st.error(f"{path}: {e}")
        if ss.sim_idx >= len(ss.sim_files):
            ss.sim_running = False
            st.rerun(scope="app")      # stop the timer, refresh history
    st.progress(ss.sim_idx / max(1, len(ss.sim_files)),
                text=f"part {ss.sim_idx} / {len(ss.sim_files)}" + (" - running" if ss.sim_running else ""))
    if ss.sim_last is not None:
        show_result(ss.sim_last, width=260)


with tab_sim:
    st.write("Sends the images of a folder one by one, like parts arriving on the conveyor. "
             "Each verdict is sent to the PLC if the toggle in the sidebar is on.")
    s1, s2, s3 = st.columns([3, 1, 1])
    sim_folder = s1.text_input("Folder", value="", key="sim_folder", placeholder=r"C:\datasets\MVTecAD\bottle\test")
    period = s2.number_input("Period (s)", min_value=0.5, max_value=60.0, value=3.0, step=0.5)
    shuffle = s3.checkbox("Shuffle", value=True)
    sim_files = list_images(sim_folder)
    st.caption(f"{len(sim_files)} images found" if sim_folder else "Choose a folder")
    g1, g2 = st.columns(2)
    if g1.button("Start", disabled=ss.sim_running or not sim_files, type="primary"):
        files = [str(p) for p in sim_files]
        if shuffle:
            np.random.default_rng().shuffle(files)
        ss.sim_files, ss.sim_idx, ss.sim_running, ss.sim_last = files, 0, True, None
    if g2.button("Stop", disabled=not ss.sim_running):
        ss.sim_running = False
    st.fragment(run_every=float(period) if ss.sim_running else None)(sim_step)()


# ------------------------------------------------------------------ history
with tab_hist:
    if not ss.history:
        st.info("No inspection yet.")
    else:
        df = pd.DataFrame(ss.history)
        n_nok = int((df.verdict == "NOK").sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Inspections", len(df))
        m2.metric("NOK", n_nok)
        m3.metric("Mean latency (ms)", f"{df.latency_ms.mean():.0f}")
        m4.metric("PLC acks", int((df.ack == "yes").sum()))

        chart_df = df.reset_index(names="n")
        line = alt.Chart(chart_df).mark_line(color="#888").encode(x=alt.X("n:Q", title="inspection #"),
                                                                  y=alt.Y("score:Q", title="raw anomaly score"))
        pts = alt.Chart(chart_df).mark_circle(size=60).encode(
            x="n:Q", y="score:Q",
            color=alt.Color("verdict:N", scale=alt.Scale(domain=["OK", "NOK"], range=["#2e7d32", "#c62828"])),
            tooltip=["time", "file", "score", "verdict", "ack"])
        rule = alt.Chart(pd.DataFrame({"thr": [threshold]})).mark_rule(strokeDash=[6, 4], color="black").encode(y="thr:Q")
        st.altair_chart((line + pts + rule).properties(height=280), width="stretch")
        st.caption("Dashed line = current threshold.")

        st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        h1.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name=f"inspections_{datetime.now():%Y%m%d_%H%M%S}.csv", mime="text/csv")
        if h2.button("Clear history"):
            ss.history, ss.last_batch = [], []
            st.rerun()
