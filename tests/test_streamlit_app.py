"""Headless test of app/streamlit_app.py with Streamlit's AppTest.

    python tests/test_streamlit_app.py MODEL_DIR IMAGE_FOLDER

Uses a fake PlcLink (no PLC needed): the cached PlcBridge is created with a fake
factory before the app script runs.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))

from streamlit.testing.v1 import AppTest  # noqa: E402

from test_plc_bridge import FakePlcLink  # noqa: E402

model_dir, img_folder = sys.argv[1], sys.argv[2]
fake_links = []


def factory(**kw):
    fake_links.append(FakePlcLink(**kw))
    return fake_links[-1]


def script():  # executed by AppTest: patch the bridge factory, then run the real app
    import runpy
    import sys as _s
    import plc_bridge
    orig_init = plc_bridge.PlcBridge.__init__

    def patched(self, link_factory=None):
        orig_init(self, link_factory=_s.modules["__fake_factory__"].factory)
    plc_bridge.PlcBridge.__init__ = patched
    runpy.run_path(_s.modules["__fake_factory__"].APP, run_name="__main__")


import types  # noqa: E402

mod = types.ModuleType("__fake_factory__")
mod.factory = factory
mod.APP = str(ROOT / "app" / "streamlit_app.py")
sys.modules["__fake_factory__"] = mod

at = AppTest.from_function(script, default_timeout=120)
at.run()
assert not at.exception, at.exception
at.sidebar.text_input[0].set_value(model_dir).run()
assert not at.exception, at.exception
assert not at.error, [e.value for e in at.error]
print("app loaded, sliders:", [s.label for s in at.sidebar.slider])

# connect fake PLC
at.sidebar.button[0].click().run()
assert not at.exception, at.exception
assert any("Connected" in s.value for s in at.sidebar.success), "not connected"
at.sidebar.toggle[0].set_value(True).run()

# inspect two images from a local folder
folder_input = [t for t in at.text_input if "local test-images" in t.label][0]
folder_input.set_value(img_folder).run()
ms = at.multiselect[0]
opts = ms.options
# one good image + one defective image (any defect folder: "scratch" in the synthetic set,
# "broken_large", "contamination"... in MVTec)
pick = [o for o in opts if "good" in o][:1] + [o for o in opts if "good" not in o][:1]
ms.set_value(pick).run()
[b for b in at.button if b.label.startswith("Inspect") and "selected" in b.label][0].click().run()
assert not at.exception, at.exception
verdicts = [e.value for e in at.error] + [s.value for s in at.success]
print("verdict badges:", [v for v in verdicts if "OK" in v])
assert any("NOK" in v for v in verdicts) and any(v.startswith("OK") for v in verdicts)
link = fake_links[-1]
st = link.counts
assert st["iCountOK"] == 1 and st["iCountNOK"] == 1, st
print("fake PLC counters after 2 inspections:", st)

# line simulation: start (first part processed immediately)
sim_folder = [t for t in at.text_input if t.key == "sim_folder"][0]
sim_folder.set_value(img_folder).run()
[b for b in at.button if b.label == "Start"][0].click().run()
assert not at.exception, at.exception
assert at.session_state["sim_running"] and at.session_state["sim_idx"] == 1
[b for b in at.button if b.label == "Stop"][0].click().run()
assert not at.session_state["sim_running"]

hist = at.session_state["history"]
print("history rows:", len(hist), "acks:", [h["ack"] for h in hist])
assert len(hist) == 3 and all(h["ack"] == "yes" for h in hist)

# disconnect cleanly
[b for b in at.sidebar.button if b.label == "Disconnect"][0].click().run()
assert not at.exception, at.exception
beats = link.beats
import time  # noqa: E402
time.sleep(0.3)
assert link.beats == beats, "heartbeat still running after disconnect"
print("STREAMLIT APP TEST PASSED")
