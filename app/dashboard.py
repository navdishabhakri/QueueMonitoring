"""Interactive queue analytics dashboard.   Run:  streamlit run app/dashboard.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from queue_analytics import analyze_tracks, load_config  # noqa: E402
from queue_analytics.io import load_tracks  # noqa: E402
from queue_analytics.plots import plot_queue_timeline, plot_trajectories  # noqa: E402
from queue_analytics.simulation import ScenarioConfig, apply_dropouts, simulate  # noqa: E402
from queue_analytics.validation import evaluate_against_ground_truth  # noqa: E402
from queue_analytics.zones import Zones  # noqa: E402

st.set_page_config(page_title="Retail Queue Analytics", layout="wide")
st.title("Retail Queue Analytics")
st.caption("Trajectory-based queue length, waiting time and abandonment "
           "(QueueMonitoring - Phases 8-9)")

cfg = load_config(ROOT / "configs" / "default.yaml")

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Data source")
source = st.sidebar.radio("Tracks from", ["Simulated scenario", "Upload MOT-format file"])

sim = None
if source == "Simulated scenario":
    seed = st.sidebar.number_input("Random seed", 0, 9999, 0)
    n_cust = st.sidebar.slider("Customers joining the queue", 4, 30, 14)
    p_ab = st.sidebar.slider("Abandonment probability", 0.0, 0.8, 0.25, 0.05)
    drop = st.sidebar.slider("Missed-detection rate (events / s / person)", 0.0, 0.3, 0.0, 0.01)

    @st.cache_data(show_spinner="Simulating...")
    def _simulate(seed, n_cust, p_ab, drop):
        s = simulate(ScenarioConfig(seed=int(seed), n_customers=n_cust, abandon_prob=p_ab,
                                    duration_s=150 if n_cust <= 16 else 220,
                                    last_arrival_margin_s=40 if n_cust <= 16 else 55))
        s.tracks = apply_dropouts(s.tracks, drop, (0.2, 0.6), s.config.fps, int(seed))
        return s

    sim = _simulate(seed, n_cust, p_ab, drop)
    tracks = sim.tracks
else:
    up = st.sidebar.file_uploader("Tracks (.txt / .csv)", type=["txt", "csv"])
    cfg.fps = st.sidebar.number_input("Video FPS", 1.0, 120.0, 25.0)
    st.sidebar.markdown("Zone polygons (pixel coordinates)")
    q_txt = st.sidebar.text_area("Queue polygon", json.dumps(cfg.zones.queue_polygon))
    s_txt = st.sidebar.text_area("Service polygon", json.dumps(cfg.zones.service_polygon))
    if up is None:
        st.info("Upload a MOT-format tracks file (frame,id,x,y,w,h,conf) from ByteTrack / BoT-SORT, "
                "or switch to the simulated scenario.")
        st.stop()
    try:
        cfg.zones.queue_polygon, cfg.zones.service_polygon = json.loads(q_txt), json.loads(s_txt)
        tracks = load_tracks(up)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read input: {exc}")
        st.stop()

st.sidebar.header("Behaviour rules")
b = cfg.behaviour
b.slow_speed_bh_s = st.sidebar.slider("Stationary below (body-heights/s)", 0.05, 0.6, b.slow_speed_bh_s, 0.01)
b.min_wait_s = st.sidebar.slider("Minimum wait to count (s)", 1.0, 15.0, b.min_wait_s, 0.5)
b.exit_grace_s = st.sidebar.slider("Exit grace (s)", 0.2, 3.0, b.exit_grace_s, 0.1)
b.lost_timeout_s = st.sidebar.slider("Track-lost timeout (s)", 0.5, 6.0, b.lost_timeout_s, 0.5)

try:
    cfg.validate()
    result = analyze_tracks(tracks, cfg)
except Exception as exc:  # noqa: BLE001
    st.error(f"Analysis failed: {exc}")
    st.stop()

# ------------------------------------------------------------------ KPIs
s = result.summary
fmt = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
c = st.columns(6)
c[0].metric("Served", s["n_served"])
c[1].metric("Abandoned", s["n_abandoned"])
c[2].metric("Passersby", s["n_passerby"])
c[3].metric("Avg wait (served)", fmt(s["mean_wait_served_s"]) + " s")
c[4].metric("Max queue length", s["max_queue_length"])
c[5].metric("Abandonment rate", "-" if s["abandonment_rate"] is None
            else f"{100 * s['abandonment_rate']:.0f}%")
if s["n_lost"]:
    st.warning(f"{s['n_lost']} visit(s) ended because the track vanished inside the zone. "
               "They are reported as 'lost' (possible tracker failure), not as abandonment.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Queue over time", "Trajectories", "Customers", "Validation", "Configuration"])
with tab1:
    st.pyplot(plot_queue_timeline(result.queue_timeline,
                                  sim.queue_length_gt if sim is not None else None, cfg.fps))
with tab2:
    st.pyplot(plot_trajectories(result.features, result.records, Zones.from_config(cfg.zones)))
with tab3:
    st.dataframe(result.records.round(2), use_container_width=True)
    st.download_button("Download records (CSV)", result.records.to_csv(index=False),
                       "customer_records.csv", "text/csv")
with tab4:
    if sim is None:
        st.write("Validation against ground truth is available for simulated scenarios only - "
                 "no real waiting-time labels exist for the project datasets.")
    else:
        m = evaluate_against_ground_truth(result, sim, cfg.fps)
        conf = m.pop("confusion")
        st.dataframe(pd.DataFrame({"metric": list(m), "value": [round(v, 3) for v in m.values()]}),
                     hide_index=True)
        st.write("Confusion matrix (rows = truth, columns = predicted)")
        st.dataframe(conf)
with tab5:
    st.json(cfg.to_dict())
