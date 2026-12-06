import json
import tempfile
from pathlib import Path

from queue_analytics.cli import main
from queue_analytics.io import save_tracks
from queue_analytics.simulation import ScenarioConfig, simulate

ROOT = Path(__file__).resolve().parents[1]


def test_cli_analyze_writes_outputs():
    sim = simulate(ScenarioConfig(seed=0, duration_s=80, n_customers=6))
    with tempfile.TemporaryDirectory() as d:
        tracks = Path(d) / "demo.txt"
        save_tracks(sim.tracks, tracks)
        main(["analyze", "--tracks", str(tracks), "--config", str(ROOT / "configs/default.yaml"),
              "--out", d])
        summary = json.loads((Path(d) / "demo_summary.json").read_text())
        assert summary["n_served"] >= 1
        for suffix in ("records.csv", "queue_timeline.csv", "queue_timeline.png", "trajectories.png"):
            assert (Path(d) / f"demo_{suffix}").exists()
