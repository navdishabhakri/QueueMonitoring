"""Reproducible simulated experiments driven by YAML configs (Phase 9)."""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pandas as pd
import yaml

from .analytics import analyze_tracks
from .config import AnalyticsConfig, merge_into
from .simulation import ScenarioConfig, apply_dropouts, simulate
from .validation import evaluate_against_ground_truth


def run_experiment(exp: dict) -> pd.DataFrame:
    """exp keys: name, seeds, scenario{}, dropout{rate_per_s,len_range_s}, analytics{}."""
    rows = []
    drop = exp.get("dropout", {}) or {}
    for seed in exp.get("seeds", [0]):
        sc_kw = dict(exp.get("scenario", {}) or {})
        valid = {f.name for f in fields(ScenarioConfig)}
        bad = set(sc_kw) - valid
        if bad:
            raise KeyError(f"Unknown scenario keys: {sorted(bad)}")
        for k in ("service_time_range", "patience_range", "stopper_pause_range"):
            if k in sc_kw:
                sc_kw[k] = tuple(sc_kw[k])
        sim = simulate(ScenarioConfig(seed=seed, **sc_kw))
        tracks = apply_dropouts(sim.tracks, drop.get("rate_per_s", 0.0),
                                tuple(drop.get("len_range_s", (0.2, 0.6))),
                                sim.config.fps, seed)
        cfg = AnalyticsConfig(fps=sim.config.fps)
        merge_into(cfg, exp.get("analytics", {}) or {})
        res = analyze_tracks(tracks, cfg)
        m = evaluate_against_ground_truth(res, sim, cfg.fps)
        m.pop("confusion")
        m.update(seed=seed, experiment=exp.get("name", "experiment"),
                 rows_removed=int(len(sim.tracks) - len(tracks)))
        rows.append(m)
    return pd.DataFrame(rows)


def load_experiment(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_experiment_outputs(df: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = df["experiment"].iloc[0]
    df.to_csv(out / f"{name}_per_seed.csv", index=False)
    num = df.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    summary = {"mean": num.mean().to_dict(), "std": num.std(ddof=0).to_dict()}
    with open(out / f"{name}_metrics_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
