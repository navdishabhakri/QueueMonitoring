"""Parameter sensitivity / ablation on development seeds (0-9) with short dropouts.

Sweeps one behaviour parameter at a time and records outcome accuracy, waiting-time MAE and
queue-length MAE. Writes outputs/queue_analytics/sensitivity.csv and sensitivity.png.
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from matplotlib.figure import Figure  # noqa: E402

from queue_analytics.experiments import run_experiment  # noqa: E402

SWEEPS = {
    "min_wait_s": [1.0, 2.0, 3.0, 4.0, 6.0, 8.0],
    "slow_speed_bh_s": [0.10, 0.15, 0.25, 0.40, 0.60],
    "break_s": [0.0, 0.4, 0.8, 1.2, 2.0, 3.0],
}
rows = []
for param, values in SWEEPS.items():
    for v in values:
        exp = {"name": f"{param}={v}", "seeds": list(range(10)),
               "scenario": {"duration_s": 150, "n_customers": 14, "abandon_prob": 0.25},
               "dropout": {"rate_per_s": 0.15, "len_range_s": [0.2, 0.6]},
               "analytics": {"behaviour": {param: v}}}
        df = run_experiment(exp)
        rows.append({"param": param, "value": v,
                     "outcome_accuracy": df["outcome_accuracy"].mean(),
                     "wait_mae_s": df["wait_mae_s"].mean(),
                     "queue_len_mae": df["queue_len_mae"].mean()})
res = pd.DataFrame(rows)
out = Path(__file__).resolve().parents[1] / "outputs" / "queue_analytics"
out.mkdir(parents=True, exist_ok=True)
res.to_csv(out / "sensitivity.csv", index=False)

fig = Figure(figsize=(10.5, 3.4))
axes = fig.subplots(1, 3)
labels = {"min_wait_s": "min_wait_s (s)", "slow_speed_bh_s": "slow_speed_bh_s (body-heights/s)",
          "break_s": "break_s (s)"}
for ax, (param, g) in zip(axes, res.groupby("param", sort=False)):
    ax.plot(g["value"], g["outcome_accuracy"], "o-", color="#1F4E79", label="outcome accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(labels[param])
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    if ax is axes[0]:
        twin0 = ax2
    ax2.plot(g["value"], g["wait_mae_s"], "s--", color="#C0504D", label="wait MAE (s)")
    ax2.set_ylim(bottom=0)
    ax.set_ylabel("outcome accuracy", color="#1F4E79", fontsize=8)
    ax2.set_ylabel("wait-time MAE (s)", color="#C0504D", fontsize=8)
    ax.axvline({"min_wait_s": 3.0, "slow_speed_bh_s": 0.25, "break_s": 1.2}[param], color="grey", lw=0.8, ls=":")
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = twin0.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(out / "sensitivity.png", dpi=170)
print(res.round(3).to_string(index=False))
