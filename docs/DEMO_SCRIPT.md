# Demo video script (target 3–4 minutes)

Record with any screen recorder. Each step below lists what to show and what to say.

1. **(0:00) Problem.** Show the README architecture diagram. *"Detection and tracking tell us where people are;
   queue analytics tells a store manager how long people wait and how many give up."*
2. **(0:25) Pipeline.** Show `docs/PHASE_8_9_REPORT.md` section 1 diagram. Mention the MOT-format interface to Phase 6.
3. **(0:50) Output video.** Play `outputs/queue_analytics/queue_demo.mp4`: every tracked ID is boxed and labelled,
   coloured by state, with wait timers, a live queue roster in join order and an event log. Regenerate with
   `python -m queue_analytics render --simulate --seed 100`; with real tracks use
   `python -m queue_analytics render --tracks tracks.txt --video <video or MOT17 img1 folder> --fps 30`.
3b. **(1:20) Dashboard on a simulated scenario.** `docker run -p 8501:8501 queue-analytics` (or
   `streamlit run app/dashboard.py`), open http://localhost:8501.
   Show the KPI row, then the **Queue over time** tab (estimate vs ground truth).
4. **(1:40) Trajectories tab.** Explain colours: served, abandoned, passerby; zones.
5. **(2:00) Interact.** Raise *Minimum wait to count* to 8 s: abandonment/served counts change. Explain why the
   definition matters. Raise *Missed-detection rate*: show accuracy staying high on the **Validation** tab.
6. **(2:40) Robustness.** Open `outputs/queue_analytics/sim_long_dropout_trajectories.png` or the results table:
   long tracker gaps become `lost`, not false abandonment → motivates Phase 7.
7. **(3:10) Engineering.** Terminal: `python scripts/run_tests.py` (36 passed) and
   `python -m queue_analytics experiment --config configs/experiments/sim_baseline.yaml`.
8. **(3:30) Limitations.** Say clearly: validated on simulated trajectories, no real waiting-time labels.
   If the team has a real tracked video by then, show `python -m queue_analytics analyze ...` on it.
