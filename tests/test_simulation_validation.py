"""Integration tests: simulator -> analytics -> comparison with ground truth."""
from queue_analytics import AnalyticsConfig, analyze_tracks
from queue_analytics.experiments import run_experiment
from queue_analytics.simulation import ScenarioConfig, apply_dropouts, simulate
from queue_analytics.validation import evaluate_against_ground_truth


def test_simulation_is_reproducible():
    a, b = simulate(ScenarioConfig(seed=3)), simulate(ScenarioConfig(seed=3))
    assert a.tracks.equals(b.tracks)
    assert not a.tracks.equals(simulate(ScenarioConfig(seed=4)).tracks)


def test_clean_simulation_is_classified_correctly():
    sim = simulate(ScenarioConfig(seed=0))
    res = analyze_tracks(sim.tracks, AnalyticsConfig())
    m = evaluate_against_ground_truth(res, sim, 25.0)
    assert m["outcome_accuracy"] == 1.0
    assert m["false_alarm_outside"] == 0.0
    assert m["wait_mae_s"] < 0.6
    assert m["queue_len_mae"] < 0.1


def test_robust_to_short_dropouts():
    sim = simulate(ScenarioConfig(seed=1))
    tracks = apply_dropouts(sim.tracks, 0.15, (0.2, 0.6), 25.0, seed=1)
    assert len(tracks) < len(sim.tracks)
    m = evaluate_against_ground_truth(analyze_tracks(tracks, AnalyticsConfig()), sim, 25.0)
    assert m["outcome_accuracy"] >= 0.95 and m["wait_mae_s"] < 1.0


def test_long_gaps_are_reported_as_lost_not_false_abandonment():
    sim = simulate(ScenarioConfig(seed=2, abandon_prob=0.0))   # nobody abandons
    tracks = apply_dropouts(sim.tracks, 0.08, (2.5, 4.0), 25.0, seed=2)
    res = analyze_tracks(tracks, AnalyticsConfig())
    # Tracker failures must surface as "lost", never as customer abandonment.
    assert res.summary["n_abandoned"] == 0
    assert res.summary["n_lost"] > 0


def test_stricter_min_wait_turns_short_waits_into_passerby():
    sim = simulate(ScenarioConfig(seed=0))
    cfg = AnalyticsConfig()
    cfg.behaviour.min_wait_s = 60.0
    res = analyze_tracks(sim.tracks, cfg)
    assert res.summary["n_abandoned"] == 0


def test_queue_timeline_never_negative_and_matches_waiting_intervals():
    sim = simulate(ScenarioConfig(seed=5))
    res = analyze_tracks(sim.tracks, AnalyticsConfig())
    assert (res.queue_timeline["queue_length"] >= 0).all()
    assert res.summary["max_queue_length"] <= 7


def test_experiment_runner_is_deterministic():
    exp = {"name": "t", "seeds": [0, 1], "scenario": {"duration_s": 100, "n_customers": 8}}
    a, b = run_experiment(exp), run_experiment(exp)
    assert a.equals(b)


def test_unknown_scenario_key_rejected():
    try:
        run_experiment({"name": "t", "seeds": [0], "scenario": {"typo": 1}})
    except KeyError:
        return
    raise AssertionError("unknown scenario key must raise")


def test_short_final_dropout_is_censored_but_expired_track_is_lost():
    import pandas as pd
    from queue_analytics.io import MOT_COLUMNS

    rows = [(f, tid, 470, 270, 60, 180, .9)
            for tid, end in [(1, 100), (2, 99)] for f in range(1, end+1)]
    tracks = pd.DataFrame(rows, columns=MOT_COLUMNS)
    res = analyze_tracks(tracks, AnalyticsConfig())
    assert res.records.set_index("track_id")["outcome"].to_dict() == {1: "in_queue", 2: "in_queue"}
    res = analyze_tracks(tracks, AnalyticsConfig(), end_frame=160)
    assert set(res.records["outcome"]) == {"lost"}


def test_explicit_video_end_cannot_precede_observations():
    sim = simulate(ScenarioConfig(seed=0, duration_s=60, n_customers=5))
    try:
        analyze_tracks(sim.tracks, AnalyticsConfig(), end_frame=1)
    except ValueError:
        return
    raise AssertionError("end_frame before observations must raise")


def test_walk_up_service_does_not_count_as_a_waiting_customer():
    import pandas as pd
    from queue_analytics.io import MOT_COLUMNS

    tracks = pd.DataFrame([(f, 1, 970, 270, 60, 180, .9) for f in range(1, 101)], columns=MOT_COLUMNS)
    result = analyze_tracks(tracks, AnalyticsConfig())
    assert result.summary["n_served"] == 1
    assert result.records.iloc[0].wait_time_s == 0
    assert result.summary["max_queue_length"] == 0
    assert (result.queue_timeline.queue_length == 0).all()


def test_customer_can_abandon_then_return_for_service_under_same_id():
    import pandas as pd
    from queue_analytics.io import MOT_COLUMNS

    rows, frame = [], 0
    for count, x in [(50, 500), (30, 100), (50, 500), (30, 1000)]:
        for _ in range(count):
            frame += 1
            rows.append((frame, 1, x-30, 270, 60, 180, .9))
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), AnalyticsConfig(fps=10))
    assert result.records.outcome.tolist() == ["abandoned", "served"]
    assert result.records.visit.tolist() == [0, 1]


def test_customer_can_finish_service_then_return_but_is_not_counted_twice_at_counter():
    import pandas as pd
    from queue_analytics.io import MOT_COLUMNS

    rows, frame = [], 0
    for count, x in [(50, 500), (30, 1000), (30, 100), (50, 500), (30, 1000)]:
        for _ in range(count):
            frame += 1
            rows.append((frame, 1, x-30, 270, 60, 180, .9))
    result = analyze_tracks(pd.DataFrame(rows, columns=MOT_COLUMNS), AnalyticsConfig(fps=10))
    assert result.records.outcome.tolist() == ["served", "served"]
    assert result.records.visit.tolist() == [0, 1]
