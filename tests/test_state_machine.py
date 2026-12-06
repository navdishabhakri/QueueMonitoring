from queue_analytics.config import BehaviourConfig
from queue_analytics.state_machine import CustomerStateMachine, Outcome, State

FPS = 10
CFG = BehaviourConfig(min_wait_s=3.0, break_s=1.0, exit_grace_s=1.0, service_min_s=1.0,
                      lost_timeout_s=2.0)


def feed(events):
    """Feed events without finalizing (track still open)."""
    sm, f = CustomerStateMachine(1, 0, FPS, CFG), 0
    for n, q, sv, slow in events:
        for _ in range(n):
            f += 1
            sm.update(f, q, sv, slow)
    return sm


def run(events, end_of_data=False):
    """events: list of (n_frames, in_queue, in_service, slow)."""
    sm, f = CustomerStateMachine(1, 0, FPS, CFG), 0
    for n, q, s, slow in events:
        for _ in range(n):
            f += 1
            sm.update(f, q, s, slow)
    rec = sm.take_record() or sm.finalize(end_of_data)
    return sm, rec


def test_never_inside_gives_no_record():
    _, rec = run([(50, False, False, False)])
    assert rec is None


def test_passerby_walks_through():
    _, rec = run([(10, False, False, None), (40, True, False, False), (20, False, False, False)])
    assert rec.outcome == "passerby"


def test_brief_stop_is_not_waiting():
    # stands still 2 s (< 3 s) then walks on
    _, rec = run([(40, True, False, False), (20, True, False, True), (30, True, False, False),
                  (20, False, False, False)])
    assert rec.outcome == "passerby"


def test_waiting_then_served_with_wait_time():
    ev = [(10, True, False, False), (60, True, False, True),     # 6 s waiting
          (5, True, False, False), (3, True, True, False),         # walk to counter
          (20, True, True, True)]                                  # stationary at counter
    sm, rec = run(ev)
    assert rec.outcome == "served" and sm.state is State.SERVED
    assert abs(rec.wait_time_s - 6.0) < 0.2


def test_waiting_then_leaving_is_abandoned():
    ev = [(10, True, False, False), (60, True, False, True), (30, True, False, False),
          (30, False, False, False)]
    _, rec = run(ev)
    assert rec.outcome == "abandoned" and abs(rec.wait_time_s - 5.9) < 0.3


def test_short_shuffle_does_not_break_wait():
    # 7 s waiting with a 0.6 s step forward in the middle (< break_s)
    ev = [(35, True, False, True), (6, True, False, False), (35, True, False, True),
          (30, False, False, False)]
    _, rec = run(ev)
    assert rec.outcome == "abandoned" and rec.wait_time_s > 6.5


def test_walk_up_customer_served_with_zero_wait():
    _, rec = run([(10, True, False, False), (5, True, True, False), (20, True, True, True)])
    assert rec.outcome == "served" and rec.wait_time_s == 0.0


def test_walking_across_service_zone_is_not_service():
    _, rec = run([(10, True, True, False), (10, False, False, False), (15, False, False, False)])
    assert rec.outcome == "passerby"


def test_vanishing_inside_zone_is_lost_not_abandoned():
    rec = feed([(60, True, False, True)]).finalize(end_of_data=False)
    assert rec.outcome == "lost"


def test_still_waiting_at_end_of_data_is_in_queue():
    rec = feed([(60, True, False, True)]).finalize(end_of_data=True)
    assert rec.outcome == "in_queue"
