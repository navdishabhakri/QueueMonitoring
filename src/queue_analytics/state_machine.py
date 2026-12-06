"""Temporal customer state machine (Phase 8).

One machine per track visit, fed one observation per frame:

    OUTSIDE --(enter queue/service zone)--> ENTERING
    ENTERING --(slow in queue zone >= min_wait_s)--> WAITING
    ENTERING --(leaves all zones)-----------------> PASSERBY      (never stayed long enough)
    ENTERING / WAITING --(slow in service zone >= service_min_s)--> SERVED
    WAITING --(leaves all zones, never served)----> ABANDONED

Two extra outcomes exist because real tracks are imperfect:
    LOST       track vanished *inside* the zones (likely tracker failure, not abandonment)
    IN_QUEUE   still waiting when the data ends (right-censored)
    UNRESOLVED still ENTERING when the data ends

Waiting time = start of the slow run that confirmed the wait  ->  last slow frame in the
queue zone (i.e. when the person stopped waiting and walked off / to the counter).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Optional

from .config import BehaviourConfig


class State(str, Enum):
    OUTSIDE = "outside"
    ENTERING = "entering"
    WAITING = "waiting"
    SERVED = "served"
    ABANDONED = "abandoned"
    PASSERBY = "passerby"
    DONE = "done"          # closed as lost / in_queue / unresolved


class Outcome(str, Enum):
    SERVED = "served"
    ABANDONED = "abandoned"
    PASSERBY = "passerby"
    IN_QUEUE = "in_queue"
    LOST = "lost"
    UNRESOLVED = "unresolved"


_TERMINAL = {State.SERVED, State.ABANDONED, State.PASSERBY, State.DONE}


@dataclass
class CustomerRecord:
    track_id: int
    visit: int
    outcome: str
    entry_frame: int
    exit_frame: int
    wait_start_frame: Optional[int]
    wait_end_frame: Optional[int]
    service_start_frame: Optional[int]
    wait_time_s: float
    dwell_time_s: float

    def to_dict(self) -> dict:
        return asdict(self)


class CustomerStateMachine:
    def __init__(self, track_id: int, visit: int, fps: float, cfg: BehaviourConfig):
        self.track_id, self.visit, self.fps = track_id, visit, fps
        fr = lambda seconds: int(round(seconds * fps))  # noqa: E731
        self.min_wait, self.break_f = fr(cfg.min_wait_s), fr(cfg.break_s)
        self.exit_grace, self.service_min = fr(cfg.exit_grace_s), fr(cfg.service_min_s)

        self.state = State.OUTSIDE
        self.entry_frame: Optional[int] = None
        self.last_inside: Optional[int] = None
        self.out_start: Optional[int] = None
        self.slow_start: Optional[int] = None
        self.fast_start: Optional[int] = None
        self.last_slow_any: Optional[int] = None
        self.last_slow_queue: Optional[int] = None
        self.svc_start: Optional[int] = None
        self.wait_start: Optional[int] = None
        self._record: Optional[CustomerRecord] = None

    # ------------------------------------------------------------------ properties
    @property
    def terminal(self) -> bool:
        return self.state in _TERMINAL

    def take_record(self) -> Optional[CustomerRecord]:
        """Return the finished record once (then None)."""
        rec, self._record = self._record, None
        return rec

    # ------------------------------------------------------------------ main update
    def update(self, frame: int, in_queue: bool, in_service: bool,
               slow: Optional[bool]) -> State:
        if self.terminal:
            return self.state
        inside = in_queue or in_service

        if self.state is State.OUTSIDE:
            if not inside:
                return self.state
            self.state, self.entry_frame = State.ENTERING, frame

        if inside:
            self.last_inside, self.out_start = frame, None
        else:
            if self.out_start is None:
                self.out_start = frame
            if frame - self.last_inside >= self.exit_grace:
                self._leave()
            return self.state  # inside the grace period: freeze logic, no new evidence

        # --- slow-run bookkeeping with hysteresis (short bursts do not break a wait)
        if slow is True:
            self.fast_start = None
            if self.slow_start is None:
                self.slow_start = frame
            self.last_slow_any = frame
        elif slow is False:
            if self.fast_start is None:
                self.fast_start = frame
            if frame - self.fast_start >= self.break_f:
                self.slow_start = None

        queue_only = in_queue and not in_service
        if slow is True and queue_only:
            self.last_slow_queue = frame

        if (self.state is State.ENTERING and queue_only and self.slow_start is not None
                and self.last_slow_any - self.slow_start >= self.min_wait):
            self.state, self.wait_start = State.WAITING, self.slow_start

        # --- service detection: stationary at the counter long enough
        if in_service and slow is True:
            if self.svc_start is None:
                self.svc_start = frame
            if frame - self.svc_start >= self.service_min:
                self._close(State.SERVED, Outcome.SERVED, self.last_inside)
        elif not in_service or slow is False:
            self.svc_start = None
        return self.state

    # ------------------------------------------------------------------ closing
    def finalize(self, end_of_data: bool) -> Optional[CustomerRecord]:
        """Call when the track ends (or has a long gap). Returns the record if any."""
        if not self.terminal and self.state is not State.OUTSIDE:
            if self.out_start is not None:      # we *saw* them walk out of the zones
                self._leave()
            elif end_of_data:
                outcome = Outcome.IN_QUEUE if self.state is State.WAITING else Outcome.UNRESOLVED
                self._close(State.DONE, outcome, self.last_inside)
            else:                               # vanished while inside: tracker problem
                self._close(State.DONE, Outcome.LOST, self.last_inside)
        return self.take_record()

    def _leave(self) -> None:
        if self.state is State.WAITING:
            self._close(State.ABANDONED, Outcome.ABANDONED, self.last_inside)
        else:
            self._close(State.PASSERBY, Outcome.PASSERBY, self.last_inside)

    def _close(self, state: State, outcome: Outcome, exit_frame: int) -> None:
        wait_start = wait_end = None
        service_start = self.svc_start if outcome is Outcome.SERVED else None
        if self.wait_start is not None:
            wait_start = self.wait_start
            end = self.last_slow_queue if self.last_slow_queue is not None else wait_start
            wait_end = max(end, wait_start)
        if outcome is Outcome.SERVED and wait_start is None:
            wait_start = wait_end = service_start      # walked straight up: zero wait
        wait_s = ((wait_end - wait_start) / self.fps
                  if wait_start is not None else float("nan"))
        self.state = state
        self._record = CustomerRecord(
            track_id=self.track_id, visit=self.visit, outcome=outcome.value,
            entry_frame=self.entry_frame, exit_frame=exit_frame,
            wait_start_frame=wait_start, wait_end_frame=wait_end,
            service_start_frame=service_start, wait_time_s=wait_s,
            dwell_time_s=(exit_frame - self.entry_frame) / self.fps)
