"""Monotonic-clock incumbent log. No interpolation, lookahead or late credit."""
from __future__ import annotations

import math
import time
from typing import Callable, Iterable

from .core import Evaluation, Instance, Solution, SolverResult, evaluate_solution


class SearchExpired(TimeoutError):
    """A cooperative time limit has been reached."""


class SearchClock:
    def __init__(self, instance: Instance, limit_s: float, *, checkpoints: Iterable[float] = (),
                 on_checkpoint: Callable[[dict], None] | None = None, offset_s: float = 0.,
                 now: Callable[[], float] = time.perf_counter):
        self.instance = instance
        self.limit_s = float(limit_s)
        self._now = now
        self.started = now() - offset_s
        self.deadline = self.started + self.limit_s
        self.points = tuple(float(t) for t in checkpoints) or (self.limit_s,)
        if not (math.isfinite(limit_s) and limit_s > 0 and math.isfinite(offset_s) and offset_s >= 0):
            raise ValueError("Invalid monotonic time budget or offset")
        if (any(not 0 < t <= limit_s for t in self.points)
                or tuple(sorted(set(self.points))) != self.points):
            raise ValueError("Checkpoints must increase strictly and stay within budget")
        self.snapshots: list[dict] = []
        self.history: list[dict] = []
        self.best_value = -math.inf
        self._at = None
        self._best = None
        self._evaluation = None
        self._callback = on_checkpoint
        self._offset = offset_s

    def register_start(self, solution: Solution, checked: Evaluation) -> None:
        """Replay the already validated common start at its measured completion time."""
        if self.history or self.snapshots or not checked.feasible or not math.isfinite(checked.objective):
            raise ValueError("A validated initial plan must be registered first")
        self._publish(self._offset)
        if self._offset <= self.limit_s:
            self._at, self._best, self._evaluation = self._offset, solution.clone(), checked
            self.best_value = checked.objective
            self.history.append({"time_s": self._offset, "best": self.best_value})

    def elapsed(self) -> float:
        return self._now() - self.started

    def _publish(self, elapsed: float) -> None:
        # Strict inequality lets a candidate validated exactly at t count at t.
        while len(self.snapshots) < len(self.points) and self.points[len(self.snapshots)] < elapsed:
            snapshot = {"checkpoint_s": self.points[len(self.snapshots)],
                        "best_at_s": self._at,
                        "evaluation": self._evaluation.to_record() if self._evaluation else None,
                        "solution": self._best.to_dict() if self._best else None}
            self.snapshots.append(snapshot)
            if self._callback is not None:
                self._callback(snapshot)

    def expired(self) -> bool:
        self._publish(self.elapsed())
        return self._now() >= self.deadline

    def check(self) -> None:
        if self.expired():
            raise SearchExpired("Time budget exhausted")

    def consider(self, solution: Solution, evaluation: Evaluation) -> bool:
        self._publish(self.elapsed())
        if not evaluation.feasible or evaluation.objective <= self.best_value + 1e-8:
            return False
        if self.elapsed() > self.limit_s:
            return False
        saved = solution.clone()
        checked = evaluate_solution(self.instance, saved)
        if (not checked.feasible or not math.isfinite(checked.objective)
                or not math.isclose(checked.objective, evaluation.objective, abs_tol=1e-6, rel_tol=1e-12)):
            raise ValueError("Incumbent failed independent re-evaluation: " + checked.reason)
        stamp = self.elapsed()
        self._publish(stamp)
        if stamp > self.limit_s or checked.objective <= self.best_value + 1e-8:
            return False
        self.best_value = checked.objective
        self._at, self._best, self._evaluation = stamp, saved, checked
        self.history.append({"time_s": stamp, "best": self.best_value})
        return True

    def finish(self, method: str, seed: int | None, metadata: dict) -> SolverResult:
        duration = self.elapsed()
        self._publish(math.inf)
        if self._best is None:
            raise SearchExpired("No complete feasible plan validated before the cutoff")
        return SolverResult(method, self._best.clone(), self._evaluation, duration, seed,
                            list(self.history), {**metadata, "best_at_s": self._at,
                            "budget_s": self.limit_s, "terminated_early": duration < self.limit_s,
                            "overrun_s": max(0., duration - self.limit_s)})
