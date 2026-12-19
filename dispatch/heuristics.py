from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Iterable

from .core import Instance, Solution, SolverResult, evaluate_solution, simulate_route


@dataclass(frozen=True)
class Insertion:
    truck_id: str
    position: int
    incremental_cost: float
    end_time_h: float


def route_operating_cost(instance: Instance, solution: Solution, truck_id: str) -> float:
    route = solution.routes[truck_id]
    if not route:
        return 0.0
    result = simulate_route(instance, truck_id, route, solution.bulk_of)
    if not result.feasible:
        return math.inf
    return instance.trucks[truck_id].fixed_cost + instance.distance_cost * result.distance_km


def container_insertions(
    instance: Instance,
    solution: Solution,
    container_id: str,
    preferred_truck: float | None = None,
    preference_weight: float = 0.0,
    max_truck_candidates: int | None = None,
) -> list[Insertion]:
    options: list[Insertion] = []
    truck_ids = instance.truck_ids
    candidate_ids = list(truck_ids)
    if max_truck_candidates is not None and len(candidate_ids) > max_truck_candidates:
        def truck_rank(truck_id: str) -> tuple[float, float, str]:
            idx = truck_ids.index(truck_id)
            normalized = idx / max(1, len(truck_ids) - 1)
            preference = 0.0 if preferred_truck is None else abs(normalized - preferred_truck)
            # Existing routes are tested first to encourage vehicle consolidation;
            # nearby empty trucks preserve the particle's assignment signal.
            activation = 0.0 if solution.routes[truck_id] else 1.0
            return activation, preference, truck_id

        candidate_ids = sorted(candidate_ids, key=truck_rank)[:max_truck_candidates]
    for truck_id in candidate_ids:
        truck_index = truck_ids.index(truck_id)
        old_cost = route_operating_cost(instance, solution, truck_id)
        route = solution.routes[truck_id]
        for pos in range(len(route) + 1):
            candidate_route = list(route)
            candidate_route.insert(pos, container_id)
            result = simulate_route(instance, truck_id, candidate_route, solution.bulk_of)
            if not result.feasible:
                continue
            new_cost = instance.trucks[truck_id].fixed_cost + instance.distance_cost * result.distance_km
            score = new_cost - old_cost
            if preferred_truck is not None and preference_weight > 0.0:
                normalized = truck_index / max(1, len(truck_ids) - 1)
                score += preference_weight * abs(normalized - preferred_truck)
            options.append(Insertion(truck_id, pos, score, result.end_time_h))
    if not options and max_truck_candidates is not None:
        return container_insertions(
            instance,
            solution,
            container_id,
            preferred_truck=preferred_truck,
            preference_weight=preference_weight,
            max_truck_candidates=None,
        )
    options.sort(key=lambda x: (x.incremental_cost, x.end_time_h, x.truck_id, x.position))
    return options


def apply_insertion(solution: Solution, container_id: str, insertion: Insertion) -> None:
    solution.routes[insertion.truck_id].insert(insertion.position, container_id)


def construct_greedy(
    instance: Instance,
    rng: random.Random,
    priority: list[str] | None = None,
    truck_preferences: dict[str, float] | None = None,
    randomized_rcl: int = 1,
    max_truck_candidates: int | None = None,
) -> Solution:
    """Sequential feasible insertion for the common starting schedule."""
    solution = Solution.empty(instance)
    ordered = list(priority or instance.container_ids)
    if set(ordered) != set(instance.container_ids) or len(ordered) != len(instance.container_ids):
        raise ValueError("priority must contain every container exactly once")
    for cid in ordered:
        options = container_insertions(
            instance,
            solution,
            cid,
            preferred_truck=None if truck_preferences is None else truck_preferences.get(cid),
            preference_weight=120.0 if truck_preferences is not None else 0.0,
            max_truck_candidates=max_truck_candidates,
        )
        if not options:
            raise RuntimeError(f"No feasible insertion for {cid}")
        selected = options[rng.randrange(min(randomized_rcl, len(options)))]
        apply_insertion(solution, cid, selected)
    return solution


def build_initial_solution(
    instance: Instance,
    seed: int = 0,
    attempts: int = 20,
) -> Solution:
    rng = random.Random(seed)
    candidates: list[tuple[float, Solution]] = []
    base_orders = [
        sorted(instance.container_ids, key=lambda c: instance.containers[c].window_end),
        sorted(instance.container_ids, key=lambda c: instance.containers[c].window_start),
        sorted(
            instance.container_ids,
            key=lambda c: instance.containers[c].window_end - instance.containers[c].window_start,
        ),
    ]
    for attempt in range(attempts):
        if attempt < len(base_orders):
            priority = list(base_orders[attempt])
        else:
            priority = list(instance.container_ids)
            rng.shuffle(priority)
        try:
            solution = construct_greedy(
                instance,
                rng,
                priority=priority,
                randomized_rcl=1 if attempt < 3 else min(3, 1 + attempt // 8),
            )
        except RuntimeError:
            continue
        solution = optimize_bulks(instance, solution, reset=True)
        evaluation = evaluate_solution(instance, solution)
        if evaluation.feasible:
            candidates.append((evaluation.objective, solution))
    if not candidates:
        raise RuntimeError("Could not construct a feasible initial solution")
    return max(candidates, key=lambda x: x[0])[1]


def bulk_insertion_candidates(
    instance: Instance,
    solution: Solution,
    bulk_id: str,
    append_only: bool = False,
) -> list[tuple[float, str, int]]:
    used = {b for values in solution.bulk_of.values() for b in values}
    if bulk_id in used:
        return []
    bulk = instance.bulks[bulk_id]
    options: list[tuple[float, str, int]] = []
    for truck_id, route in solution.routes.items():
        if not route or bulk.weight_t > instance.trucks[truck_id].capacity_t + 1e-9:
            continue
        old_eval = simulate_route(instance, truck_id, route, solution.bulk_of)
        if not old_eval.feasible:
            continue
        for cid in route:
            current = solution.bulk_of.get(cid, [])
            positions = [len(current)] if append_only else range(len(current) + 1)
            for pos in positions:
                trial_bulk = solution.bulk_of.copy()
                trial_bulk[cid] = current[:pos] + [bulk_id] + current[pos:]
                new_eval = simulate_route(instance, truck_id, route, trial_bulk)
                if not new_eval.feasible:
                    continue
                gain = bulk.revenue - instance.distance_cost * (new_eval.distance_km - old_eval.distance_km)
                options.append((gain, cid, pos))
    options.sort(key=lambda x: (-x[0], x[1], x[2]))
    return options


def optimize_bulks(
    instance: Instance,
    solution: Solution,
    reset: bool = False,
    priority: Iterable[str] | None = None,
    append_only: bool = False,
    minimum_gain: float = 1.0e-7,
) -> Solution:
    result = solution.clone()
    if reset:
        result.bulk_of = {cid: [] for cid in instance.container_ids}
    used = {bid for values in result.bulk_of.values() for bid in values}
    bulk_order = list(priority) if priority is not None else sorted(
        (bid for bid in instance.bulk_ids if bid not in used),
        key=lambda b: (-instance.bulks[b].revenue, instance.bulks[b].due),
    )
    for bid in bulk_order:
        if bid in used:
            continue
        options = bulk_insertion_candidates(instance, result, bid, append_only=append_only)
        if options and options[0][0] > minimum_gain:
            _, cid, pos = options[0]
            result.bulk_of.setdefault(cid, []).insert(pos, bid)
            used.add(bid)
    return result


def manual_dispatch_rule(instance: Instance) -> SolverResult:
    """A practical first-come/earliest-deadline dispatcher benchmark.

    Containers are processed by deadline.  The dispatcher appends each order
    to the truck that finishes earliest; insertion into an existing sequence is
    used only as a simple conflict-resolution step.  Optional bulk orders are
    considered once by due time and are appended to the least-cost compatible
    container without subsequent re-optimization.
    """
    started = time.perf_counter()
    solution = Solution.empty(instance)
    ordered = sorted(
        instance.container_ids,
        key=lambda c: (
            instance.containers[c].window_end,
            instance.containers[c].window_start,
            c,
        ),
    )
    for cid in ordered:
        append_options: list[Insertion] = []
        for truck_id in instance.truck_ids:
            route = solution.routes[truck_id]
            old_cost = route_operating_cost(instance, solution, truck_id)
            candidate = list(route) + [cid]
            route_eval = simulate_route(instance, truck_id, candidate, solution.bulk_of)
            if route_eval.feasible:
                new_cost = instance.trucks[truck_id].fixed_cost + instance.distance_cost * route_eval.distance_km
                append_options.append(
                    Insertion(truck_id, len(route), new_cost - old_cost, route_eval.end_time_h)
                )
        if append_options:
            selected = min(append_options, key=lambda x: (x.end_time_h, x.incremental_cost, x.truck_id))
        else:
            fallback = container_insertions(instance, solution, cid)
            if not fallback:
                raise RuntimeError(f"Manual rule cannot place mandatory order {cid}")
            selected = min(fallback, key=lambda x: (x.end_time_h, x.incremental_cost, x.truck_id))
        apply_insertion(solution, cid, selected)

    solution = optimize_bulks(
        instance,
        solution,
        reset=True,
        priority=sorted(instance.bulk_ids, key=lambda b: (instance.bulks[b].due, b)),
        append_only=True,
    )
    evaluation = evaluate_solution(instance, solution)
    if not evaluation.feasible:
        raise RuntimeError(f"Manual rule returned an infeasible solution: {evaluation.reason}")
    return SolverResult(
        method="Manual-EDD",
        solution=solution,
        evaluation=evaluation,
        runtime_s=time.perf_counter() - started,
        seed=None,
        metadata={
            "rule": "earliest deadline; append to earliest-finishing truck; one-pass bulk insertion",
        },
    )
