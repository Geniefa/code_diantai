"""Adaptive large neighborhood search for container and nested bulk dispatch.

ALNS-1 rebuilds optional assignments after each mandatory route move.
ALNS-2 also explores bulk-only moves with the mandatory routes fixed.
Both share the same acceptance rule, cost function and full-schedule audit.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from .core import EPS, Evaluation, Instance, Solution, SolverResult, evaluate_solution, simulate_route
from .heuristics import Insertion, apply_insertion, build_initial_solution
from .timing import SearchClock, SearchExpired


@dataclass(frozen=True)
class ALNSConfig:
    iterations: int = 3000
    time_limit_s: float = 300.0
    removal_low: float = 0.10
    removal_high: float = 0.30
    segment_length: int = 50
    reaction: float = 0.20
    cooling: float = 0.997
    start_temperature_ratio: float = 0.015
    variant: int = 1
    bulk_probability: float = 0.35

    def __post_init__(self) -> None:
        if self.variant not in (1, 2):
            raise ValueError("ALNS variant must be 1 or 2")
        if self.iterations < 0 or self.segment_length < 1:
            raise ValueError("Invalid iteration or segment count")
        if not 0 < self.removal_low <= self.removal_high <= 1:
            raise ValueError("Require 0 < removal_low <= removal_high <= 1")
        if not (0 <= self.reaction <= 1 and 0 < self.cooling <= 1):
            raise ValueError("Invalid ALNS reaction or cooling rate")
        if not 0 <= self.bulk_probability <= 1:
            raise ValueError("Invalid bulk probability")
        if not math.isfinite(self.start_temperature_ratio) or self.start_temperature_ratio < 0:
            raise ValueError("Invalid initial temperature ratio")


class _RepairFailed(Exception):
    """The selected move could not reconstruct a feasible complete schedule."""


class AdaptiveWeights:
    """Roulette wheel, with independent segment scores and lifetime counts."""

    def __init__(self, names: tuple[str, ...], reaction: float) -> None:
        self.names = names
        self.reaction = reaction
        self.weights = {name: 1.0 for name in names}
        self.uses = {name: 0 for name in names}
        self.wins = {name: 0 for name in names}
        self.scores = {name: 0.0 for name in names}
        self.counts = {name: 0 for name in names}

    def pick(self, rng: random.Random) -> str:
        return rng.choices(self.names, weights=list(self.weights.values()), k=1)[0]

    def record(self, name: str, reward: float) -> None:
        self.uses[name] += 1
        self.wins[name] += int(reward == 8.0)
        self.scores[name] += reward
        self.counts[name] += 1

    def update(self) -> None:
        for name in self.names:
            if self.counts[name]:
                observed = self.scores[name] / self.counts[name]
                self.weights[name] = max(
                    0.05, (1 - self.reaction) * self.weights[name] + self.reaction * observed
                )
            self.scores[name] = 0.0
            self.counts[name] = 0


class _Routes:
    """Memoize only stateless single-truck evaluations for one solver run.

    Every distinct route is timed and checked via the common simulator.
    No mutable object is retained by the cache, and all candidate solutions
    that can become incumbents are checked by the full evaluator again.
    """

    def __init__(self, data: Instance, clock: SearchClock) -> None:
        self.data = data
        self.clock = clock
        self.cache: dict[tuple, tuple[float, float] | None] = {}
        self.hits = self.misses = 0

    def metrics(
        self, truck: str, route: list[str], loads: dict[str, list[str]]
    ) -> tuple[float, float] | None:
        key = (truck, tuple((c, tuple(loads.get(c, ()))) for c in route))
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        ev = simulate_route(self.data, truck, route, loads)
        value = (ev.distance_km, ev.end_time_h) if ev.feasible else None
        if len(self.cache) >= 40_000:
            self.cache.clear()
        self.cache[key] = value
        return value

    def container_options(self, sol: Solution, cid: str) -> list[Insertion]:
        self.clock.check()
        options = []
        for truck, route in sol.routes.items():
            previous = self.metrics(truck, route, sol.bulk_of)
            fixed = self.data.trucks[truck].fixed_cost if not route else 0.0
            for pos in range(len(route) + 1):
                trial = route[:pos] + [cid] + route[pos:]
                metrics = self.metrics(truck, trial, sol.bulk_of)
                if metrics is not None:
                    # Removing an order can make a route infeasible on nonmetric
                    # networks. A feasible completion can still restore it.
                    base_km = previous[0] if previous is not None else 0.0
                    delta = fixed + self.data.distance_cost * (metrics[0] - base_km)
                    options.append(Insertion(truck, pos, delta, metrics[1]))
        options.sort(key=lambda x: (x.incremental_cost, x.end_time_h, x.truck_id, x.position))
        return options

    def bulk_options(
        self, sol: Solution, bid: str, truck: str
    ) -> list[tuple[float, str, int, str]]:
        """Positive-gain insertion alternatives on a single truck."""
        route = sol.routes[truck]
        bulk = self.data.bulks[bid]
        if not route or bulk.weight_t > self.data.trucks[truck].capacity_t + EPS:
            return []
        previous = self.metrics(truck, route, sol.bulk_of)
        if previous is None:
            return []
        options = []
        mapping = {cid: sol.bulk_of.get(cid, []) for cid in route}
        for cid in route:
            jobs = mapping[cid]
            for pos in range(len(jobs) + 1):
                mapping[cid] = jobs[:pos] + [bid] + jobs[pos:]
                new = self.metrics(truck, route, mapping)
                if new is not None:
                    gain = bulk.revenue - self.data.distance_cost * (new[0] - previous[0])
                    if gain > EPS:
                        options.append((gain, cid, pos, truck))
            mapping[cid] = jobs
        return options


def _remove_containers(routes: _Routes, sol: Solution, op: str, rng: random.Random, q: int):
    data = routes.data
    ids = data.container_ids
    if op == "random":
        removed = rng.sample(ids, q)
    elif op == "route":
        target = rng.choice([route for route in sol.routes.values() if route])
        start = rng.randint(0, max(0, len(target) - q))
        removed = target[start:start + q]
    elif op == "related":
        root = data.containers[rng.choice(ids)]
        def similarity(cid: str):
            order = data.containers[cid]
            return (data.distance(root.start, order.start) + data.distance(root.middle, order.middle)
                    + data.distance(root.end, order.end) + 15 * abs(root.window_start - order.window_start)
                    + 50 * (root.kind != order.kind), rng.random())
        removed = sorted(ids, key=similarity)[:q]
    else:  # worst operating cost
        scores = []
        for truck, route in sol.routes.items():
            routes.clock.check()
            before = routes.metrics(truck, route, sol.bulk_of)
            for pos, cid in enumerate(route):
                after = routes.metrics(truck, route[:pos] + route[pos + 1:], sol.bulk_of)
                saving = -math.inf
                if after is not None and before is not None:
                    saving = (before[0] - after[0]) * data.distance_cost
                    if len(route) == 1:
                        saving += data.trucks[truck].fixed_cost
                scores.append((saving * rng.uniform(0.85, 1.15), cid))
        removed = [cid for _, cid in sorted(scores, reverse=True)[:q]]
    partial = sol.clone()
    dropped = set(removed)
    for truck, route in sol.routes.items():
        partial.routes[truck] = [cid for cid in route if cid not in dropped]
    for cid in removed:
        partial.bulk_of[cid] = []
    return partial, removed


def _repair_containers(routes: _Routes, sol: Solution, removed: list[str],
                       op: str, rng: random.Random) -> None:
    remaining = list(removed)
    rng.shuffle(remaining)
    while remaining:
        if op == "noisy":
            cid = remaining[0]
            choices = routes.container_options(sol, cid)[:4]
            if not choices:
                raise _RepairFailed
            noise = max(1.0, 0.05 * abs(choices[0].incremental_cost))
            best = min(choices, key=lambda ins: ins.incremental_cost + rng.uniform(-noise, noise))
        else:
            rows = []
            for cid in remaining:
                options = routes.container_options(sol, cid)
                if not options:
                    continue
                cost = options[0].incremental_cost
                regret = options[1].incremental_cost - cost if len(options) > 1 else math.inf
                rows.append((regret if op == "regret2" else 0.0, -cost, cid, options[0]))
            if not rows:
                raise _RepairFailed
            _, _, cid, best = max(rows, key=lambda row: row[:2])
        apply_insertion(sol, cid, best)
        remaining.remove(cid)
    # The reinserted mandatory orders plus surviving loads form a usable
    # complete plan. Preserve any improvement before resetting the loads.
    if any(sol.bulk_of.values()):
        routes.clock.check()
        preserved = evaluate_solution(routes.data, sol)
        if preserved.feasible and preserved.objective > routes.clock.best_value + EPS:
            routes.clock.consider(sol, preserved)
    # As in ALNS-1, re-evaluate all bulk assignments after a route change.
    sol.bulk_of = {cid: [] for cid in routes.data.containers}


def _remove_bulk(routes: _Routes, sol: Solution, op: str, rng: random.Random, fraction: float):
    data = routes.data
    host = {b: (truck, cid) for truck, route in sol.routes.items()
            for cid in route for b in sol.bulk_of.get(cid, ())}
    active = sorted(host)
    q = min(len(active), max(1, round(fraction * len(active))))
    partial = sol.clone()
    if not active:
        return partial
    if op == "random":
        removed = rng.sample(active, q)
    elif op == "related":
        root = data.bulks[rng.choice(active)]
        def similarity(bid: str):
            order = data.bulks[bid]
            return (data.distance(root.pickup, order.pickup)
                    + data.distance(root.delivery, order.delivery)
                    + 15 * (abs(root.ready - order.ready) + abs(root.due - order.due)),
                    rng.random())
        removed = sorted(active, key=similarity)[:q]
    else:  # weakest marginal net profit
        scores = []
        for bid, (truck, cid) in host.items():
            routes.clock.check()
            route = sol.routes[truck]
            before = routes.metrics(truck, route, sol.bulk_of)
            loads = dict(sol.bulk_of)
            loads[cid] = [b for b in loads[cid] if b != bid]
            after = routes.metrics(truck, route, loads)
            gain = math.inf
            if after is not None and before is not None:
                gain = data.bulks[bid].revenue - data.distance_cost * (before[0] - after[0])
            scores.append((gain, bid))
        removed = [bid for _, bid in sorted(scores)[:q]]
    for bid in removed:
        partial.bulk_of[host[bid][1]].remove(bid)
    return partial


def _repair_bulk(routes: _Routes, sol: Solution, op: str) -> Evaluation:
    """Mutate a complete mandatory schedule, considering all unserved bulk jobs.

    Rebuilding a container move visits requests once by descending revenue.
    Bulk-only moves recompute the best global gain or highest regret at each
    step. The outside alternative for an optional request always pays zero.
    """
    data, clock = routes.data, routes.clock
    clock.check()
    ev = evaluate_solution(data, sol)
    if not ev.feasible:
        raise _RepairFailed
    clock.consider(sol, ev)
    served = {b for jobs in sol.bulk_of.values() for b in jobs}
    free = sorted((b for b in data.bulk_ids if b not in served),
                  key=lambda b: (-data.bulks[b].revenue, data.bulks[b].due))
    # For the dynamic selection rules, recompute options only on the changed truck.
    options_by_job = {b: {} for b in free}
    active = sol.used_trucks()
    refresh = active
    objective = ev.objective
    needs_check = False
    while free:
        ranked = []
        for bid in free[:1] if op == "revenue" else free:
            clock.check()
            by_truck = options_by_job[bid]
            for truck in refresh:
                by_truck[truck] = routes.bulk_options(sol, bid, truck)
            candidates = sorted((x for choices in by_truck.values() for x in choices),
                                key=lambda x: (-x[0], x[1], x[2]))
            if candidates:
                gain, cid, pos, truck = candidates[0]
                second = candidates[1][0] if len(candidates) > 1 else 0.0
                primary = gain - second if op == "regret2" else gain
                ranked.append((primary, gain, bid, cid, pos, truck))
        if not ranked:
            if op == "revenue":
                free.pop(0)
                continue
            break
        _, gain, bid, cid, pos, truck = max(ranked, key=lambda row: row[:2])
        sol.bulk_of.setdefault(cid, []).insert(pos, bid)
        free.remove(bid)
        refresh = active if op == "revenue" else [truck]
        objective += gain
        needs_check = True
        if objective > clock.best_value + EPS:
            ev = evaluate_solution(data, sol)
            if not ev.feasible:
                raise _RepairFailed
            clock.consider(sol, ev)
            needs_check = False
            objective = ev.objective
    if needs_check:
        ev = evaluate_solution(data, sol)
        if not ev.feasible:
            raise _RepairFailed
        clock.consider(sol, ev)
    return ev


def solve_alns(
    instance: Instance,
    seed: int,
    config: ALNSConfig | None = None,
    initial_solution: Solution | None = None,
    *,
    clock: SearchClock | None = None,
) -> SolverResult:
    """Run a single ALNS trajectory. Both variants keep the supplied start exactly."""
    config = config or ALNSConfig()
    if clock is None:
        clock = SearchClock(instance, config.time_limit_s)
    rng = random.Random(seed)
    current = initial_solution.clone() if initial_solution is not None else build_initial_solution(instance, seed)
    current_eval = evaluate_solution(instance, current)
    if not current_eval.feasible:
        raise ValueError(f"Invalid ALNS initial solution: {current_eval.reason}")
    clock.consider(current, current_eval)
    start_profit = current_eval.objective
    routes = _Routes(instance, clock)
    wheels = {
        "destroy": AdaptiveWeights(("random", "worst", "related", "route"), config.reaction),
        "repair": AdaptiveWeights(("greedy", "regret2", "noisy"), config.reaction),
        "bulk_destroy": AdaptiveWeights(("random", "worst", "related"), config.reaction),
        "bulk_repair": AdaptiveWeights(("greedy", "regret2"), config.reaction),
    }
    temperature = max(1.0, abs(start_profit) * config.start_temperature_ratio)
    stats = dict(accepted=0, new_best=0, failed_repairs=0, unchanged=0, segment_updates=0)
    completed = 0
    n_containers = len(instance.containers)
    try:
        for iteration in range(1, config.iterations + 1):
            if not n_containers:
                break
            clock.check()
            is_bulk = (config.variant == 2 and bool(instance.bulks)
                       and rng.random() < config.bulk_probability)
            prefix = "bulk_" if is_bulk else ""
            destroy, repair = wheels[prefix + "destroy"], wheels[prefix + "repair"]
            d_op, r_op = destroy.pick(rng), repair.pick(rng)
            fraction = rng.uniform(config.removal_low, config.removal_high)
            previous_best = clock.best_value
            reward = 0.0
            try:
                if is_bulk:
                    candidate = _remove_bulk(routes, current, d_op, rng, fraction)
                    ev = _repair_bulk(routes, candidate, r_op)
                else:
                    q = max(1, round(n_containers * fraction))
                    candidate, removed = _remove_containers(routes, current, d_op, rng, q)
                    _repair_containers(routes, candidate, removed, r_op, rng)
                    ev = _repair_bulk(routes, candidate, "revenue")
            except _RepairFailed:
                stats["failed_repairs"] += 1
            else:
                # _repair_bulk has already offered every improving complete
                # candidate to the clock, including intermediate insertions.
                delta = ev.objective - current_eval.objective
                if candidate == current:
                    stats["unchanged"] += 1
                elif delta >= 0 or rng.random() < math.exp(delta / temperature):
                    stats["accepted"] += 1
                    reward = 4.0 if delta > EPS else 1.0
                    current, current_eval = candidate, ev
                else:
                    reward = 0.2
                if clock.best_value > previous_best + EPS:
                    stats["new_best"] += 1
                    reward = 8.0

            # Every completed attempt counts, even failed repairs and no-ops.
            completed = iteration
            destroy.record(d_op, reward)
            repair.record(r_op, reward)
            temperature = max(1e-9, temperature * config.cooling)
            if iteration % config.segment_length == 0:
                for wheel in wheels.values():
                    wheel.update()
                stats["segment_updates"] += 1
    except SearchExpired:
        pass

    metadata = {
        "iterations_completed": completed,
        "initial_objective": start_profit,
        "config": asdict(config),
        "operator_uses": {k: w.uses for k, w in wheels.items()},
        "operator_wins": {k: w.wins for k, w in wheels.items()},
        **{k + "_weights": w.weights for k, w in wheels.items()},
        "route_cache_hits": routes.hits,
        "route_cache_misses": routes.misses,
        **stats,
    }
    return clock.finish(f"ALNS-{config.variant}", seed, metadata)
