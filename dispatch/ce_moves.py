"""Route-based decoder and bounded elite neighborhoods for CE-APSO.

All caches are local to one timed run. A route is a tuple of ordered
(container, tuple(associated bulk jobs)) pairs. The global objective and
all accepted plans use the common dispatch.core evaluator.
"""
from __future__ import annotations

import math
from functools import lru_cache

from .core import EPS, Solution, build_activities, evaluate_solution


def with_bulk(route, idx, pos, bid):
    cid, loads = route[idx]
    return route[:idx] + ((cid, loads[:pos] + (bid,) + loads[pos:]),) + route[idx + 1:]


class RouteSearch:
    def __init__(self, data, config, clock):
        self.data = data
        self.cfg = config
        self.clock = clock
        self.cids = data.container_ids
        self.bids = data.bulk_ids
        self.vids = data.truck_ids
        self.capacity = {v: data.trucks[v].capacity_t for v in self.vids}
        self.fixed = {v: data.trucks[v].fixed_cost for v in self.vids}
        self.vid_key = {v: i / max(1, len(self.vids) - 1) for i, v in enumerate(self.vids)}
        self.rev = {b: data.bulks[b].revenue for b in self.bids}
        self.by_revenue = sorted(self.bids, key=lambda b: (-self.rev[b], data.bulks[b].due))
        self.counts = dict(refinements=0, ejection_trials=0, ejection_improvements=0,
                           backbone_trials=0, backbone_improvements=0)
        largest_cap = max(self.capacity.values())
        # Avoid retaining a solver and all its caches in a reference cycle
        # across repeated trials in a long-lived worker process.
        bulk_ids, revenue = self.bids, self.rev

        @lru_cache(maxsize=10000)
        def block(cid, loads):
            # Compress a container and its ordered bulk assignments. If the
            # truck reaches a block at t <= latest, its departure from the
            # last stop is max(t + duration, earliest_finish). Reuse the
            # exact stop definitions of the independent full audit.
            stops = build_activities(data, [cid], {cid: loads})
            duration = distance = 0.
            earliest_finish, latest = -math.inf, math.inf
            last = stops[0].node
            for stop in stops:
                travel = data.travel_time(last, stop.node)
                distance += data.distance(last, stop.node)
                duration += travel
                earliest_start = max(earliest_finish + travel, stop.earliest_start)
                if earliest_start > stop.latest_start + EPS:
                    return None
                latest = min(latest, stop.latest_start - duration)
                duration += stop.service_h
                earliest_finish = earliest_start + stop.service_h
                last = stop.node
            weight = max((data.bulks[b].weight_t for b in loads), default=0.)
            return stops[0].node, last, duration, earliest_finish, latest, distance, weight

        @lru_cache(maxsize=55000)
        def travel_cost(cap, route):
            # Since the decoder maintains uniqueness by construction,
            # feasibility here requires only capacity, windows and duty.
            # The common evaluator still checks uniqueness on every plan.
            if not route:
                return 0.0
            duration = distance = earliest_finish = 0.
            latest = math.inf
            previous = None
            for cid, loads in route:
                info = block(cid, loads)
                if info is None:
                    return math.inf
                start, end, span, ready, due, km, weight = info
                if weight > cap + EPS:
                    return math.inf
                if previous is not None:
                    travel = data.travel_time(previous, start)
                    duration += travel
                    earliest_finish += travel
                    distance += data.distance(previous, start)
                if earliest_finish > due + EPS:
                    return math.inf
                latest = min(latest, due - duration)
                earliest_finish = max(earliest_finish + span, ready)
                duration += span
                if max(duration, earliest_finish - latest) > data.max_work_time_h + EPS:
                    return math.inf
                distance += km
                previous = end
            return data.distance_cost * distance

        @lru_cache(maxsize=4096)
        def promising(cid):
            # A shortlist ONLY for estimating the value of retaining slack.
            # The actual insertion step always considers every feasible slot.
            plain = travel_cost(largest_cap, ((cid, ()),))
            gains = []
            for b in bulk_ids:
                clock.check()
                cost = travel_cost(largest_cap, ((cid, (b,)),))
                if math.isfinite(cost) and revenue[b] + plain > cost:
                    gains.append((revenue[b] + plain - cost, b))
            return tuple(b for _, b in sorted(gains, reverse=True)[:4])

        @lru_cache(maxsize=20000)
        def potential(cap, route):
            if not route:
                return 0.0
            base = travel_cost(cap, route)
            best = 0.0
            for i, (cid, _) in enumerate(route):
                for b in promising(cid):
                    if data.bulks[b].weight_t <= cap + EPS:
                        cost = travel_cost(cap, with_bulk(route, i, 0, b))
                        best = max(best, revenue[b] + base - cost)
            return best

        self.cost = travel_cost
        self.potential = potential

    def pack(self, solution, strip=False):
        return {v: tuple((cid, () if strip else tuple(solution.bulk_of.get(cid, [])))
                         for cid in solution.routes[v]) for v in self.vids}

    def unpack(self, plan):
        return Solution(
            routes={v: [c for c, _ in route] for v, route in plan.items()},
            bulk_of={c: list(loads) for route in plan.values() for c, loads in route},
        )

    def slot(self, plan, bid):
        """Best positive marginal gain for an optional order, or None for rejection."""
        best = None
        best_gain = 1e-8
        for v, route in plan.items():
            if not route or self.capacity[v] + EPS < self.data.bulks[bid].weight_t:
                continue
            cap = self.capacity[v]
            old = self.cost(cap, route)
            for idx, (_, loads) in enumerate(route):
                for pos in range(len(loads) + 1):
                    alt = with_bulk(route, idx, pos, bid)
                    gain = self.rev[bid] + old - self.cost(cap, alt)
                    if gain > best_gain:
                        best_gain = gain
                        best = (v, alt)
        return best

    def fill(self, plan, priority):
        for b in priority:
            self.clock.check()
            best = self.slot(plan, b)
            if best is not None:
                v, route = best
                plan[v] = route
        return plan

    def decode(self, keys):
        """Insert mandatory jobs, scoring each move by cost, preference and lost opportunity."""
        n = len(self.cids)
        plan = dict.fromkeys(self.vids, ())
        old_cost = dict.fromkeys(self.vids, 0.0)
        old_opp = dict.fromkeys(self.vids, 0.0)
        for idx in sorted(range(n), key=keys.__getitem__):
            self.clock.check()
            cid, target = self.cids[idx], float(keys[n + idx])
            best, best_score = None, math.inf
            checked_empty = set()
            for v in sorted(self.vids, key=lambda x: abs(self.vid_key[x] - target)):
                route, cap = plan[v], self.capacity[v]
                if not route:
                    equivalent = (cap, self.fixed[v])
                    if equivalent in checked_empty:
                        continue
                    checked_empty.add(equivalent)
                preference = 180.0 * abs(self.vid_key[v] - target)
                for pos in range(len(route) + 1):
                    new = route[:pos] + ((cid, ()),) + route[pos:]
                    cost = self.cost(cap, new)
                    if not math.isfinite(cost):
                        continue
                    opp = self.potential(cap, new)
                    marginal = cost - old_cost[v] + (0 if route else self.fixed[v])
                    score = marginal + preference - self.cfg.opportunity_weight * (opp - old_opp[v])
                    if score < best_score:
                        best, best_score = (v, new, cost, opp), score
            if best is None:
                return None
            v, plan_route, cost, opp = best
            plan[v], old_cost[v], old_opp[v] = plan_route, cost, opp
        order = [self.bids[j] for j in sorted(range(len(self.bids)), key=keys[2*n:].__getitem__)]
        return self.unpack(self.fill(plan, order))

    def fallback(self, incumbent, keys):
        """Preserve a proven mandatory backbone if sequential insertion gets stuck."""
        order = [self.bids[j] for j in sorted(range(len(self.bids)),
                                             key=keys[2*len(self.cids):].__getitem__)]
        return self.unpack(self.fill(self.pack(incumbent, strip=True), order))

    def _assess(self, plan, best, kind):
        self.clock.check()
        self.counts[kind + "_trials"] += 1
        trial = self.unpack(plan)
        ev = evaluate_solution(self.data, trial)
        if ev.feasible and ev.objective > best[1].objective + 1e-8:
            self.clock.consider(trial, ev)
            self.counts[kind + "_improvements"] += 1
            return trial, ev
        return best

    def reinsert(self, best, rng):
        """Eject one load. Try serving a missed job first, then resettle the displaced load."""
        plan = self.pack(best[0])
        owners = {b: (v, i) for v, r in plan.items() for i, (_, loads) in enumerate(r) for b in loads}
        missing = [b for b in self.by_revenue if b not in owners]
        # Reconsidering already-served loads can also reduce detour mileage.
        candidates = sorted(owners)
        rng.shuffle(candidates)
        if missing:
            best = self._assess(self.fill(plan.copy(), missing), best, "ejection")
        for b in candidates:
            self.clock.check()
            v, i = owners[b]
            cid, loads = plan[v][i]
            route = plan[v][:i] + ((cid, tuple(q for q in loads if q != b)),) + plan[v][i+1:]
            if not math.isfinite(self.cost(self.capacity[v], route)):
                continue
            partial = plan.copy()
            partial[v] = route
            # Explore alternative conflicting loads without admitting duplicates.
            firsts = missing[:2] or [b]
            for first in firsts:
                order = [first] + [q for q in [b] + missing if q != first]
                trial = self.fill(partial.copy(), order)
                best = self._assess(trial, best, "ejection")
        return best

    def _backbone_moves(self, solution, rng):
        """Shortlist route exchanges, relocations and swaps by potential net benefit."""
        plan = self.pack(solution, strip=True)

        def score(v, r):
            if not r:
                return 0.0
            travel = self.cost(self.capacity[v], r)
            if not math.isfinite(travel):
                return math.inf
            return travel + self.fixed[v] - self.cfg.opportunity_weight * self.potential(self.capacity[v], r)

        old = {v: score(v, r) for v, r in plan.items()}
        trial_moves = []
        def add(a, ra, b, rb):
            ca = score(a, ra)
            if not math.isfinite(ca):
                return
            cb = score(b, rb)
            if math.isfinite(cb):
                trial_moves.append((ca + cb - old[a] - old[b], rng.random(), a, ra, b, rb))

        selected = [v for v in self.vids if plan[v]]
        rng.shuffle(selected)
        for a in selected[:8]:
            ra = plan[a]
            for b in self.vids:
                self.clock.check()
                if b == a:
                    continue
                rb = plan[b]
                if (self.capacity[a], self.fixed[a]) != (self.capacity[b], self.fixed[b]):
                    add(a, rb, b, ra)
                for i, job in enumerate(ra):
                    for j in range(len(rb)+1):
                        if rb or len(ra) > 1:
                            add(a, ra[:i]+ra[i+1:], b, rb[:j]+(job,)+rb[j:])
                        if j < len(rb) and (len(ra) > 1 or len(rb) > 1):
                            add(a, ra[:i]+(rb[j],)+ra[i+1:], b, rb[:j]+(job,)+rb[j+1:])

        trial_moves.sort()
        # Include randomized alternatives to avoid repeatedly testing symmetric moves.
        shortlist = trial_moves[:5]
        if len(trial_moves) > 5:
            idxs = rng.choice(len(trial_moves) - 5, size=min(3, len(trial_moves)-5), replace=False)
            shortlist.extend(trial_moves[5 + i] for i in idxs)
        for _, _, a, ra, b, rb in shortlist:
            trial = plan.copy()
            trial[a], trial[b] = ra, rb
            yield trial

    def refine(self, sol, ev, rng):
        self.counts["refinements"] += 1
        best = (sol, ev)
        best = self.reinsert(best, rng)
        for trial in self._backbone_moves(best[0], rng):
            assigned = {b for loads in best[0].bulk_of.values() for b in loads}
            order = sorted(self.by_revenue, key=lambda b: b in assigned)
            best = self._assess(self.fill(trial, order), best, "backbone")
        return best
