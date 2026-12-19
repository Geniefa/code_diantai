"""Deterministic, solver-independent construction of the shared incumbent."""
from __future__ import annotations

from itertools import combinations
from numbers import Integral

from .core import Instance, Solution, evaluate_solution, simulate_route
from .heuristics import build_initial_solution, optimize_bulks


def generate_start(instance: Instance, seed: int, attempts: int = 4) -> Solution:
    """Build one feasible reference plan. Give a separate clone to each solver.

    Default priority orders are earliest deadline, earliest opening, shortest
    window, then one seeded permutation. All candidate plans include optional
    bulk insertion. The highest-profit feasible plan is retained. This function
    is independent of the instance generator and ignores any metadata hints.
    """
    if isinstance(attempts, bool) or not isinstance(attempts, Integral) or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    try:
        plan = build_initial_solution(instance, seed=int(seed), attempts=int(attempts))
    except RuntimeError as exc:
        if str(exc) != "Could not construct a feasible initial solution":
            raise
        plan = _short_route_cover(instance)
        if plan is None:
            raise RuntimeError(
                f"Shared start failed for {instance.name!r} (instance seed={instance.seed}, "
                f"start seed={seed}, trucks={len(instance.trucks)}, "
                f"containers={len(instance.containers)}): {attempts} greedy attempts "
                "and a restricted one/two-order cover found no plan. "
                "This does not prove infeasibility."
            ) from exc
    check = evaluate_solution(instance, plan)
    if not check.feasible:
        raise RuntimeError(f"Invalid shared start for {instance.name!r}: {check.reason}")
    return plan


def _short_route_cover(instance: Instance) -> Solution | None:
    """Rescue a failed insertion via a limited set partitioning problem.

    Without optional loads, truck type affects fixed cost but not route
    feasibility. Keep the cheaper feasible direction for each pair. Link
    route count to individual truck activations so the restricted cost is
    exact for these container-only plans. No solver-specific search is used.
    """
    ids = instance.container_ids
    fleet = sorted(instance.truck_ids, key=lambda t: (
        instance.trucks[t].fixed_cost, -instance.trucks[t].capacity_t
    ))
    n = len(ids)
    if not fleet or n > 2 * len(fleet):
        return None
    # Imported lazily so ordinary first starts incur no optimization overhead.
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    routes: list[list[str]] = []
    costs: list[float] = []
    for size in (1, 2):
        for order in combinations(ids, size):
            directions = [order] if size == 1 else [order, order[::-1]]
            choices = []
            for direction in directions:
                ev = simulate_route(instance, fleet[0], list(direction), {})
                if ev.feasible:
                    choices.append((instance.distance_cost * ev.distance_km, direction))
            if choices:
                cost, route = min(choices)
                routes.append(list(route))
                costs.append(cost)
    if not routes:
        return None

    index = {cid: i for i, cid in enumerate(ids)}
    rows, cols, coeff = [], [], []
    for j, route in enumerate(routes):
        for cid in route:
            rows.append(index[cid])
            cols.append(j)
            coeff.append(1.0)
        rows.append(n)
        cols.append(j)
        coeff.append(1.0)
    for tid in fleet:
        rows.append(n)
        cols.append(len(costs))
        coeff.append(-1.0)
        costs.append(instance.trucks[tid].fixed_cost)
    matrix = csc_matrix((coeff, (rows, cols)), shape=(n + 1, len(costs)))
    rhs = np.r_[np.ones(n), 0.0]
    result = milp(
        costs, integrality=1, bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, rhs, rhs),
        options={"node_limit": 1000},
    )
    if result.x is None:
        return None
    chosen = [route for j, route in enumerate(routes) if result.x[j] > 0.5]
    # The cheapest k trucks have minimal fixed cost for any k selected routes.
    if len(chosen) > len(fleet):
        return None
    plan = Solution.empty(instance)
    for tid, route in zip(fleet, chosen):
        plan.routes[tid] = route
    if not evaluate_solution(instance, plan).feasible:
        return None
    return optimize_bulks(instance, plan, reset=True)
