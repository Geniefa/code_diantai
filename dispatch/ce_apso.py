from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import Instance, Solution, SolverResult, evaluate_solution
from .heuristics import build_initial_solution
from .ce_moves import RouteSearch
from .timing import SearchClock, SearchExpired


@dataclass(frozen=True)
class CEAPSOConfig:
    particles: int = 40
    iterations: int = 180
    time_limit_s: float = 300.0
    inertia_max: float = 0.90
    inertia_min: float = 0.35
    cognitive: float = 1.45
    social: float = 1.85
    velocity_limit: float = 0.20
    mutation_rate: float = 0.04
    local_search_interval: int = 10
    stall_reinitialize: int = 25
    opportunity_weight: float = 0.50
    elite_count: int = 2


@dataclass
class Particle:
    position: np.ndarray
    velocity: np.ndarray
    best_position: np.ndarray
    best_fitness: float = -math.inf


def encode_solution(instance: Instance, solution: Solution, rng: np.random.Generator) -> np.ndarray:
    n_c = len(instance.container_ids)
    n_b = len(instance.bulk_ids)
    c_index = {cid: idx for idx, cid in enumerate(instance.container_ids)}
    b_index = {bid: idx for idx, bid in enumerate(instance.bulk_ids)}
    t_index = {tid: idx for idx, tid in enumerate(instance.truck_ids)}
    order_keys = np.zeros(n_c, dtype=float)
    truck_keys = np.zeros(n_c, dtype=float)
    serial = 0
    for truck_id in instance.truck_ids:
        route = solution.routes[truck_id]
        for cid in route:
            idx = c_index[cid]
            order_keys[idx] = serial / max(1, n_c - 1)
            truck_keys[idx] = t_index[truck_id] / max(1, len(instance.truck_ids) - 1)
            serial += 1
    order_keys = np.clip(order_keys + rng.normal(0.0, 0.005, n_c), 0.0, 1.0)
    truck_keys = np.clip(truck_keys + rng.normal(0.0, 0.005, n_c), 0.0, 1.0)

    bulk_keys = rng.random(n_b)
    serial = 0
    served = [bid for cid in instance.container_ids for bid in solution.bulk_of.get(cid, [])]
    for bid in served:
        bulk_keys[b_index[bid]] = serial / max(1, n_b - 1)
        serial += 1
    return np.concatenate([order_keys, truck_keys, bulk_keys])


def _latin_hypercube(
    rng: np.random.Generator, samples: int, dimensions: int
) -> np.ndarray:
    matrix = np.empty((samples, dimensions), dtype=float)
    for dim in range(dimensions):
        values = (np.arange(samples) + rng.random(samples)) / samples
        rng.shuffle(values)
        matrix[:, dim] = values
    return matrix


def decode_random_keys(search, keys):
    """Decode one particle inside the current run's route cache."""
    return search.decode(keys)


def solve_ce_apso(
    instance: Instance,
    seed: int,
    config: CEAPSOConfig | None = None,
    initial_solution: Solution | None = None,
    *,
    clock: SearchClock | None = None,
) -> SolverResult:
    """Constraint-embedded adaptive PSO with an explicit feasible seed.

    Generation one evaluates the supplied plan itself in slot zero. Its
    approximate random-key embedding is only a PSO attractor, not an inverse
    of the greedy decoder. All other particles start from Latin hypercube
    draws. Every complete decoded plan is checked by dispatch.core.
    """
    cfg = config or CEAPSOConfig()
    clock = clock or SearchClock(instance, cfg.time_limit_s)
    if cfg.particles < 4 or cfg.iterations < 1 or cfg.elite_count < 1:
        raise ValueError("At least four particles, one generation and one elite required")
    if cfg.local_search_interval < 1 or cfg.stall_reinitialize < 1:
        raise ValueError("Search intervals must be positive")
    if not (cfg.inertia_max >= cfg.inertia_min >= 0 and cfg.opportunity_weight >= 0
            and 0 <= cfg.mutation_rate <= 1 and cfg.velocity_limit > 0):
        raise ValueError("Invalid CE-APSO coefficients")
    initial = initial_solution.clone() if initial_solution is not None else build_initial_solution(instance, seed)
    initial_eval = evaluate_solution(instance, initial)
    if not initial_eval.feasible:
        raise ValueError("Invalid CE-APSO seed: " + initial_eval.reason)
    clock.consider(initial, initial_eval)

    rng = np.random.default_rng(seed)
    search = RouteSearch(instance, cfg, clock)
    dimension = 2 * len(search.cids) + len(search.bids)
    seed_keys = encode_solution(instance, initial, rng)
    lhs = _latin_hypercube(rng, cfg.particles - 1, dimension)
    particles = [Particle(row.copy(), rng.uniform(-0.05, 0.05, dimension), row.copy())
                 for row in [seed_keys, *lhs]]
    global_pos = seed_keys.copy()
    best_sol, best_eval = initial, initial_eval
    initial_plans = {initial.canonical()}
    initial_values = [initial_eval.objective]
    completed = stall = last_ok = repairs = restarts = decoded = failures = 0
    starting_diversity = float(np.std(np.vstack([p.position for p in particles]), axis=0).mean())
    inertia = cfg.inertia_max
    try:
        for generation in range(1, cfg.iterations + 1):
            clock.check()
            last_ok = 0
            previous = best_eval.objective
            fitness = np.full(cfg.particles, -math.inf)
            elites = []
            for idx, p in enumerate(particles):
                clock.check()
                if generation == 1 and idx == 0:
                    sol, ev = initial, initial_eval
                else:
                    sol = decode_random_keys(search, p.position)
                    if sol is None:
                        # A mandatory insertion failed: keep the known feasible
                        # backbone, while still applying this particle's bulk keys.
                        repairs += 1
                        sol = search.fallback(best_sol, p.position)
                    else:
                        last_ok += 1
                    ev = evaluate_solution(instance, sol)
                    if not ev.feasible:
                        failures += 1
                        continue
                    decoded += 1
                    if generation == 1:
                        initial_plans.add(sol.canonical())
                        initial_values.append(ev.objective)
                fitness[idx] = ev.objective
                if ev.objective > p.best_fitness:
                    p.best_fitness, p.best_position = ev.objective, p.position.copy()
                if ev.objective > best_eval.objective + 1e-8:
                    clock.consider(sol, ev)
                    best_sol, best_eval, global_pos = sol, ev, p.position.copy()
                elites.append((sol, ev))

            # Intensify the incumbent and distinct high-quality particles.
            # Do so in the first generation too, even on short budgets.
            if (generation == 1 or generation % cfg.local_search_interval == 0):
                visited = set()
                for sol, ev in [(best_sol, best_eval)] + sorted(elites, key=lambda x: -x[1].objective):
                    key = sol.canonical()
                    if key in visited:
                        continue
                    visited.add(key)
                    improved, improved_eval = search.refine(sol, ev, rng)
                    if improved_eval.objective > best_eval.objective + 1e-8:
                        # refine() submits every intermediate improvement itself.
                        best_sol, best_eval = improved, improved_eval
                        global_pos = encode_solution(instance, improved, rng)
                    if len(visited) >= cfg.elite_count:
                        break

            completed = generation
            stall = 0 if best_eval.objective > previous + 1e-8 else stall + 1
            if generation == cfg.iterations:
                break
            # Long time-limited studies use elapsed fraction. Fixed-generation
            # diagnostics use deterministic generation progress.
            if cfg.iterations >= 1_000_000:
                progress = min(1.0, clock.elapsed() / clock.limit_s)
            else:
                progress = (generation - 1) / max(1, cfg.iterations - 1)
            inertia = cfg.inertia_max - progress * (cfg.inertia_max - cfg.inertia_min)
            spread = float(np.std(np.vstack([p.position for p in particles]), axis=0).mean())
            inertia = min(cfg.inertia_max, max(cfg.inertia_min, inertia + 0.25 * (0.20 - spread)))
            for p in particles:
                clock.check()
                velocity = (inertia * p.velocity
                            + cfg.cognitive * rng.random(dimension) * (p.best_position - p.position)
                            + cfg.social * rng.random(dimension) * (global_pos - p.position))
                p.velocity = np.clip(velocity, -cfg.velocity_limit, cfg.velocity_limit)
                p.position = np.clip(p.position + p.velocity, 0.0, 1.0)
                if cfg.mutation_rate:
                    mutate = rng.random(dimension) < cfg.mutation_rate
                    p.position[mutate] = np.clip(
                        p.position[mutate] + rng.normal(0.0, 0.08, int(mutate.sum())), 0.0, 1.0
                    )
            if stall >= cfg.stall_reinitialize:
                for weak in np.argsort(fitness)[:max(1, cfg.particles // 5)]:
                    pos = rng.random(dimension)
                    particles[int(weak)] = Particle(pos, rng.uniform(-0.05, 0.05, dimension), pos.copy())
                    restarts += 1
                stall = 0
    except SearchExpired:
        pass

    cache = search.cost.cache_info()
    return clock.finish("CE-APSO", seed, {
        "iterations_completed": completed,
        "config": cfg.__dict__,
        "algorithm": "Constraint-Embedded Adaptive Particle Swarm Optimization",
        "bulk_priority": "particle",
        "solver_version": "constraint-embedded-v2",
        "particle_zero": "exact shared plan, approximate random-key attractor",
        "initial_objective": initial_eval.objective,
        "initial_particle_objectives": initial_values,
        "initial_unique_plans": len(initial_plans),
        "initial_key_diversity": starting_diversity,
        "last_feasible_decodes": last_ok,
        "decoded_plans": decoded,
        "fallback_repairs": repairs,
        "invalid_decodes": failures,
        "particles_restarted": restarts,
        "last_inertia": inertia,
        "cost_cache_hits": cache.hits,
        "cost_cache_misses": cache.misses,
        **search.counts,
    })
