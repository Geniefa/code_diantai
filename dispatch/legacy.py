"""Reproduce the numerical input of the original comparison experiment."""

from __future__ import annotations

import numpy as np

from .core import BulkOrder, ContainerOrder, Instance, Location, Truck, _pair_key


def generate_legacy(
    seed: int, trucks: int, exports: int, imports: int, bulks: int, *, name: str | None
) -> Instance:
    """Preserve the original sequence of random draws, precision and ID order.

    RandomState reproduces the original np.random.seed API without changing
    the process-wide RNG. Consecutive integer IDs become per-group IDs.
    """
    rng = np.random.RandomState(seed)
    terminals = [f"T{i}" for i in range(1, 21)]
    factories = [f"F{i}" for i in range(1, 51)]
    depots = [f"D{i}" for i in range(1, 21)]
    nodes = terminals + factories + depots
    kinds = {"T": "terminal", "F": "factory", "D": "depot"}
    coordinates = {n: rng.uniform(0, 100, size=2) for n in nodes}
    locations = {
        n: Location(n, kinds[n[0]], float(xy[0]), float(xy[1])) for n, xy in coordinates.items()
    }
    distances: dict[str, float] = {}
    times: dict[str, float] = {}
    for a in nodes:
        for b in nodes:
            key = _pair_key(a, b)
            if a == b:
                distances[key] = times[key] = 0.0
                continue
            # Distances are symmetric but speeds are independently drawn in
            # each direction, in the original numeric order (T1, T2, ...).
            length = np.linalg.norm(coordinates[a] - coordinates[b])
            distances[key] = float(length)
            times[key] = float(length / rng.uniform(60, 80))

    containers = [f"E{i}" for i in range(1, exports + 1)] + [
        f"I{i}" for i in range(1, imports + 1)
    ]
    optional = [f"B{i}" for i in range(1, bulks + 1)]
    orders = containers + optional
    start, middle, end = {}, {}, {}
    for i in containers:
        first, last = (depots, terminals) if i[0] == "E" else (terminals, depots)
        # The location draws run in start, END, middle order.
        start[i] = str(rng.choice(first))
        end[i] = str(rng.choice(last))
        middle[i] = str(rng.choice(factories))
    for i in optional:
        start[i] = str(rng.choice(factories))
        end[i] = str(rng.choice([node for node in factories if node != start[i]]))

    service_s = {i: rng.uniform(0.3, 0.5) for i in orders}
    service_e = {i: rng.uniform(0.3, 0.5) for i in orders}
    service_m = {i: rng.uniform(0.5, 1.0) for i in containers}
    weights = {i: rng.uniform(10, 35) for i in optional}
    revenue = {i: float(rng.randint(4000, 7000)) for i in containers}
    revenue.update({i: round(weights[i] * 75, 1) for i in optional})
    truck_types = [(18, 1500), (25, 3000), (35, 3500)]
    fleet = {}
    for k in range(1, trucks + 1):
        tid = f"V{k}"
        capacity, fixed = truck_types[rng.randint(0, 3)]
        fleet[tid] = Truck(tid, capacity, fixed)

    # Keep the arithmetic ordering of the legacy expressions.
    cargo = {}
    for i in containers:
        factor = rng.uniform(1, 1.5)
        duration = (
            times[_pair_key(start[i], middle[i])] * 1.5
            + times[_pair_key(middle[i], end[i])] * 1.5
            + service_s[i] + service_m[i] + service_e[i]
        )
        ready = rng.uniform(0, 20)
        cargo[i] = ContainerOrder(
            id=i, kind="export" if i[0] == "E" else "import",
            start=start[i], middle=middle[i], end=end[i],
            window_start=ready, window_end=ready + factor * duration,
            service_start=service_s[i], service_middle=service_m[i],
            service_end=service_e[i], revenue=revenue[i],
        )
    bulk_orders = {}
    for i in optional:
        factor = rng.uniform(1, 3)
        duration = times[_pair_key(start[i], end[i])] + service_s[i] + service_e[i]
        ready = rng.uniform(0, 20)
        bulk_orders[i] = BulkOrder(
            id=i, pickup=start[i], delivery=end[i], ready=ready, due=ready + duration * factor,
            service_pickup=service_s[i], service_delivery=service_e[i],
            weight_t=weights[i], revenue=revenue[i],
        )

    return Instance(
        name=name or f"legacy_T{trucks}_E{exports}_I{imports}_B{bulks}_S{seed}",
        seed=seed, locations=locations, trucks=fleet, containers=cargo, bulks=bulk_orders,
        distance_km=distances, travel_time_h=times, distance_cost=2.1, max_work_time_h=12.0,
        metadata={
            "data_type": "synthetic",
            "mode": "legacy",
            "generator": "comparison_experiment_diff.generate_parameters",
            "rng": "numpy.random.RandomState",
            "feasibility_guaranteed": False,
            "scale": {"trucks": trucks, "exports": exports, "imports": imports, "bulks": bulks},
            "sampling_ranges": {
                "region_km": 100, "speed_kmh": [60, 80], "speed_draws": "directed",
                "locations": {"terminals": 20, "factories": 50, "depots": 20},
                "distance": "euclidean", "bulk_revenue_decimal_places": 1,
            },
        },
    )
