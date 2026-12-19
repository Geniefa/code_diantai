from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


EPS = 1.0e-8


@dataclass(frozen=True)
class Location:
    id: str
    kind: str
    x_km: float
    y_km: float


@dataclass(frozen=True)
class Truck:
    id: str
    capacity_t: float
    fixed_cost: float


@dataclass(frozen=True)
class ContainerOrder:
    id: str
    kind: str  # export or import
    start: str
    middle: str
    end: str
    window_start: float
    window_end: float
    service_start: float
    service_middle: float
    service_end: float
    revenue: float

    def __post_init__(self) -> None:
        if self.kind not in {"export", "import"}:
            raise ValueError(f"Invalid container kind: {self.kind}")
        if self.window_end <= self.window_start:
            raise ValueError(f"Invalid time window for {self.id}")


@dataclass(frozen=True)
class BulkOrder:
    id: str
    pickup: str
    delivery: str
    ready: float
    due: float
    service_pickup: float
    service_delivery: float
    weight_t: float
    revenue: float

    def __post_init__(self) -> None:
        if self.due <= self.ready:
            raise ValueError(f"Invalid time window for {self.id}")


def _pair_key(a: str, b: str) -> str:
    return f"{a}|{b}"


@dataclass
class Instance:
    name: str
    seed: int
    locations: dict[str, Location]
    trucks: dict[str, Truck]
    containers: dict[str, ContainerOrder]
    bulks: dict[str, BulkOrder]
    distance_km: dict[str, float]
    travel_time_h: dict[str, float]
    distance_cost: float = 2.1
    max_work_time_h: float = 12.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def distance(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        return float(self.distance_km[_pair_key(a, b)])

    def travel_time(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        return float(self.travel_time_h[_pair_key(a, b)])

    @property
    def container_ids(self) -> list[str]:
        return sorted(self.containers, key=_natural_key)

    @property
    def bulk_ids(self) -> list[str]:
        return sorted(self.bulks, key=_natural_key)

    @property
    def truck_ids(self) -> list[str]:
        return sorted(self.trucks, key=_natural_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "name": self.name,
            "seed": self.seed,
            "locations": {k: asdict(v) for k, v in self.locations.items()},
            "trucks": {k: asdict(v) for k, v in self.trucks.items()},
            "containers": {k: asdict(v) for k, v in self.containers.items()},
            "bulks": {k: asdict(v) for k, v in self.bulks.items()},
            "distance_km": self.distance_km,
            "travel_time_h": self.travel_time_h,
            "distance_cost": self.distance_cost,
            "max_work_time_h": self.max_work_time_h,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Instance":
        return cls(
            name=raw["name"],
            seed=int(raw["seed"]),
            locations={k: Location(**v) for k, v in raw["locations"].items()},
            trucks={k: Truck(**v) for k, v in raw["trucks"].items()},
            containers={k: ContainerOrder(**v) for k, v in raw["containers"].items()},
            bulks={k: BulkOrder(**v) for k, v in raw["bulks"].items()},
            distance_km={k: float(v) for k, v in raw["distance_km"].items()},
            travel_time_h={k: float(v) for k, v in raw["travel_time_h"].items()},
            distance_cost=float(raw.get("distance_cost", 2.1)),
            max_work_time_h=float(raw.get("max_work_time_h", 12.0)),
            metadata=dict(raw.get("metadata", {})),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _natural_key(value: str) -> tuple[str, int]:
    head = "".join(ch for ch in value if not ch.isdigit())
    digits = "".join(ch for ch in value if ch.isdigit())
    return head, int(digits or 0)


@dataclass
class Solution:
    routes: dict[str, list[str]]
    bulk_of: dict[str, list[str]]

    @classmethod
    def empty(cls, instance: Instance) -> "Solution":
        return cls(
            routes={truck: [] for truck in instance.truck_ids},
            bulk_of={order: [] for order in instance.container_ids},
        )

    def clone(self) -> "Solution":
        return Solution(
            routes={k: list(v) for k, v in self.routes.items()},
            bulk_of={k: list(v) for k, v in self.bulk_of.items()},
        )

    def used_trucks(self) -> list[str]:
        return [v for v, route in self.routes.items() if route]

    def canonical(self) -> tuple[Any, ...]:
        routes = tuple((v, tuple(self.routes[v])) for v in sorted(self.routes, key=_natural_key))
        bulks = tuple((c, tuple(self.bulk_of.get(c, []))) for c in sorted(self.bulk_of, key=_natural_key))
        return routes, bulks

    def to_dict(self) -> dict[str, Any]:
        return {
            "routes": {k: list(v) for k, v in self.routes.items()},
            "bulk_of": {k: list(v) for k, v in self.bulk_of.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Solution":
        return cls(
            routes={k: list(v) for k, v in raw["routes"].items()},
            bulk_of={k: list(v) for k, v in raw["bulk_of"].items()},
        )


@dataclass(frozen=True)
class Activity:
    node: str
    service_h: float
    earliest_start: float
    latest_start: float
    order_id: str
    event: str


@dataclass
class RouteEvaluation:
    feasible: bool
    reason: str = ""
    distance_km: float = math.inf
    duty_time_h: float = math.inf
    start_time_h: float = math.nan
    end_time_h: float = math.nan
    schedule: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Evaluation:
    feasible: bool
    objective: float = -math.inf
    reason: str = ""
    container_revenue: float = 0.0
    bulk_revenue: float = 0.0
    fixed_cost: float = 0.0
    distance_cost: float = 0.0
    distance_km: float = 0.0
    trucks_used: int = 0
    bulk_served: int = 0
    route_evaluations: dict[str, RouteEvaluation] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "objective": self.objective,
            "reason": self.reason,
            "container_revenue": self.container_revenue,
            "bulk_revenue": self.bulk_revenue,
            "fixed_cost": self.fixed_cost,
            "distance_cost": self.distance_cost,
            "distance_km": self.distance_km,
            "trucks_used": self.trucks_used,
            "bulk_served": self.bulk_served,
        }


@dataclass
class SolverResult:
    method: str
    solution: Solution
    evaluation: Evaluation
    runtime_s: float
    seed: int | None
    history: list[dict[str, float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def build_activities(
    instance: Instance,
    route: Iterable[str],
    bulk_of: dict[str, list[str]],
) -> list[Activity]:
    activities: list[Activity] = []
    seen_bulk: set[str] = set()
    for cid in route:
        if cid not in instance.containers:
            raise KeyError(f"Unknown container order {cid}")
        order = instance.containers[cid]
        assigned_bulk = bulk_of.get(cid, [])
        if order.kind == "export":
            activities.append(Activity(order.start, order.service_start, 0.0, math.inf, cid, "container_start"))
            for bid in assigned_bulk:
                _append_bulk_activities(instance, activities, bid, seen_bulk)
            activities.append(
                Activity(order.middle, order.service_middle, order.window_start, math.inf, cid, "container_middle")
            )
            activities.append(
                Activity(
                    order.end,
                    order.service_end,
                    0.0,
                    order.window_end - order.service_end,
                    cid,
                    "container_end",
                )
            )
        else:
            activities.append(
                Activity(order.start, order.service_start, order.window_start, math.inf, cid, "container_start")
            )
            activities.append(
                Activity(order.middle, order.service_middle, 0.0, order.window_end, cid, "container_middle")
            )
            for bid in assigned_bulk:
                _append_bulk_activities(instance, activities, bid, seen_bulk)
            activities.append(Activity(order.end, order.service_end, 0.0, math.inf, cid, "container_end"))
    return activities


def _append_bulk_activities(
    instance: Instance,
    activities: list[Activity],
    bid: str,
    seen_bulk: set[str],
) -> None:
    if bid not in instance.bulks:
        raise KeyError(f"Unknown bulk order {bid}")
    if bid in seen_bulk:
        raise ValueError(f"Bulk order {bid} occurs more than once in one route")
    seen_bulk.add(bid)
    order = instance.bulks[bid]
    activities.append(
        Activity(order.pickup, order.service_pickup, order.ready, math.inf, bid, "bulk_pickup")
    )
    activities.append(
        Activity(
            order.delivery,
            order.service_delivery,
            0.0,
            order.due - order.service_delivery,
            bid,
            "bulk_delivery",
        )
    )


def _forward_schedule(
    instance: Instance,
    activities: list[Activity],
    initial_time: float,
) -> RouteEvaluation:
    if not activities:
        return RouteEvaluation(True, distance_km=0.0, duty_time_h=0.0, start_time_h=0.0, end_time_h=0.0)

    time_h = initial_time
    previous_node: str | None = None
    distance = 0.0
    schedule: list[dict[str, Any]] = []
    for activity in activities:
        travel_h = 0.0
        travel_km = 0.0
        if previous_node is not None:
            travel_h = instance.travel_time(previous_node, activity.node)
            travel_km = instance.distance(previous_node, activity.node)
            time_h += travel_h
            distance += travel_km
        start = max(time_h, activity.earliest_start)
        if start > activity.latest_start + EPS:
            return RouteEvaluation(False, reason=f"late at {activity.order_id}:{activity.event}")
        finish = start + activity.service_h
        schedule.append(
            {
                "order_id": activity.order_id,
                "event": activity.event,
                "node": activity.node,
                "arrival_h": time_h,
                "start_h": start,
                "finish_h": finish,
                "travel_h": travel_h,
                "travel_km": travel_km,
            }
        )
        time_h = finish
        previous_node = activity.node

    duty_start = schedule[0]["start_h"]
    duty_end = schedule[-1]["finish_h"]
    duty = duty_end - duty_start
    if duty > instance.max_work_time_h + EPS:
        return RouteEvaluation(False, reason=f"duty time {duty:.3f} exceeds limit")
    return RouteEvaluation(
        True,
        distance_km=distance,
        duty_time_h=duty,
        start_time_h=duty_start,
        end_time_h=duty_end,
        schedule=schedule,
    )


def simulate_route(
    instance: Instance,
    truck_id: str,
    route: list[str],
    bulk_of: dict[str, list[str]],
) -> RouteEvaluation:
    """Evaluate one fixed sequence and choose its latest feasible departure.

    The activity sequence contains all export/import and bulk pickup-delivery
    precedence conditions.  Because waiting is allowed and all windows are
    hard, delaying the initial departure until the last feasible time absorbs
    avoidable initial waiting and gives a correct elapsed driver duty time.
    """
    if truck_id not in instance.trucks:
        return RouteEvaluation(False, reason=f"unknown truck {truck_id}")
    if not route:
        return RouteEvaluation(True, distance_km=0.0, duty_time_h=0.0, start_time_h=0.0, end_time_h=0.0)
    if len(route) != len(set(route)):
        return RouteEvaluation(False, reason="duplicate container in truck plan")

    truck = instance.trucks[truck_id]
    local_bulk: list[str] = []
    for cid in route:
        local_bulk.extend(bulk_of.get(cid, []))
    for bid in local_bulk:
        if bid not in instance.bulks:
            return RouteEvaluation(False, reason=f"unknown bulk order {bid}")
        if instance.bulks[bid].weight_t > truck.capacity_t + EPS:
            return RouteEvaluation(False, reason=f"bulk {bid} exceeds truck capacity")
    if len(local_bulk) != len(set(local_bulk)):
        return RouteEvaluation(False, reason="duplicate bulk order in route")

    try:
        activities = build_activities(instance, route, bulk_of)
    except (KeyError, ValueError) as exc:
        return RouteEvaluation(False, reason=str(exc))

    # Backward latest-start propagation gives the latest feasible departure in
    # one pass.  It replaces a former bisection loop and makes the common route
    # evaluator fast enough for thousands of metaheuristic calls.
    finite_latest = [a.latest_start for a in activities if math.isfinite(a.latest_start)]
    if not finite_latest:
        departure = 0.0
    else:
        suffix_horizon = max(finite_latest) + instance.max_work_time_h
        latest = [suffix_horizon] * len(activities)
        latest[-1] = min(activities[-1].latest_start, suffix_horizon)
        for idx in range(len(activities) - 2, -1, -1):
            travel = instance.travel_time(activities[idx].node, activities[idx + 1].node)
            implied = latest[idx + 1] - activities[idx].service_h - travel
            latest[idx] = min(activities[idx].latest_start, implied)
        for activity, latest_start in zip(activities, latest):
            if latest_start < activity.earliest_start - EPS:
                return RouteEvaluation(
                    False,
                    reason=f"incompatible windows at {activity.order_id}:{activity.event}",
                )
        departure = max(0.0, latest[0])
    return _forward_schedule(instance, activities, departure)


def evaluate_solution(instance: Instance, solution: Solution) -> Evaluation:
    expected_trucks = set(instance.trucks)
    if set(solution.routes) != expected_trucks:
        return Evaluation(False, reason="solution truck set does not match instance")

    all_containers = [cid for route in solution.routes.values() for cid in route]
    expected_containers = set(instance.containers)
    if set(all_containers) != expected_containers or len(all_containers) != len(expected_containers):
        return Evaluation(False, reason="every mandatory container must be served exactly once")

    if not set(solution.bulk_of).issubset(expected_containers):
        return Evaluation(False, reason="bulk map contains an unknown anchor")
    assigned_bulk = [bid for cid in instance.containers for bid in solution.bulk_of.get(cid, [])]
    if len(assigned_bulk) != len(set(assigned_bulk)):
        return Evaluation(False, reason="a bulk order is served more than once")
    if not set(assigned_bulk).issubset(instance.bulks):
        return Evaluation(False, reason="solution contains an unknown bulk order")

    route_evaluations: dict[str, RouteEvaluation] = {}
    total_distance = 0.0
    fixed_cost = 0.0
    for truck_id, route in solution.routes.items():
        route_eval = simulate_route(instance, truck_id, route, solution.bulk_of)
        route_evaluations[truck_id] = route_eval
        if not route_eval.feasible:
            return Evaluation(False, reason=f"{truck_id}: {route_eval.reason}", route_evaluations=route_evaluations)
        if route:
            total_distance += route_eval.distance_km
            fixed_cost += instance.trucks[truck_id].fixed_cost

    container_revenue = sum(o.revenue for o in instance.containers.values())
    bulk_revenue = sum(instance.bulks[bid].revenue for bid in assigned_bulk)
    distance_cost = instance.distance_cost * total_distance
    objective = container_revenue + bulk_revenue - fixed_cost - distance_cost
    return Evaluation(
        True,
        objective=objective,
        container_revenue=container_revenue,
        bulk_revenue=bulk_revenue,
        fixed_cost=fixed_cost,
        distance_cost=distance_cost,
        distance_km=total_distance,
        trucks_used=sum(bool(route) for route in solution.routes.values()),
        bulk_served=len(assigned_bulk),
        route_evaluations=route_evaluations,
    )
