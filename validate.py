"""Independently replay the 220 final plans and the paper's route examples.

python validate.py --input archive --out validation

Only the input instances and ordered lists of assignments enter the replay.
No solver or search evaluator is called. Times are in hours, distances in km,
loads in tonnes and monetary values in yuan. In examples.csv, route and
bulk_sequence describe the truck and the highlighted container. The fields
from trucks onward describe the full schedule. differences.csv subtracts
the reference plan from the comparison plan before rounding currency.
"""
import argparse
import csv
import math
from pathlib import Path

from run import CFG, CHECKS, METHODS, RULE, case_data, read, require

EPS = 1e-7


def records(root, case, name):
    """The rule and Gurobi each contribute one plan per instance."""
    paths = [("Gurobi", None, root / "compact" / name),
             (RULE, None, root / "runs" / name / "seed_0" / RULE)]
    for method in METHODS:
        for seed in CFG["algorithm_seeds"]:
            paths.append((method, seed, root / "runs" / name / f"seed_{seed}" / method))
    for method, seed, folder in paths:
        data = read(folder / "result.json")
        actual = data["method"]
        if actual == "Compact-MILP":
            actual = "Gurobi"
        require(data["instance"] == name and actual == method and data["algorithm_seed"] == seed
                and data.get("status", "ok") == "ok", f"Unexpected record in {folder}")
        if data.get("instance_hash"):
            require(data["instance_hash"] == CHECKS[case]["input_sha256"], f"Input mismatch in {folder}")
        snaps = data["snapshots"]
        require(snaps and snaps[-1]["checkpoint_s"] == CFG["checkpoints"][-1],
                f"Missing final checkpoint in {folder}")
        yield method, seed, snaps


def itinerary(ins, truck, route, bulk_of):
    """Expand each ordered path into stops, with the deadlines of (7)–(27).

    A stop specifies the earliest start and, where applicable, the latest
    start or finish. Each pickup is immediately followed by its delivery.
    """
    stops = []

    def add(order, event, node, service, opening=0, latest_start=None, latest_finish=None):
        previous = stops[-1]["node"] if stops else node
        stops.append(dict(container=host, order=order, event=event, node=node,
                          travel_h=ins.travel_time(previous, node), km=ins.distance(previous, node),
                          service_h=service, opening_h=opening, latest_start_h=latest_start,
                          latest_finish_h=latest_finish))

    for host in route:
        c = ins.containers[host]
        export = c.kind == "export"
        add(host, "container_start", c.start, c.service_start, 0 if export else c.window_start)
        if not export:
            add(host, "unload", c.middle, c.service_middle, latest_start=c.window_end)
        for bid in bulk_of.get(host, []):
            b = ins.bulks[bid]
            require(b.weight_t <= truck.capacity_t + EPS, f"{truck.id} cannot carry {bid}")
            add(bid, "bulk_pickup", b.pickup, b.service_pickup, b.ready)
            # A positive gap between the two nominal windows need not
            # prevent service on the empty leg (instance 1-1).
            stops[-1].update(weight_t=b.weight_t, window_gap_h=max(
                0.0, c.window_start - b.due, b.ready - c.window_end))
            add(bid, "bulk_delivery", b.delivery, b.service_delivery, latest_finish=b.due)
        if export:
            add(host, "load", c.middle, c.service_middle, c.window_start)
        add(host, "container_end", c.end, c.service_end, latest_finish=c.window_end if export else None)
    return stops


def clock(stops, limit, horizon):
    """Find the latest possible first start using cumulative travel and service.

    Each deadline bounds departure by its value less the elapsed time to
    that event without waiting. Apply all openings in the forward pass.
    If that pass misses a deadline, no earlier departure can remove the
    delay imposed by the opening. This also minimizes elapsed duty.
    """
    elapsed, departure = 0.0, horizon
    for s in stops:
        elapsed += s["travel_h"]
        if s["latest_start_h"] is not None:
            departure = min(departure, s["latest_start_h"] - elapsed)
        elapsed += s["service_h"]
        if s["latest_finish_h"] is not None:
            departure = min(departure, s["latest_finish_h"] - elapsed)
    require(departure >= -EPS, "No nonnegative departure")
    now = max(0.0, departure)
    for s in stops:
        arrival = now + s["travel_h"]
        start = max(arrival, s["opening_h"])
        now = start + s["service_h"]
        require(now <= horizon + EPS
                and (s["latest_start_h"] is None or start <= s["latest_start_h"] + EPS)
                and (s["latest_finish_h"] is None or now <= s["latest_finish_h"] + EPS),
                f"Missed time bound at {s['order']} {s['event']}")
        s.update(arrival_h=arrival, start_h=start, finish_h=now, wait_h=start - arrival)

    first = stops[0]["start_h"]
    duty = now - first
    require(duty <= limit + EPS, f"Duty of {duty} exceeds {limit}")
    # Equation (28) includes waiting after a transfer to the next container.
    waiting = sum(s["wait_h"] for s in stops[1:])
    between = sum(s["wait_h"] for s in stops[1:] if s["event"] == "container_start")
    require(abs(duty - elapsed - waiting) <= EPS, "Duty accounting mismatch")
    return dict(start_h=first, finish_h=now, duty_h=duty, limit_h=limit,
                total_wait_h=waiting, between_orders_wait_h=between,
                route_km=sum(s["km"] for s in stops))


def replay(ins, snap):
    """Check path coverage, timing, costs and profit against one snapshot."""
    plan, stored = snap["solution"], snap["evaluation"]
    require(plan and stored and stored["feasible"], "No archived feasible schedule")
    routes, bulk_of = plan["routes"], plan["bulk_of"]
    # Unique entries in connected lists give the predecessor, successor
    # and increasing ranks of (2)–(6), (20)–(21) and (35)–(42).
    require(routes.keys() == ins.trucks.keys(), "Truck set mismatch")
    require(sorted(j for route in routes.values() for j in route) == sorted(ins.containers),
            "Container missing, repeated or unknown")
    require(bulk_of.keys() <= ins.containers.keys(), "Unknown container in bulk assignments")
    served = [i for loads in bulk_of.values() for i in loads]
    require(len(served) == len(set(served)) and set(served) <= ins.bulks.keys(),
            "Repeated or unknown bulk order")
    horizon = ins.max_work_time_h + max([0] + [c.window_end for c in ins.containers.values()]
                                      + [b.due for b in ins.bulks.values()])
    active = {}
    for v, route in routes.items():
        if route:
            truck = ins.trucks[v]
            stops = itinerary(ins, truck, route, bulk_of)
            timing = clock(stops, ins.max_work_time_h, horizon)
            active[v] = (timing, stops)

    # (1), (30)–(31). Each actual movement is counted once, including
    # transfers. There is no trip to the first stop or from the last.
    km = sum(timing["route_km"] for timing, _ in active.values())
    container = sum(c.revenue for c in ins.containers.values())
    bulk = sum(ins.bulks[i].revenue for i in served)
    fixed = sum(ins.trucks[v].fixed_cost for v in active)
    travel = km * ins.distance_cost
    profit = container + bulk - fixed - travel
    # CSV column names agree with run.py. Keep unrounded profits for audit.
    values = dict(trucks=len(active), bulk_orders=len(served), container_revenue=container,
                  bulk_revenue=bulk, fixed_cost=fixed, distance_km=km, travel_cost=travel,
                  profit=profit)
    archive_keys = dict(trucks="trucks_used", bulk_orders="bulk_served",
                        travel_cost="distance_cost", profit="objective")
    for field, value in values.items():
        expected = stored[archive_keys.get(field, field)]
        require(math.isclose(value, expected, rel_tol=0, abs_tol=1e-5),
                f"{field} mismatch: replay {value}, archive {expected}")
    values.update(archived_profit=stored["objective"], abs_error=abs(profit - stored["objective"]),
                  bulk_ids=" ".join(sorted(served, key=lambda x: int(x[1:]))))
    return values, active


def examples(case, method, seed, snaps):
    """Select the quoted containers, keeping their actual trucks and loads."""
    if method == "Gurobi" and case == "ISG1_S11":
        for host in ("E5", "I3"):
            yield host, snaps[-1]
    if method == "Gurobi" and case == "ISG1_S13":
        yield "E2", snaps[-1]
    if case == "ISG4_S15" and method == "CE-APSO" and seed == 0:
        by_time = {s["checkpoint_s"]: s for s in snaps}
        for t in (10, 60):
            yield "I25", by_time[t]
    if case == "ISG2_S12" and method in METHODS and seed == 0:
        yield "I6", snaps[-1]


def difference(left, right):
    """Compare complete plans, even when the text highlights one route."""
    changes = {"delta_" + k: left[k] - right[k] for k in ("trucks", "bulk_orders", "distance_km")}
    for field in ("container_revenue", "bulk_revenue", "fixed_cost", "travel_cost", "profit"):
        changes["delta_" + field] = f"{left[field] - right[field]:.2f}"
    return dict(instance=left["instance"], seed=left["seed"], method=left["method"],
                checkpoint_s=left["checkpoint_s"], reference=right["method"],
                reference_s=right["checkpoint_s"],
                **changes)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def validate(root, out):
    endpoints, cases, events = [], [], []
    for case in CHECKS:
        ins = case_data(case)
        for method, seed, snaps in records(root, case, ins.name):
            identity = dict(instance=case, method=method, seed=seed)
            try:
                values, active = replay(ins, snaps[-1])
                endpoints.append(dict(**identity, checkpoint_s=snaps[-1]["checkpoint_s"], **values))
                for host, snap in examples(case, method, seed, snaps):
                    if snap is not snaps[-1]:
                        values, active = replay(ins, snap)
                    plan = snap["solution"]
                    truck = next(v for v, route in plan["routes"].items() if host in route)
                    timing, stops = active[truck]
                    key = dict(**identity, checkpoint_s=snap["checkpoint_s"], truck=truck, focus=host)
                    cases.append(dict(**key, capacity_t=ins.trucks[truck].capacity_t,
                                      route=" ".join(plan["routes"][truck]),
                                      bulk_sequence=" ".join(plan["bulk_of"].get(host, [])),
                                      **timing, **values))
                    events.extend(dict(**key, stop=k, **s) for k, s in enumerate(stops, 1))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{case} {method} seed {seed}: {exc}") from exc

    require(len(endpoints) == 220 and len(cases) == 8, "Incomplete study")
    b = {x["checkpoint_s"]: x for x in cases if x["instance"] == "ISG4_S15"}
    d = {x["method"]: x for x in cases if x["instance"] == "ISG2_S12"}
    changes = [difference(b[60], b[10]), difference(d["CE-APSO"], d["ALNS-2"])]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "endpoints.csv", endpoints)
    write(out / "examples.csv", cases)
    write(out / "stops.csv", events)
    write(out / "differences.csv", changes)
    print(f"Verified {len(endpoints)} final plans. Maximum absolute profit error "
          f"{max(x['abs_error'] for x in endpoints):.3g} yuan.")
    print(f"Wrote {len(cases)} route examples, their stops and two plan comparisons to {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("archive"))
    parser.add_argument("--out", type=Path, default=Path("validation"))
    args = parser.parse_args()
    validate(args.input, args.out)
