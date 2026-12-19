"""Run the published methods on synthetic instances, one paired block per worker."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import multiprocessing as mp
import csv
from dataclasses import asdict
from datetime import datetime
import math
import os
from pathlib import Path
import random

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

from dispatch.compact import CompactConfig, solve_compact
from dispatch.core import Instance, Solution, evaluate_solution
from dispatch.heuristics import manual_dispatch_rule
from dispatch.jobs import atomic, audit, base_record, digest, execute, load_start, options, read, trial_path
from dispatch.legacy import generate_legacy
from dispatch.timed_compact import solve_timed
from dispatch.warmstart import generate_start

BASE = Path(__file__).resolve().parent
CFG = read(BASE / "parameters.json")
CHECKS = read(BASE / "checks.json")
METHODS = tuple(CFG["chosen"])
RULE = "Manual-EDD"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def settings(path):
    """Allow a new tuning result to change solver parameters only."""
    candidate = read(path)
    require(set(candidate) == set(CFG), "Unexpected parameter file structure")
    for key in set(CFG) - {"chosen", "full"}:
        require(candidate[key] == CFG[key], "Study design differs for " + key)
    for key in ("chosen", "full"):
        require(set(candidate[key]) == set(METHODS), "Missing or unexpected method in " + key)
    for method in METHODS:
        effective = asdict(options(method, candidate["chosen"][method], CFG["checkpoints"][-1]))
        require(candidate["full"][method] == effective, "Inconsistent settings for " + method)
    return candidate


def case_data(case):
    name = "legacy_" + case
    raw = read(BASE / "instances" / (name + ".json"))
    require(raw["name"] == name and digest(raw) == CHECKS[case]["input_sha256"],
            f"Instance mismatch for {case}")
    return Instance.from_dict(raw)


def check_start(case, seed, plan, value):
    ref = CHECKS[case]["starts"][str(seed)]
    require(digest(plan.to_dict()) == ref["sha256"] and abs(value - ref["profit"]) < 1e-6,
            f"Shared start differs for {case}, seed {seed}")


def verify():
    """Test input generation and deterministic controls without a timed search."""
    for method in METHODS:
        frozen = asdict(options(method, CFG["chosen"][method], CFG["checkpoints"][-1]))
        require(frozen == CFG["full"][method], "Settings differ for " + method)
    for case, ref in CHECKS.items():
        ins = case_data(case)
        sizes = CFG["scales"][case.split("_")[0]]
        replica = generate_legacy(ins.seed, *sizes, name=ins.name)
        require(digest(replica.to_dict()) == ref["input_sha256"], "Generator mismatch for " + case)
        for seed in CFG["algorithm_seeds"]:
            start = generate_start(ins, seed, CFG["start_attempts"])
            ev = evaluate_solution(ins, start)
            require(ev.feasible, ev.reason)
            check_start(case, seed, start, ev.objective)
        rule = manual_dispatch_rule(ins)
        require(rule.evaluation.feasible and abs(rule.evaluation.objective - ref["rule_profit"]) < 1e-6,
                "Rule result differs for " + case)
    print("Verified 20 generated instances, 60 starting schedules and 20 rule profits.")


def compact_run(ins, case, points, path):
    cfg = CompactConfig(**{**CFG["compact"], "time_limit_s": points[-1]})
    if case.startswith("ISG1_"):
        # The original small-instance reference used a solver limit, with no trajectory.
        result = solve_compact(ins, cfg)
        if result.metadata["global_optimal"]:
            require(abs(result.evaluation.objective - CHECKS[case]["proven_optimum"]) < 1e-5,
                    "Certified objective differs for " + case)
        data = {"metadata": result.metadata, "snapshots": [{
            "checkpoint_s": points[-1],
            "solution": result.solution.to_dict() if result.solution else None,
            "evaluation": result.evaluation.to_record() if result.evaluation else None}]}
    else:
        def publish(snap):
            atomic(path.parent / f"at_{snap['checkpoint_s']:g}s.json", snap)
        data = solve_timed(ins, cfg, points, publish)
    return dict(data, method="Gurobi", instance=ins.name, algorithm_seed=None,
                checkpoints=[s["checkpoint_s"] for s in data["snapshots"]], status="ok",
                start_hash="", init_s=0.0)


def summarize(ins, result):
    """Replay each complete schedule, including exact-model incumbents."""
    if "history" in result and result["history"]:
        audit(result, ins)
    meta = result["metadata"]
    for snap in result["snapshots"]:
        ev = snap["evaluation"]
        row = dict(instance=ins.name.removeprefix("legacy_"), method=result["method"],
                   seed=result["algorithm_seed"], checkpoint_s=snap["checkpoint_s"],
                   runtime_s=result.get("runtime_s", meta.get("runtime_s")),
                   init_s=result["init_s"], start_hash=result["start_hash"],
                   best_at_s=snap.get("best_at_s"),
                   status=result["metadata"].get("status", result["status"]))
        # Bounds refer to the end of the solve only.
        if result["method"] == "Gurobi" and snap is result["snapshots"][-1]:
            for key in ("global_optimal", "global_upper_bound", "solver_relative_gap",
                        "solver_runtime_s", "solver_status", "solver_objective"):
                row[key] = meta.get(key)
        if ev is not None:
            plan = Solution.from_dict(snap["solution"])
            check = evaluate_solution(ins, plan)
            require(check.feasible and abs(check.objective - ev["objective"]) < 1e-6,
                    "Replayed profit mismatch for " + ins.name)
            active = plan.used_trucks()
            served = [b for loads in plan.bulk_of.values() for b in loads]
            jobs = len(ins.containers) + len(served)
            row.update(profit=check.objective, container_revenue=check.container_revenue,
                       bulk_revenue=check.bulk_revenue, fixed_cost=check.fixed_cost,
                       travel_cost=check.distance_cost, distance_km=check.distance_km,
                       trucks=len(active), trucks_35t=sum(ins.trucks[v].capacity_t == 35 for v in active),
                       bulk_orders=len(served), bulk_over_25t=sum(ins.bulks[b].weight_t > 25 for b in served),
                       heavy_revenue=math.fsum(ins.bulks[b].revenue for b in served
                                               if ins.bulks[b].weight_t > 25),
                       service_pct=100 * len(served) / len(ins.bulks),
                       jobs_per_truck=jobs / len(active), km_per_job=check.distance_km / jobs)
        else:
            row["status"] = "no_incumbent"
        yield row


def run_blocks(function, blocks, workers):
    """Use one process per active block and keep results in the design's order."""
    if workers == 1 or not blocks:
        return [function(block) for block in blocks]
    # Spawn starts clean interpreters even on Unix. Send the actual configuration
    # with each job, because a Windows child imports the module defaults.
    with mp.get_context("spawn").Pool(min(workers, len(blocks))) as pool:
        return pool.map(function, blocks, chunksize=1)


@contextmanager
def output_session(root, marker_name, protocol):
    """Only one controller may publish to a given study directory."""
    root.mkdir(parents=True, exist_ok=True)
    marker = root / marker_name
    lock = root / "controller.lock"
    if not marker.exists():
        require(all(p == lock for p in root.iterdir()), "Choose a fresh output directory")
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"1")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if marker.exists():
            saved = read(marker)
            saved.setdefault("workers", 1)
            require(saved == protocol, "Use a fresh output directory or the original options")
        else:
            atomic(marker, protocol)
        yield


def store_settings(path, data):
    if path.exists():
        require(read(path) == data, "Recorded parameters differ from this run")
    else:
        atomic(path, data)


def collect(ins, result):
    records = list(summarize(ins, result))
    final = records[-1]
    print(ins.name, final["method"], final["seed"], final["status"],
          final.get("profit", "no solution"), flush=True)
    return records


def search_block(block):
    """This process owns every solver call for one instance and algorithm seed."""
    root, case, seed, work, points, parameters = block
    ins = case_data(case)
    task = dict(instance=ins.name, scale=case.split("_")[0], instance_seed=ins.seed,
                ihash=CHECKS[case]["input_sha256"], seed=seed, phase="runs", checkpoints=points)
    random.Random(9173 * ins.seed + seed).shuffle(work)
    start = record = None
    rows = []
    for method in work:
        spec = dict(method=method, label=method, params=parameters["chosen"].get(method, {}))
        path = trial_path(root, task, spec)
        expected = base_record(task, spec)
        if method != RULE:
            if start is None:
                start, record = load_start(root, ins, task["ihash"], seed, parameters["start_attempts"])
                check_start(case, seed, start, record["objective"])
            expected.update(start_hash=record["start_hash"], init_s=record["init_s"],
                            initial_objective=record["objective"],
                            config=asdict(options(method, spec["params"], points[-1])))
        fresh = not path.is_file()
        if fresh:
            paired = (start, record) if method != RULE else (None, None)
            result = execute(root, task, ins, spec, *paired)
        else:
            result = read(path)
        require(result["status"] == "ok", "Increase --seconds to finish initialization")
        for key, value in expected.items():
            require(result[key] == value, f"Wrong {key} in {path}")
        require(result["history"] and result["snapshots"][-1]["evaluation"] is not None,
                f"Missing incumbent in {path}")
        rows.extend(collect(ins, result))
        if fresh:
            atomic(path, result)
    return rows


def compact_case(root, case, points):
    """Keep independent one-thread solves in the controller, outside the worker pool."""
    ins = case_data(case)
    path = root / "compact" / ins.name / "result.json"
    fresh = not path.is_file()
    result = compact_run(ins, case, points, path) if fresh else read(path)
    meta = result["metadata"]
    expected = [points[-1]] if case.startswith("ISG1_") else points
    config = asdict(CompactConfig(**{**CFG["compact"], "time_limit_s": points[-1]}))
    require(result["instance"] == ins.name and result["method"] == "Gurobi"
            and result["status"] == "ok" and meta["config"] == config
            and result["checkpoints"] == expected
            and [s["checkpoint_s"] for s in result["snapshots"]] == expected,
            f"Compact model mismatch in {path}")
    last = result["snapshots"][-1]["evaluation"]
    require(meta["objective"] == (last and last["objective"]), "Compact profit mismatch")
    if meta["global_optimal"] and "proven_optimum" in CHECKS[case]:
        require(abs(meta["objective"] - CHECKS[case]["proven_optimum"]) < 1e-5,
                "Archived optimum mismatch")
    rows = collect(ins, result)
    if fresh:
        atomic(path, result)
    return rows


def run(args):
    cases = list(CHECKS) if args.case == "all" else [args.case]
    seeds = CFG["algorithm_seeds"] if args.seed == "all" else [int(args.seed)]
    selected = [m for m in (*METHODS, RULE) if args.method in ("all", "heuristics", m)]
    points = [t for t in CFG["checkpoints"] if t < args.seconds] + [args.seconds]
    root = (args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
    run_key = dict(cases=cases, seeds=seeds, method=args.method, points=points,
                   workers=args.workers, settings=digest(CFG), checks=digest(CHECKS))
    with output_session(root, "run.json", run_key):
        store_settings(root / "parameters.json", CFG)
        print("Output", root, flush=True)
        blocks = []
        for case in cases:
            for seed in seeds:
                work = [m for m in selected if m != RULE or seed == seeds[0]]
                if work:
                    blocks.append((root, case, seed, work, points, CFG))
        rows = []
        if args.workers == 1:
            for case in cases:
                for block in blocks:
                    if block[1] == case:
                        rows.extend(search_block(block))
                if args.method in ("Gurobi", "all"):
                    rows.extend(compact_case(root, case, points))
        else:
            for result in run_blocks(search_block, blocks, args.workers):
                rows.extend(result)
            if args.method in ("Gurobi", "all"):
                for case in cases:
                    rows.extend(compact_case(root, case, points))
        write_csv(root / "metrics.csv", rows)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="parallel instance/seed blocks, 4 for the study")
    parser.add_argument("--verify", action="store_true", help="verify the whole input set and deterministic controls")
    parser.add_argument("--parameters", type=Path, help="parameters.json from tune.py (defaults to archived selection)")
    parser.add_argument("--case", choices=[*CHECKS, "all"], default="ISG1_S11")
    parser.add_argument("--method", choices=[*METHODS, RULE, "Gurobi", "heuristics", "all"], default="heuristics")
    parser.add_argument("--seed", choices=["0", "1", "2", "all"], default="0")
    parser.add_argument("--seconds", type=float, default=5, help="seconds per timed method, 600 for the study")
    parser.add_argument("--out", type=Path, help="new directory, or same directory to resume an identical run")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be finite and positive")
    if args.parameters:
        CFG = settings(args.parameters)
    if args.verify:
        verify()
    else:
        run(args)

