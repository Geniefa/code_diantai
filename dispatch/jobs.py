"""Shared starts, solver calls, checkpoint persistence and replay."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .alns import ALNSConfig, solve_alns
from .ce_apso import CEAPSOConfig, solve_ce_apso
from .core import Instance, Solution, evaluate_solution
from .heuristics import manual_dispatch_rule
from .timing import SearchClock, SearchExpired
from .warmstart import generate_start


def native(obj):
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(type(obj).__name__)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     default=native, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    content = json.dumps(data, ensure_ascii=False, default=native, allow_nan=False, indent=1)
    with tmp.open("x", encoding="utf-8") as out:
        out.write(content)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def load_start(root, ins, ihash, seed, attempts):
    path = root / "starts" / ins.name / f"seed_{seed}.json"
    if not path.exists():
        t = time.perf_counter()
        solution = generate_start(ins, seed, attempts)
        ev = evaluate_solution(ins, solution)
        cost = time.perf_counter() - t
        if not ev.feasible:
            raise ValueError(ev.reason)
        atomic(path, {"instance_hash": ihash, "seed": seed, "attempts": attempts,
                      "init_s": cost, "start_hash": digest(solution.to_dict()),
                      "solution": solution.to_dict(), "objective": ev.objective})
    record = read(path)
    solution = Solution.from_dict(record["solution"])
    ev = evaluate_solution(ins, solution)
    if not (record["seed"] == seed and record["attempts"] == attempts
            and record["instance_hash"] == ihash and digest(record["solution"]) == record["start_hash"]
            and ev.feasible and abs(ev.objective - record["objective"]) < 1e-6):
        raise ValueError(f"Invalid or stale shared start: {path}")
    return solution, record


def options(method, params, limit):
    if method.startswith("ALNS-"):
        return ALNSConfig(**params, time_limit_s=limit, iterations=100_000_000,
                          variant=int(method[-1]))
    return CEAPSOConfig(**params, time_limit_s=limit, iterations=10_000_000)


def block_directory(root, task):
    return Path(root) / task["phase"] / task["instance"] / f"seed_{task['seed']}"


def trial_path(root, task, spec):
    return block_directory(root, task) / spec["label"] / "result.json"


def base_record(task, spec):
    return {"method": spec["method"], "label": spec["label"],
            "instance": task["instance"], "instance_hash": task["ihash"],
            "instance_seed": task["instance_seed"], "scale": task["scale"],
            "algorithm_seed": None if spec["method"] == "Manual-EDD" else task["seed"],
            "params": spec["params"], "checkpoints": task["checkpoints"],
            "init_s": 0., "start_hash": "", "initial_objective": None}


def execute(root, task, ins, spec, start, record):
    method, seed = spec["method"], task["seed"]
    directory = trial_path(root, task, spec).parent
    points = task["checkpoints"]
    info = base_record(task, spec)
    if record:
        info.update(init_s=record["init_s"], start_hash=record["start_hash"],
                    initial_objective=record["objective"])
    def store_point(snapshot):
        atomic(directory / f"at_{snapshot['checkpoint_s']:g}s.json",
               {**info, **snapshot})
    clock = SearchClock(ins, points[-1], checkpoints=points,
                        on_checkpoint=store_point, offset_s=info["init_s"])
    try:
        if method == "Manual-EDD":
            result = manual_dispatch_rule(ins)
            clock.consider(result.solution, result.evaluation)
            result = clock.finish(method, None, result.metadata)
        else:
            cfg = options(method, spec["params"], points[-1])
            # Register the exact common solution *before* algorithm-specific work.
            clock.register_start(start, evaluate_solution(ins, start))
            clock.check()
            solve = solve_alns if method.startswith("ALNS-") else solve_ce_apso
            result = solve(ins, seed, cfg, initial_solution=start.clone(), clock=clock)
    except SearchExpired:
        try:
            result = clock.finish(method, seed, {"termination": "deadline"})
        except SearchExpired as exc:
            return {**info, "status": "no_solution", "snapshots": clock.snapshots,
                    "runtime_s": clock.elapsed(), "error": str(exc), "history": []}
    if len(clock.snapshots) != len(points) or not result.evaluation.feasible:
        raise ValueError("Solver did not finalize a valid incumbent log")
    if method != "Manual-EDD":
        if digest(start.to_dict()) != record["start_hash"]:
            raise ValueError("Paired initial solution was mutated")
        info["config"] = asdict(cfg)
    if abs(result.evaluation.objective - clock.best_value) > 1e-6:
        raise ValueError("Final objective does not match the incumbent log")
    return {**info, "status": "ok", "runtime_s": result.runtime_s,
            "metadata": result.metadata, "history": result.history,
            "snapshots": clock.snapshots}


def audit(row, ins):
    if row["status"] != "ok":
        return
    prev = -math.inf
    if [s["checkpoint_s"] for s in row["snapshots"]] != row["checkpoints"]:
        raise ValueError("Wrong number or order of time checkpoints")
    events = row["history"]
    if not events or any(a["time_s"] > b["time_s"] or a["best"] >= b["best"]
                         for a, b in zip(events, events[1:])):
        raise ValueError("Incumbent log is not monotone")
    if row["start_hash"] and (abs(events[0]["best"] - row["initial_objective"]) > 1e-6
                              or events[0]["time_s"] != row["init_s"]):
        raise ValueError("Wrong paired starting profit")
    for snap in row["snapshots"]:
        eligible = [e for e in events if e["time_s"] <= snap["checkpoint_s"]]
        if not eligible:
            if snap["evaluation"] is not None or snap["solution"] is not None:
                raise ValueError("Missing start reported as feasible")
            continue
        ev = evaluate_solution(ins, Solution.from_dict(snap["solution"]))
        if (not ev.feasible or not math.isfinite(ev.objective) or ev.objective < prev - 1e-7
                or abs(ev.objective - eligible[-1]["best"]) > 1e-6
                or snap["best_at_s"] != eligible[-1]["time_s"]
                or snap["best_at_s"] < row["init_s"]):
            raise ValueError("Invalid checkpoint or post-budget information")
        for k, val in ev.to_record().items():
            if isinstance(val, (int, float)) and abs(val - snap["evaluation"][k]) > 1e-6:
                raise ValueError(f"Mismatch in checkpoint {k}")
        prev = ev.objective
