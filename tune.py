"""Audit the archived parameter study or repeat it with the same search methods."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
from statistics import fmean

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

from dispatch.core import Instance
from dispatch.design import grid
from dispatch.jobs import (atomic, audit, base_record, digest, execute, load_start,
                           options, read, trial_path)
from dispatch.legacy import generate_legacy
from dispatch.warmstart import generate_start
from run import output_session, run_blocks, store_settings

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE / "tuning"
DESIGN = read(ARCHIVE / "design.json")
POOL = grid(4)
SETTINGS = read(ARCHIVE / "settings.json")
CHECKS = read(ARCHIVE / "checks.json")
CASES = [f"{scale}_S{seed}" for scale in DESIGN["scales"] for seed in DESIGN["instance_seeds"]]
SPECS = [s for group in POOL.values() for s in group]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def setting(label):
    return "P" + label.rsplit("_", 1)[1]


def check_design():
    require(POOL == read(ARCHIVE / "candidates.json"), "The candidate grid differs from Table C.4")
    require(len(CASES) == 10 and set(CHECKS) == {"legacy_" + case for case in CASES},
            "Expected ten development instances")
    require(not set(DESIGN["instance_seeds"]) & set(DESIGN["evaluation"]["instance_seeds"]),
            "Development and evaluation seeds overlap")
    require(set(POOL) == {"CE-APSO", "ALNS-1", "ALNS-2"} and len(SETTINGS) == 12,
            "Expected three methods with four configurations each")
    for method, specs in POOL.items():
        require([s["label"] for s in specs] == [f"{method}_{j}" for j in range(4)],
                "Incorrect candidate list for " + method)
        for spec in specs:
            label = spec["label"]
            cfg = asdict(options(method, spec["params"], DESIGN["seconds"]))
            require(spec["method"] == method and cfg == SETTINGS[label],
                    "Effective settings differ for " + label)


def prepare(case, seconds, root, verify):
    """One generator seed per instance and one shared starting solution for all 12 trials."""
    name = "legacy_" + case
    scale, seed = case.split("_S")
    raw = read(ARCHIVE / "instances" / (name + ".json"))
    checksum = CHECKS[name]["input_sha256"]
    require(digest(raw) == checksum and raw["name"] == name, "Input mismatch for " + case)
    ins = Instance.from_dict(raw)
    task = dict(instance=name, scale=scale, instance_seed=int(seed), ihash=checksum,
                seed=DESIGN["algorithm_seed"], attempts=DESIGN["start_attempts"],
                checkpoints=[seconds], phase="trials")
    if verify:
        counts = DESIGN["evaluation"]["scales"][scale]
        generated = generate_legacy(int(seed), *counts, name=name)
        require(digest(generated.to_dict()) == checksum, "Regenerated input differs for " + case)
        # Never let load_start create an absent file under the supplied archive.
        source = root / "starts" / name / f"seed_{task['seed']}.json"
        require(digest(read(source)) == CHECKS[name]["start_sha256"], "Start changed for " + case)
    start, record = load_start(root, ins, checksum, task["seed"], task["attempts"])
    if verify:
        replica = generate_start(ins, task["seed"], task["attempts"])
        require(digest(replica.to_dict()) == record["start_hash"], "Rebuilt start differs for " + case)
    require(0 <= record["init_s"] < seconds, "Increase the time budget to allow initialization")
    return ins, task, start, record


def validate(row, task, spec, ins, start_record):
    expected = base_record(task, spec)
    expected.update(status="ok", init_s=start_record["init_s"], start_hash=start_record["start_hash"],
                    initial_objective=start_record["objective"],
                    config=asdict(options(spec["method"], spec["params"], task["checkpoints"][-1])))
    for key, value in expected.items():
        require(row[key] == value, f"{task['instance']} {spec['label']} mismatched {key}")
    require(len(row["snapshots"]) == 1 and row["snapshots"][0]["evaluation"] is not None,
            "Missing terminal solution")
    require(math.isfinite(row["snapshots"][0]["evaluation"]["objective"]), "Nonfinite objective")
    audit(row, ins)


def evaluate(case, seconds, root, verify):
    ins, task, start, record = prepare(case, seconds, root, verify)
    specs = list(SPECS)
    if not verify:
        # This was the order of execution within a single worker's case block.
        random.Random(9173 * task["instance_seed"] + task["seed"]).shuffle(specs)
    results = {}
    for spec in specs:
        label = spec["label"]
        path = trial_path(root, task, spec)
        if path.is_file() or verify:
            row = read(path)
            if verify:
                expected = CHECKS[ins.name]["trials_sha256"][label]
                require(digest(row) == expected, f"Archived trial changed for {case} {label}")
            validate(row, task, spec, ins, record)
        else:
            print(f"Running {case} {label} for {seconds:g} seconds", flush=True)
            row = execute(root, task, ins, spec, start, record)
            validate(row, task, spec, ins, record)
            atomic(path, row)
        results[label] = row
    print(f"Checked {case} ({len(results)} trials)", flush=True)
    return results


def development_block(block):
    """One worker owns this input, its shared start and all twelve trials."""
    return evaluate(*block)


def select(cases, seconds, root, verify, workers=1):
    """Rank candidates within a method and instance, then weight instances equally."""
    stats = {s["label"]: [] for s in SPECS}
    trials = []
    blocks = [(case, seconds, root, verify) for case in cases]
    for case, results in zip(cases, run_blocks(development_block, blocks, workers)):
        for method, specs in POOL.items():
            scores = {s["label"]: results[s["label"]]["snapshots"][-1]["evaluation"]["objective"]
                      for s in specs}
            best = max(scores.values())
            for label, value in scores.items():
                rank = 1 + sum(v > value + 1e-7 for v in scores.values())
                rank += 0.5 * (sum(abs(v - value) <= 1e-7 for v in scores.values()) - 1)
                loss = (best - value) / max(1., abs(best))
                stats[label].append((rank, loss))
                row = results[label]
                trials.append(dict(instance=case, instance_seed=row["instance_seed"],
                                   algorithm_seed=row["algorithm_seed"], method=method,
                                   candidate=setting(label), label=label, profit=value,
                                   rank=rank, relative_loss=loss, seconds=seconds,
                                   init_s=row["init_s"], runtime_s=row["runtime_s"],
                                   best_at_s=row["snapshots"][-1]["best_at_s"],
                                   initial_profit=row["initial_objective"], start_hash=row["start_hash"]))
    board = {}
    for method, specs in POOL.items():
        recs = []
        for spec in specs:
            data = stats[spec["label"]]
            recs.append(dict(**spec, runs=len(data), mean_rank=fmean(x[0] for x in data),
                             relative_loss=fmean(x[1] for x in data)))
        recs.sort(key=lambda r: (r["mean_rank"], r["relative_loss"], r["label"]))
        board[method] = recs
    return board, trials


def csv_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(out, board, trials, verify):
    chosen = {method: records[0]["params"] for method, records in board.items()}
    protocol = DESIGN["evaluation"]
    full = {m: asdict(options(m, p, protocol["checkpoints"][-1])) for m, p in chosen.items()}
    frozen = dict(**protocol, chosen=chosen, full=full)
    if verify:
        # The archived ranking and final parameters are controls only.
        require(board == read(ARCHIVE / "leaderboard.json"), "Recomputed ranks differ from the archive")
        require(frozen == read(BASE / "parameters.json"), "Selected settings differ from the study")
    rankings, table = [], []
    for method, results in board.items():
        ranks = {setting(r["label"]): r["mean_rank"] for r in results}
        selected = setting(results[0]["label"])
        table.append(dict(method=method, **dict(sorted(ranks.items())), selected=selected))
        print(f"{method}: {selected}, mean rank {ranks[selected]:.3f}")
        for pos, r in enumerate(results, 1):
            rankings.append(dict(method=method, candidate=setting(r["label"]), label=r["label"],
                                 trials=r["runs"], mean_rank=r["mean_rank"],
                                 relative_loss=r["relative_loss"], position=pos, selected=int(pos == 1)))
    candidates = [
        dict(method=s["method"], candidate=setting(s["label"]),
             **asdict(options(s["method"], s["params"], trials[0]["seconds"])))
        for s in SPECS
    ]
    csv_table(out / "candidates.csv", candidates)
    csv_table(out / "trials.csv", trials)
    csv_table(out / "ranking.csv", rankings)
    csv_table(out / "table.csv", table)
    atomic(out / "parameters.json", frozen)
    print(f"Checked {len(trials)} trials. Output {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="parallel development instances, 4 for the study")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="replay all archived records and refreeze parameters")
    mode.add_argument("--run", action="store_true", help="rerun the searches, resuming valid completed trials")
    parser.add_argument("--out", type=Path, help="a new output directory or a matching existing run")
    parser.add_argument("--case", choices=["all", *CASES], default="all", help="one development case for testing")
    parser.add_argument("--seconds", type=float, default=DESIGN["seconds"], help="time per trial, default 60")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not 0 < args.seconds < math.inf:
        parser.error("Use a finite positive time budget")
    cases = CASES if args.case == "all" else [args.case]
    formal = cases == CASES and args.seconds == DESIGN["seconds"]
    if args.verify and not formal:
        parser.error("The archived verification uses the full design. Test subsets require --run.")
    if not formal:
        print("Short test only. Its selected parameters are diagnostic.")
    check_design()
    out = (args.out or Path("verified_tuning" if args.verify else "rerun_tuning")).resolve()
    require(out != BASE and out != ARCHIVE and ARCHIVE not in out.parents,
            "Choose an output directory separate from the supplied data")
    protocol = dict(mode="verify" if args.verify else "run", full_design=formal,
                    cases=cases, seconds=args.seconds, workers=args.workers,
                    algorithm_seed=DESIGN["algorithm_seed"],
                    design_hash=digest(DESIGN), pool_hash=digest(POOL), settings_hash=digest(SETTINGS),
                    checks_hash=digest(CHECKS))
    with output_session(out, "protocol.json", protocol):
        effective = {s["label"]: asdict(options(s["method"], s["params"], args.seconds)) for s in SPECS}
        store_settings(out / "settings.json", effective)
        board, trials = select(cases, args.seconds, ARCHIVE if args.verify else out,
                               args.verify, args.workers)
        report(out, board, trials, args.verify)


if __name__ == "__main__":
    mp.freeze_support()
    main()
