"""Rebuild the paper's computational results from the supplied schedules, without a solver."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from run import (BASE, CFG, CHECKS, METHODS, RULE, case_data, check_start, digest, load_start,
                 output_session, read, require, settings, summarize, verify, write_csv)
import report
import validate

ARCHIVE = BASE / "archive"


def design_tables(out):
    """C.2 and C.3 come from the inputs. C.4 expands the twelve candidate settings."""
    trucks = set()
    for case in CHECKS:
        ins = case_data(case)
        trucks.update((v.capacity_t, v.fixed_cost, ins.distance_cost, ins.max_work_time_h)
                      for v in ins.trucks.values())
    write_csv(out / "table_C2.csv", [
        dict(truck_type=i, capacity_t=cap, fixed_yuan=fixed, yuan_per_km=rate, duty_hours=limit)
        for i, (cap, fixed, rate, limit) in enumerate(sorted(trucks), 1)])
    write_csv(out / "table_C3.csv", [
        dict(group=scale, exports=e, imports=i, optional_bulk=b, trucks=t)
        for scale, (t, e, i, b) in CFG["scales"].items()])
    candidates = read(BASE / "tuning" / "settings.json")
    records = []
    for method, fields in [
        ("CE-APSO", ("particles", "local_search_interval", "elite_count", "opportunity_weight",
                     "mutation_rate", "stall_reinitialize", "cognitive", "social")),
        ("ALNS-1", ("removal_low", "removal_high", "reaction", "segment_length",
                    "cooling", "start_temperature_ratio")),
        ("ALNS-2", ("bulk_probability",))
    ]:
        for field in fields:
            shared = method == "ALNS-1"
            values = {f"P{i}": candidates[f"{method}_{i}"][field] for i in range(4)}
            if shared:
                require(all(values[f"P{i}"] == candidates[f"ALNS-2_{i}"][field] for i in range(4)),
                        "Different common ALNS settings")
            records.append(dict(method="Both ALNS methods" if shared else method,
                                parameter=field, **values))
    write_csv(out / "table_C4.csv", records)


def search_stats(ins, case, seed, row, start):
    """Each improvement credits a pair of operators. Count that pair only once."""
    method, meta = row["method"], row["metadata"]
    values = dict(instance=case, seed=seed, method=method,
                  iterations=meta["iterations_completed"],
                  initial_trucks_35t=sum(ins.trucks[v].capacity_t == 35 for v in start.used_trucks()),
                  heavy_orders_available=sum(b.weight_t > 25 for b in ins.bulks.values()))
    if method == "CE-APSO":
        values.update(particles_evaluated=len(meta["initial_particle_objectives"]),
                      initial_unique_plans=meta["initial_unique_plans"],
                      fallback_repairs=meta["fallback_repairs"], invalid_decodes=meta["invalid_decodes"])
    else:
        values.update(unchanged=meta["unchanged"], new_best=meta["new_best"],
                      failed_repairs=meta["failed_repairs"],
                      bulk_only_moves=sum(meta["operator_uses"]["bulk_repair"].values()),
                      bulk_only_new_best=sum(meta["operator_wins"]["bulk_repair"].values()))
    return values


def diagnostics(out, rows):
    write_csv(out / "search_runs.csv", rows)
    groups = []
    for method in METHODS:
        records = [r for r in rows if r["method"] == method]
        def total(k):
            return sum(r[k] for r in records)
        group = dict(method=method, runs=len(records), iterations=total("iterations"),
                     heavy_cases_starting_with_large_truck=sum(
                         r["initial_trucks_35t"] > 0 and r["heavy_orders_available"] > 0 for r in records))
        if method == "CE-APSO":
            group.update(min_initial_particles=min(r["particles_evaluated"] for r in records),
                         min_initial_unique_plans=min(r["initial_unique_plans"] for r in records),
                         fallback_repairs=total("fallback_repairs"), invalid_decodes=total("invalid_decodes"))
        else:
            group.update({k: total(k) for k in ("unchanged", "new_best", "failed_repairs",
                                                "bulk_only_moves", "bulk_only_new_best")})
            group["unchanged_pct"] = 100 * total("unchanged") / total("iterations")
        groups.append(group)
    write_csv(out / "search_summary.csv", groups)


def replay(root, out, params):
    """Recheck the shared schedules, settings, cutoffs, profit and feasibility of every record."""
    rows, logs = [], []
    checkpoints = CFG["checkpoints"]
    for case, ck in CHECKS.items():
        ins = case_data(case)
        for seed in CFG["algorithm_seeds"]:
            require((root / "starts" / ins.name / f"seed_{seed}.json").is_file(),
                    f"Missing start for {case} seed {seed}")
            start, record = load_start(root, ins, ck["input_sha256"], seed, CFG["start_attempts"])
            check_start(case, seed, start, record["objective"])
            methods = (*METHODS, RULE) if seed == 0 else METHODS
            for method in methods:
                path = root / "runs" / ins.name / f"seed_{seed}" / method / "result.json"
                row = read(path)
                require(row["status"] == "ok" and row["instance"] == ins.name
                        and row["instance_hash"] == ck["input_sha256"] and row["method"] == method
                        and row["checkpoints"] == checkpoints and row["history"], f"Incomplete trial in {path}")
                if method != RULE:
                    require(row["algorithm_seed"] == seed and row["start_hash"] == record["start_hash"]
                            and row["init_s"] == record["init_s"] and row["initial_objective"] == record["objective"]
                            and row["params"] == params["chosen"][method]
                            and row["config"] == params["full"][method], f"Trial settings differ in {path}")
                    logs.append(search_stats(ins, case, seed, row, start))
                elif root == ARCHIVE:
                    require(abs(row["snapshots"][-1]["evaluation"]["objective"] - ck["rule_profit"]) < 1e-6,
                            f"Wrong rule objective for {case}")
                rows.extend(summarize(ins, row))
        exact = read(root / "compact" / ins.name / "result.json")
        small = case.startswith("ISG1_")
        expected = [checkpoints[-1]] if small else checkpoints
        require(exact["instance"] == ins.name and exact["method"] == "Gurobi"
                and exact["checkpoints"] == expected
                and [s["checkpoint_s"] for s in exact["snapshots"]] == expected,
                f"Unexpected solver observations for {case}")
        if small and exact["metadata"]["global_optimal"]:
            require(abs(exact["metadata"]["objective"] - ck["proven_optimum"]) < 1e-5,
                    f"Optimal profit differs for {case}")
        rows.extend(summarize(ins, exact))
    require(len(rows) == 865 and len(logs) == 180, "Incomplete comparison experiment")
    write_csv(out / "metrics.csv", rows)
    diagnostics(out, logs)
    print(f"Recalculated {len(rows)} checkpoint records and {len(logs)} search diagnostics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE,
                        help="included archive or a complete 600-second study from run.py")
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    root, out = args.input.resolve(), args.out.resolve()
    require(out != BASE and not any(out.is_relative_to(p) for p in
            (root, ARCHIVE, BASE / "tuning", BASE / "instances", BASE / "dispatch")),
            "Choose an output directory separate from the input files.")
    source = BASE / "parameters.json" if root == ARCHIVE else root / "parameters.json"
    params = settings(source)
    key = dict(source="published" if root == ARCHIVE else str(root), configuration=digest(params))
    with output_session(out, "source.json", key):
        if root == ARCHIVE:
            subprocess.run([sys.executable, "-B", str(BASE / "tune.py"), "--verify",
                            "--out", str(out / "tuning")], check=True)
            require(settings(out / "tuning" / "parameters.json") == params,
                    "Frozen settings do not match the evaluation.")
        verify()
        design_tables(out)
        replay(root, out, params)
        validate.validate(root, out / "validation")
        stats = report.read_metrics(out / "metrics.csv")
        report.tables(stats, out)
        report.figure(stats, out)
        report.comparisons(stats, out)
        report.summary(stats, out)
        (out / "README.txt").write_text(report.NOTES, encoding="utf-8")
    print("Completed verification and reporting:", out)


if __name__ == "__main__":
    main()

