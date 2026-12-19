"""Reproduce Appendix D and the numerical comparisons from a complete metrics.csv."""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal as D, ROUND_HALF_UP
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / "parameters.json").read_text(encoding="utf-8"))
GROUPS = {g: [f"{g}_S{s}" for s in CFG["instance_seeds"]] for g in CFG["scales"]}
CASES = [c for group in GROUPS.values() for c in group]
SEEDS, TIMES = CFG["algorithm_seeds"], CFG["checkpoints"]
END = TIMES[-1]
CE, A1, A2 = "CE-APSO", "ALNS-1", "ALNS-2"
RULE, GB = "Manual-EDD", "Gurobi"
SEARCH = (CE, A1, A2)
METRICS = ("profit", "bulk_revenue", "fixed_cost", "travel_cost", "trucks", "trucks_35t",
           "bulk_orders", "bulk_over_25t", "heavy_revenue", "distance_km", "service_pct",
           "jobs_per_truck", "km_per_job")
TOL = D("1e-8")


def number(row, name):
    value = row.get(name)
    if value is None or not value.strip():
        raise ValueError(f"Missing {name} for {row['instance']} {row['method']}")
    x = D(value)
    if not x.is_finite():
        raise ValueError(f"Invalid {name} for {row['instance']} {row['method']}")
    # Bulk tariffs in the input instances are recorded to a tenth of a yuan.
    return x.quantize(D("0.1"), rounding=ROUND_HALF_UP) if name in (
        "bulk_revenue", "heavy_revenue") else x


def read_metrics(path):
    """Require all planned replications. Never use a missing incumbent as a zero."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            case = row["instance"].removeprefix("legacy_")
            method = row["method"]
            t = D(row["checkpoint_s"])
            if case not in CASES or method not in (*SEARCH, RULE, GB) or t not in TIMES:
                raise ValueError(f"Unexpected instance, method or time on line {line}")
            seed = D(row["seed"]) if method in SEARCH else None
            if seed is not None and seed not in SEEDS:
                raise ValueError(f"Unknown algorithm seed on line {line}")
            if row["status"] in ("failed", "missing", "error"):
                raise ValueError(f"Unusable result on line {line}")
            # The rule is run once. The same output may appear at several cutoffs.
            key = case, method, END if method == RULE else int(t), seed
            if key in rows:
                if method == RULE and all(number(row, k) == number(rows[key], k) for k in METRICS):
                    continue
                raise ValueError(f"Duplicate or conflicting result {key}")
            rows[key] = row

    def get(case, method, t, seed=None):
        key = case, method, t, seed
        if key not in rows:
            raise ValueError(f"Missing result {key}. Supply a complete 600-second study.")
        return rows[key]

    stats = {}
    for case in CASES:
        g = get(case, GB, END)
        optimal = g["global_optimal"].strip().lower() in ("true", "1", "1.0")
        ub = number(g, "global_upper_bound")
        rt = number(g, "runtime_s")
        final = number(g, "profit")
        if ub < final - D("1e-5") or (optimal and abs(ub - final) > D("1e-5")):
            raise ValueError(f"Inconsistent bound for {case}")
        previous = {}
        for t in TIMES:
            # The small-instance exact solve has only one observation. Its
            # optimum becomes available only after certified completion.
            result = rows.get((case, GB, t, None))
            if result is None and case.startswith("ISG1_"):
                result = g if optimal and 0 < rt <= t else None
            elif result is None:
                raise ValueError(f"Missing Gurobi observation for {case} at {t} s")
            gp = (number(result, "profit") if result and
                  result.get("status") != "no_incumbent" else None)
            stats[case, GB, t] = dict(profit=gp)
            if t == END:
                stats[case, GB, t].update(ub=ub, mip_gap=100 * number(g, "solver_relative_gap"),
                                          optimal=optimal, runtime=rt)
            for method in (*SEARCH, RULE):
                sample = ([get(case, RULE, END)] if method == RULE else
                          [get(case, method, t, s) for s in SEEDS])
                profits = [number(r, "profit") for r in sample]
                if max(profits) > ub + D("1e-5"):
                    raise ValueError(f"{method} exceeds the certified upper bound for {case}")
                for i, value in enumerate(profits):
                    if value + TOL < previous.get((method, i), value):
                        raise ValueError(f"Decreasing incumbent for {case} {method} at {t} s")
                    previous[method, i] = value
                stat = {"profit": mean(profits), "values": profits}
                if t == END:
                    for key in METRICS[1:]:
                        stat[key] = mean(number(r, key) for r in sample)
                    if method in SEARCH:
                        stat.update(min=min(profits), max=max(profits), sd=stdev(profits))
                    for r in sample:
                        profit = number(r, "container_revenue") + number(r, "bulk_revenue")
                        profit -= number(r, "fixed_cost") + number(r, "travel_cost")
                        if abs(profit - number(r, "profit")) > D("1e-5"):
                            raise ValueError(f"Profit components disagree for {case} {method}")
                stats[case, method, t] = stat
    return stats


def gain(ce, other):
    if not other:
        raise ValueError("Relative gain requires a nonzero comparison profit")
    return 100 * (ce - other) / other


def display(x, places=2):
    if x is None:
        return ""
    v = x.quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return str(v if v else abs(v))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: display(v, 10).rstrip("0").rstrip(".") if isinstance(v, D)
                             else v for k, v in row.items()})


def tables(stats, out):
    """First calculate each row from full precision, then the five-instance means."""
    for table in range(1, 5):
        output = []
        for index, group in enumerate(GROUPS.values(), 1):
            records = []
            for case in group:
                row = {}
                ce = stats[case, CE, END]["profit"]
                if table == 1:
                    g = stats[case, GB, END]
                    row.update(Gurobi_LB=g["profit"], Gurobi_UB=g["ub"], MIP_gap_pct=g["mip_gap"],
                               Manual_EDD=stats[case, RULE, END]["profit"])
                if table in (1, 3):
                    for method in ([CE] if table == 1 else SEARCH):
                        for col in ("profit", "min", "max", "sd"):
                            label = "mean" if col == "profit" else col
                            row[f"{method}_{label}"] = stats[case, method, END][col]
                    for k, method in enumerate((GB, RULE) if table == 1 else (A1, A2), 1):
                        row[f"Gap{k}_pct"] = gain(ce, stats[case, method, END]["profit"])
                else:
                    keys = (("service_pct", "trucks", "km_per_job", "bulk_revenue", "fixed_cost",
                             "travel_cost", "profit") if table == 2 else
                            ("trucks", "service_pct", "jobs_per_truck", "bulk_over_25t", "km_per_job"))
                    for method in ((CE, RULE) if table == 2 else SEARCH):
                        for key in keys:
                            row[f"{method}_{key}"] = stats[case, method, END][key]
                records.append(row)
            avgs = {k: None if k.endswith(("_min", "_max", "_sd")) else
                    mean(row[k] for row in records) for k in records[0]}
            for i, row in enumerate([*records, avgs], 1):
                ident = "Avg." if row is avgs else f"{index}-{i}"
                printed = {"ID": ident}
                for k, value in row.items():
                    cents = k.endswith(("_sd", "_pct", "_trucks", "_km_per_job",
                                        "_jobs_per_truck", "_bulk_over_25t"))
                    printed[k] = display(value, 2 if cents else 0)
                output.append(printed)
        write_csv(out / f"table_D{table}.csv", output)


def signed_rank(deltas):
    """Two-sided exact signed-rank test, enumerating the signs of up to five pairs."""
    d = [v for v in deltas if abs(v) > TOL]
    # Twice the midrank is integral, including when absolute differences tie.
    a = [abs(v) for v in d]
    ranks = [1 + sum(y < x for y in a) + sum(y <= x for y in a) for x in a]
    observed = sum(r for r, v in zip(ranks, d) if v > 0)
    total = sum(ranks)
    w = min(observed, total - observed)
    extreme = 0
    for signs in product((0, 1), repeat=len(d)):
        pos = sum(r * sign for r, sign in zip(ranks, signs))
        extreme += min(pos, total - pos) <= w
    return dict(nonzero_pairs=len(d), W=w / 2, p_two_sided=extreme / (2 ** len(d)))


def compare(stats, cases, t, method):
    pairs = [(stats[c, CE, t], stats[c, method, t]) for c in cases
             if stats[c, method, t]["profit"] is not None]
    a = [x["profit"] for x, y in pairs]
    b = [y["profit"] for x, y in pairs]
    d = [v - u for v, u in zip(a, b)]
    row = dict(matched=len(d), wins=sum(v > TOL for v in d), ties=sum(abs(v) <= TOL for v in d),
               losses=sum(v < -TOL for v in d))
    if d:
        row.update(ce_profit=mean(a), other_profit=mean(b), delta_profit=mean(d),
                   median_delta_profit=median(d),
                   gain_pct=mean(gain(v, u) for v, u in zip(a, b)))
    return row, d


def comparisons(stats, out):
    rows, tests, details = [], [], []
    for group, cases in [*GROUPS.items(), ("All", CASES)]:
        for t in TIMES:
            for method in (A1, A2, RULE, GB):
                ident = dict(group=group, checkpoint_s=t, comparator=method)
                result, d = compare(stats, cases, t, method)
                rows.append({**ident, **result})
                if t != END or method == GB:
                    continue
                if group != "All" and method in (A1, A2):
                    tests.append({**ident, **result, **signed_rank(d)})
                diff = {k: mean(stats[c, CE, t][k] - stats[c, method, t][k] for c in cases)
                        for k in METRICS}
                revenue = diff["bulk_revenue"]
                diff["heavy_share_pct"] = 100 * diff["heavy_revenue"] / revenue if revenue else None
                diff["cost_share_pct"] = (100 * (diff["fixed_cost"] + diff["travel_cost"])
                                          / revenue if revenue else None)
                details.append(dict(group=group, comparator=method, **diff))
    write_csv(out / "paired.csv", tests)
    write_csv(out / "comparisons.csv", rows)
    write_csv(out / "decomposition.csv", details)


def summary(stats, out):
    groups = {}
    for g, cases in [*GROUPS.items(), ("All", CASES)]:
        report = {}
        for m in (*SEARCH, RULE):
            values = [stats[c, m, END] for c in cases]
            record = {key: mean(x[key] for x in values) for key in METRICS}
            if m in SEARCH:
                record["mean_within_instance_sd"] = mean(x["sd"] for x in values)
            record["heavy_orders_served_total"] = int(sum(
                round(x["bulk_over_25t"] * len(x["values"])) for x in values))
            report[m] = record
        solver = [stats[c, GB, END] for c in cases]
        report[GB] = dict(mean_profit=mean(x["profit"] for x in solver),
                          mean_upper_bound=mean(x["ub"] for x in solver),
                          mean_mip_gap_pct=mean(x["mip_gap"] for x in solver),
                          optimal_instances=sum(x["optimal"] for x in solver),
                          mean_runtime_s=mean(x["runtime"] for x in solver))
        groups[g] = report
    heavy = []
    for case in CASES:
        data = json.loads((BASE / "instances" / f"legacy_{case}.json").read_text(encoding="utf-8"))
        heavy.append(sum(o["weight_t"] > 25 for o in data["bulks"].values()))
    proven = [c for c in CASES if stats[c, GB, END]["optimal"]]
    opt_gaps = [-gain(stats[c, CE, END]["profit"], stats[c, GB, END]["profit"]) for c in proven]
    hits = sum(abs(v - stats[c, GB, END]["profit"]) <= D("1e-5")
               for c in proven for v in stats[c, CE, END]["values"])
    data = dict(checkpoint_s=END, groups=groups, instances_with_heavy_orders=sum(bool(n) for n in heavy),
                heavy_orders=sum(heavy), heavy_order_opportunities_per_search_method=sum(heavy) * len(SEEDS),
                proven_instances=proven, CE_optimal_hits=hits, CE_runs_on_proven=len(proven) * len(SEEDS),
                CE_mean_gap_on_proven_pct=mean(opt_gaps) if opt_gaps else None)
    (out / "summary.json").write_text(json.dumps(data, default=float, indent=2) + "\n", encoding="utf-8")


COLORS = {CE: "#005b96", A1: "#c54b14", A2: "#007f70", GB: "#45434d"}
DASHES = {CE: "", A1: "12 7", A2: "9 5 2 5", GB: "2 5"}


def marker(method, x, y):
    shapes = {CE: '<circle r="5.5" stroke="white" fill="#005b96"/>',
              A1: '<rect x="-6" y="-6" width="12" height="12"/>',
              A2: '<path d="M0 -6 L6 5 L-6 5 Z" fill="#007f70" stroke="white"/>',
              GB: '<path d="M0 -9 L9 0 L0 9 L-9 0 Z"/>'}
    return (f'<g transform="translate({x:.2f} {y:.2f})" fill="white" '
            f'stroke="{COLORS[method]}" stroke-width="2">{shapes[method]}</g>')


def line(method, x1, y1, x2, y2):
    dash = f' stroke-dasharray="{DASHES[method]}"' if DASHES[method] else ""
    return (f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
            f'stroke="{COLORS[method]}" stroke-width="3" stroke-linecap="round"{dash}/>')


def figure(stats, out):
    """Four panels. Elapsed seconds use a linear horizontal scale."""
    data = []
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="1020" '
           'viewBox="0 0 1280 1020" font-family="Times New Roman, serif" '
           'font-size="20" fill="#17191d" text-anchor="middle">',
           '<title>Mean profit at four computation times by instance size</title>',
           '<rect width="100%" height="100%" fill="white"/>']
    for k, method in enumerate(COLORS):
        x = 250 + 210 * k
        svg.extend([line(method, x, 36, x+60, 36), marker(method, x+30, 36),
                    f'<text x="{x+72}" y="43" text-anchor="start" font-size="23">{method}</text>'])
    for i, (g, cases) in enumerate(GROUPS.items()):
        values = {m: [] for m in COLORS}
        for t in TIMES:
            row = dict(group=g, checkpoint_s=t)
            for m in COLORS:
                sample = [stats[c, m, t]["profit"] for c in cases]
                n = sum(v is not None for v in sample)
                row[m] = mean(sample) if n == len(cases) else None
                values[m].append(float(row[m])/1000 if row[m] is not None else None)
                if m == GB:
                    row["Gurobi_observed"] = n
            data.append(row)
        lo_x = 95 + (i % 2) * 640
        lo_y = 440 + (i // 2) * 470
        width, height = 515, 325
        obs = [v for s in values.values() for v in s if v is not None]
        a, b = min(obs), max(obs)
        span = max(b-a, 0.01)
        unit = 10 ** math.floor(math.log10(span / 5))
        step = next(s*unit for s in (1, 2, 4, 5, 10) if s*unit >= span/5.3)
        first = math.floor(a/step - 0.15)
        last = math.ceil(b/step + 0.15)

        def yp(v):
            return lo_y - height * (v/step - first) / (last-first)

        xs = [lo_x + width * (0.032 + 0.936 * (t-TIMES[0])/(END-TIMES[0])) for t in TIMES]
        svg.extend([f'<text x="{lo_x+width/2}" y="{lo_y-height-23}" font-weight="bold" '
                    f'font-size="25">({chr(97+i)}) {g}</text>',
                    f'<text transform="translate({lo_x-70} {lo_y-height/2}) rotate(-90)">'
                    'Mean objective value (thousand yuan)</text>',
                    f'<text x="{lo_x+width/2}" y="{lo_y+60}">Computation time (s)</text>'])
        for k in range(first, last + 1):
            y = yp(k*step)
            svg += [f'<path d="M{lo_x} {y:.2f} h{width}" stroke="#d5d9dd"/>',
                    f'<text x="{lo_x-10}" y="{y+6:.2f}" text-anchor="end">{k*step:g}</text>']
        svg.append(f'<path d="M{lo_x} {lo_y-height} v{height} h{width}" '
                   'fill="none" stroke="#34383d" stroke-width="1.5"/>')
        for x, t in zip(xs, TIMES):
            svg.append(f'<text x="{x:.2f}" y="{lo_y+27}">{t}</text>')
        for m in (GB, A1, A2, CE):
            for j in range(1, len(xs)):
                v1, v2 = values[m][j-1:j+1]
                if v1 is not None and v2 is not None:
                    svg.append(line(m, xs[j-1], yp(v1), xs[j], yp(v2)))
        for m in (GB, A1, A2, CE):
            for x, v in zip(xs, values[m]):
                if v is not None:
                    svg.append(marker(m, x, yp(v)))
    write_csv(out / "figure_D1.csv", data)
    (out / "figure_D1.svg").write_text("\n".join([*svg, "</svg>", ""]), encoding="utf-8")


NOTES = """Appendix D
All profits and costs are in yuan. A suffix of _pct denotes a percentage
(8.02 means 8.02%). Gaps use the unrounded instance means. The ID 2-2
denotes the second ISG2 instance, generated with seed 12. Each Avg. row
weights the preceding five instances equally. The three runs of each
search method are averaged within each instance. SD uses divisor two.
Min, Max and SD describe runs within an instance only.

D.1 reports the Gurobi incumbent (LB), the upper bound (UB) and the
solver's relative MIP gap. Gap1 and Gap2 are percentage differences
between CE-APSO and LB or Manual-EDD, respectively. In D.3 these columns
use ALNS-1 and ALNS-2. Positive differences favor CE-APSO.
D.2 and D.4 report service as the share of optional orders served.
Jobs include all mandatory orders plus the bulk orders served.
Compute jobs/truck and km/job within each run before averaging.

Figure D.1 uses the same runs at all four cutoffs. The CSV gives yuan
and the SVG displays thousands of yuan. An ISG1 optimum can appear at an
earlier cutoff only if certified by then. An incomplete Gurobi series has
a gap wherever fewer than five instances have an available incumbent.

comparisons.csv uses CE-APSO minus each comparator on the matched cases.
gain_pct averages 100 * (CE profit - comparator profit) / comparator
profit within the group. All is descriptive because groups share networks.
decomposition.csv reports differences in 600-second means. Costs have
positive signs when CE-APSO spends more. Heavy orders weigh over 25 tons.
heavy_share_pct and cost_share_pct divide the extra heavy-order revenue
and the sum of both extra costs, respectively, by extra bulk revenue.
A zero denominator leaves these fields blank.

paired.csv compares three-run instance means in the eight D.3 tests.
The exact two-sided Wilcoxon signed-rank test drops differences within
1e-8 yuan of zero, uses midranks and enumerates all signs. W is the
smaller rank sum. The reported p-values are unadjusted. Each group has
only five instances. Seeds and checkpoints are not additional pairs.
summary.json includes method means, counts of heavy orders across runs
and optimality comparisons restricted to instances with a proof.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("archive"),
                        help="full study directory containing metrics.csv")
    parser.add_argument("--out", type=Path, default=Path("report"))
    args = parser.parse_args()
    try:
        stats = read_metrics(args.input / "metrics.csv")
        args.out.mkdir(parents=True, exist_ok=True)
        tables(stats, args.out)
        figure(stats, args.out)
        comparisons(stats, args.out)
        summary(stats, args.out)
        (args.out / "README.txt").write_text(NOTES, encoding="utf-8")
    except (OSError, KeyError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Appendix D: {len(CASES)} instances. Tables, figure and statistics in {args.out}")


if __name__ == "__main__":
    main()

