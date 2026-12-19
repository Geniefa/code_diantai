"""Arc-based Compact MILP for the same schedules as dispatch.core.

No route pool or pricing is involved. The outer path cover dispatches trucks,
and the inner paths are sequential pickup-deliveries on each empty leg.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import math
import time

from .core import EPS, Instance, Solution, Evaluation, evaluate_solution
from .gurobi_support import environment, _configure, _status, _number, _version, LIMITS


@dataclass(frozen=True)
class CompactConfig:
    time_limit_s: float = 3600.0
    threads: int = 1
    solver_seed: int = 0
    solver_log: bool = False

    def __post_init__(self):
        if not (0 < self.time_limit_s < math.inf):
            raise ValueError("Set a finite positive time limit")
        if type(self.threads) is not int or not 1 <= self.threads <= 1024:
            raise ValueError("Invalid thread count")
        if type(self.solver_seed) is not int or not 0 <= self.solver_seed <= 2_000_000_000:
            raise ValueError("Invalid solver seed")


@dataclass
class CompactResult:
    solution: Solution | None
    evaluation: Evaluation | None
    metadata: dict


def _build(ins, gp, m):
    ids, bids = ins.container_ids, ins.bulk_ids
    if not ids or not ins.trucks:
        raise ValueError("At least one mandatory order and one vehicle required")
    fleet = defaultdict(list)
    for v in ins.truck_ids:
        tr = ins.trucks[v]
        fleet[tr.capacity_t, tr.fixed_cost].append(v)
    types = sorted(fleet)
    n, nb = len(ids), len(bids)
    I, B, K = range(n), range(nb), range(len(types))
    jobs = [ins.containers[i] for i in ids]
    bulk = [ins.bulks[b] for b in bids]
    tt, km, duty = ins.travel_time, ins.distance, ins.max_work_time_h
    # A mandatory factory service starts by its deadline. Even an import
    # must finish within one duty after that event. All times are nonnegative.
    horizon = max(0., max(o.window_end for o in jobs),
                  max((b.due for b in bulk), default=0.)) + duty
    q, binary = gp.quicksum, gp.GRB.BINARY
    link = m.addConstr
    # Decision variables. The start of service at the first, middle and
    # last node of each mandatory order is s, f and e, respectively.
    s = m.addVars(n, ub=horizon, name="s")
    f = m.addVars(n, ub=horizon, name="f")
    e = m.addVars(n, ub=horizon, name="e")
    origin = m.addVars(n, ub=horizon, name="origin")
    rank = m.addVars(n, lb=1., ub=n, name="rank")
    use = m.addVars(n, len(K), vtype=binary, name="type")
    first = m.addVars(n, len(K), vtype=binary, name="start")
    last = m.addVars(n, vtype=binary, name="end")
    y = m.addVars(n, nb, vtype=binary, name="host")
    head = m.addVars(n, nb, vtype=binary, name="head")
    tail = m.addVars(n, nb, vtype=binary, name="tail")
    direct = m.addVars(n, vtype=binary, name="direct")
    pickup = m.addVars(nb, ub=horizon, name="pickup")
    seq = m.addVars(nb, lb=0, ub=nb, name="bulk_rank")
    dur = [b.service_pickup + tt(b.pickup, b.delivery) + b.service_delivery for b in bulk]
    finish = [e[i] + jobs[i].service_end for i in I]
    # Safe optimistic first-start and last-finish bounds. Nothing about
    # a direct arc is assumed on an empty leg which might include a detour.
    lo, hi, begin_slot, end_slot, before, after = [], [], [], [], [], []
    distance = gp.LinExpr()
    for i, o in enumerate(jobs):
        link(finish[i] <= horizon, f"horizon[{i}]")
        if o.kind == "export":
            link(f[i] >= o.window_start, f"factory_open[{i}]")
            link(finish[i] <= o.window_end, f"terminal_due[{i}]")
            link(e[i] >= f[i] + o.service_middle + tt(o.middle, o.end), f"loaded[{i}]")
            begin_slot.append(s[i] + o.service_start)
            end_slot.append(f[i])
            before.append(o.start)
            after.append(o.middle)
            lo.append(max(o.window_start, o.service_start) + o.service_middle
                      + tt(o.middle, o.end) + o.service_end)
            hi.append(o.window_end - o.service_end - o.service_middle
                      - tt(o.middle, o.end) - o.service_start)
            distance += km(o.middle, o.end)
        else:
            link(s[i] >= o.window_start, f"terminal_open[{i}]")
            link(f[i] <= o.window_end, f"factory_due[{i}]")
            link(f[i] >= s[i] + o.service_start + tt(o.start, o.middle), f"loaded[{i}]")
            begin_slot.append(f[i] + o.service_middle)
            end_slot.append(e[i])
            before.append(o.middle)
            after.append(o.end)
            lo.append(o.window_start + o.service_start + tt(o.start, o.middle)
                      + o.service_middle + o.service_end)
            hi.append(o.window_end - o.service_start - tt(o.start, o.middle))
            distance += km(o.start, o.middle)
        link(begin_slot[i] <= end_slot[i], f"slot[{i}]")
        link(s[i] <= hi[i], f"latest_start[{i}]")
        link(finish[i] >= lo[i], f"earliest_finish[{i}]")
        link(origin[i] <= s[i], f"origin_before_start[{i}]")
        link(finish[i] <= origin[i] + duty, f"duty[{i}]")
        link(q(use[i,k] for k in K) == 1, f"one_type[{i}]")
        for k in K:
            link(first[i,k] <= use[i,k], f"start_type[{i},{k}]")

    # Outer path cover. Increasing order ranks rule out even zero-time cycles.
    arcs = [(i,j) for i in I for j in I if i != j and
            lo[i] + tt(jobs[i].end, jobs[j].start) <= hi[j] + EPS]
    x = m.addVars(arcs, vtype=binary, name="arc")
    for k in K:
        link(q(first[i,k] for i in I) <= len(fleet[types[k]]), f"fleet[{k}]")
    for i in I:
        start_i = q(first[i,k] for k in K)
        link(x.sum("*",i) + start_i == 1, f"pred[{i}]")
        link(x.sum(i,"*") + last[i] == 1, f"succ[{i}]")
        link(origin[i] >= s[i] - horizon * (1-start_i), f"first_time[{i}]")
    for i,j in arcs:
        a = x[i,j]
        t = tt(jobs[i].end, jobs[j].start)
        link(s[j] >= finish[i] + t - (horizon+t)*(1-a), f"continuity[{i},{j}]")
        link(rank[j] >= rank[i] + 1 - n*(1-a), f"order[{i},{j}]")
        link(origin[j] <= origin[i] + horizon*(1-a), f"depart_upper[{i},{j}]")
        link(origin[j] >= origin[i] - horizon*(1-a), f"depart_lower[{i},{j}]")
        for k in K:
            link(use[i,k] <= use[j,k] + 1-a, f"same_type[{i},{j},{k}]")
        distance += km(jobs[i].end, jobs[j].start)*a

    # An optional order is picked up and delivered before the next
    # pickup. Any waiting after pickup can move to the delivery's exit.
    for b, order in enumerate(bulk):
        served = q(y[i,b] for i in I)
        link(served <= 1, f"once[{b}]")
        link(pickup[b] >= order.ready * served, f"ready[{b}]")
        link(pickup[b] <= (order.due-dur[b]) * served, f"due[{b}]")
        link(seq[b] <= nb * served, f"bulk_rank_on[{b}]")
        distance += km(order.pickup, order.delivery) * served
    pairs = [(b,d) for b in B for d in B if b != d and
             bulk[b].ready + dur[b] + tt(bulk[b].delivery, bulk[d].pickup)
             + dur[d] <= bulk[d].due + EPS]
    hops = m.addVars([(i,b,d) for i in I for b,d in pairs], vtype=binary, name="hop")
    for i in I:
        link(direct[i] + q(head[i,b] for b in B) == 1, f"slot_start[{i}]")
        link(direct[i] + q(tail[i,b] for b in B) == 1, f"slot_end[{i}]")
        t = tt(before[i], after[i])
        link(end_slot[i] >= begin_slot[i] + t - (horizon+t)*(1-direct[i]),
             f"empty_leg[{i}]")
        distance += km(before[i], after[i]) * direct[i]
        for b,o in enumerate(bulk):
            able = [k for k in K if types[k][0] + EPS >= o.weight_t]
            link(y[i,b] <= q(use[i,k] for k in able), f"capacity[{i},{b}]")
            link(head[i,b] + hops.sum(i,"*",b) == y[i,b], f"bulk_pred[{i},{b}]")
            link(tail[i,b] + hops.sum(i,b,"*") == y[i,b], f"bulk_succ[{i},{b}]")
            t0 = tt(before[i], o.pickup)
            t1 = dur[b] + tt(o.delivery, after[i])
            link(pickup[b] >= begin_slot[i]+t0-(horizon+t0)*(1-head[i,b]),
                 f"enter[{i},{b}]")
            link(end_slot[i] >= pickup[b]+t1-(horizon+t1)*(1-tail[i,b]),
                 f"exit[{i},{b}]")
            distance += km(before[i],o.pickup)*head[i,b] + km(o.delivery,after[i])*tail[i,b]
    # Every bulk is used at most once, so these links can be aggregated over hosts.
    for b,d in pairs:
        active = hops.sum("*",b,d)
        t = dur[b] + tt(bulk[b].delivery, bulk[d].pickup)
        link(pickup[d] >= pickup[b]+t-(horizon+t)*(1-active), f"bulk_chain[{b},{d}]")
        link(seq[d] >= seq[b]+1-(nb+1)*(1-active), f"bulk_order[{b},{d}]")
        distance += km(bulk[b].delivery, bulk[d].pickup)*active

    total = sum(o.revenue for o in jobs) + q(bulk[b].revenue*y[i,b] for i in I for b in B)
    activation = q(types[k][1]*first[i,k] for i in I for k in K)
    m.setObjective(total - activation - ins.distance_cost*distance, gp.GRB.MAXIMIZE)
    return first, x, y, head, hops, [fleet[t] for t in types]


def _recover(ins, variables):
    first, links, y, head, hops, groups = variables
    ids, bids = ins.container_ids, ins.bulk_ids
    plan = Solution.empty(ins)
    def active(d):
        return [key for key,v in d.items() if v.X > .5]
    def follow(destination, start, nxt, keys):
        seen = set()
        while start is not None:
            if start in seen:
                raise RuntimeError("Cycle in compact solution")
            seen.add(start)
            destination.append(keys[start])
            start = nxt.get(start)
    nxt = dict(active(links))
    for i,k in sorted(active(first)):
        truck = groups[k].pop(0)
        follow(plan.routes[truck], i, nxt, ids)
    successors = defaultdict(dict)
    for i,b,d in active(hops):
        successors[i][b] = d
    for i,b in active(head):
        follow(plan.bulk_of[ids[i]], b, successors[i], bids)
    if {(ids[i],bids[b]) for i,b in active(y)} != {
            (c,b) for c,L in plan.bulk_of.items() for b in L}:
        raise RuntimeError("Disconnected optional assignments")
    return plan


def solve_compact(instance: Instance, config: CompactConfig | None = None, *,
                  export_lp: str | Path | None = None) -> CompactResult:
    """Run one independent reference solve. No heuristic solutions are injected."""
    cfg = config or CompactConfig()
    start = time.perf_counter()
    solution = ev = None
    with environment(cfg) as (gp,env), gp.Model("compact_dispatch", env=env) as m:
        _configure(m,cfg)
        m.Params.TimeLimit = cfg.time_limit_s
        m.Params.MIPGap = m.Params.MIPGapAbs = 0.0
        m.Params.FeasibilityTol = m.Params.IntFeasTol = 1e-9
        variables = _build(instance,gp,m)
        m.update()
        build_s = time.perf_counter()-start
        if export_lp is not None:
            Path(export_lp).parent.mkdir(parents=True,exist_ok=True)
            m.write(str(export_lp))
        m.optimize()
        code = int(m.Status)
        status = _status(gp, code)
        opt = status == "OPTIMAL"
        proven_infeasible = status == "INFEASIBLE"
        upper = gap = None
        if opt or status in LIMITS:
            try:
                upper = _number(gp,m.ObjBound)
            except (AttributeError,gp.GurobiError):
                pass
            if m.SolCount:
                solution = _recover(instance,variables)
                ev = evaluate_solution(instance,solution)
                if not ev.feasible or not math.isclose(ev.objective, m.ObjVal, rel_tol=1e-9, abs_tol=1e-5):
                    raise RuntimeError(f"Compact incumbent failed replay: {ev.reason}, {ev.objective} vs {m.ObjVal}")
                gap = _number(gp,m.MIPGap)
                if upper is not None:
                    if upper < ev.objective - max(1e-5,1e-9*abs(ev.objective)):
                        raise RuntimeError("Invalid upper bound for the recovered solution")
                    upper = max(upper,ev.objective)
        if opt and ev is None:
            raise RuntimeError("Gurobi reported an optimum without an incumbent")
        if opt:
            upper = ev.objective
        label = ("optimal" if opt else "infeasible" if proven_infeasible else
                 "limit_feasible" if solution else "limit_no_incumbent"
                 if status in LIMITS else "solver_error")
        metadata = dict(method="Compact-MILP", solver="Gurobi", solver_version=_version(gp),
                        status=label, solver_status=status, solver_status_code=code,
                        global_optimal=opt, global_infeasible=proven_infeasible,
                        objective=ev.objective if ev else None, global_upper_bound=upper,
                        solver_relative_gap=gap, solver_runtime_s=float(m.Runtime),
                        solver_solution_count=int(m.SolCount), variables=int(m.NumVars),
                        constraints=int(m.NumConstrs), nodes=float(m.NodeCount), build_s=build_s,
                        config=asdict(cfg))
    metadata["runtime_s"] = time.perf_counter()-start
    return CompactResult(solution,ev,metadata)
