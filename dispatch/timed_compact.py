"""Wall-clock trajectory for the independent ISG2 to ISG4 compact solves."""
from __future__ import annotations

import math
from dataclasses import asdict
from types import SimpleNamespace

from .compact import _build, _recover
from .core import evaluate_solution
from .gurobi_support import environment, _configure, _number, _status, _version
from .timing import SearchClock, SearchExpired

GUROBI = "Compact-MILP"


def _incumbent_reader(ins, variables):
    """Adapt callback values to the original compact decoder without changing the fleet."""
    *maps, groups = variables
    entries = [(i, k, var) for i, mapping in enumerate(maps) for k, var in mapping.items()]
    handles = [var for _, _, var in entries]

    def recover(model):
        active = [{} for _ in maps]
        for (i, key, _), value in zip(entries, model.cbGetSolution(handles)):
            if value > .5:
                active[i][key] = SimpleNamespace(X=value)
        return _recover(ins, (*active, [list(group) for group in groups]))
    return recover


def _validated(ins, plan, objective):
    ev = evaluate_solution(ins, plan)
    if not ev.feasible or not math.isclose(ev.objective, objective, rel_tol=1e-9, abs_tol=1e-5):
        raise ValueError(f"Gurobi incumbent failed replay: {ev.reason} {ev.objective} vs {objective}")
    return ev


def solve_timed(ins, cfg, points, on_checkpoint=None):
    """One cold solve, including environment and build time in the wall budget."""
    if points[-1] != cfg.time_limit_s:
        raise ValueError("The last checkpoint must equal the Gurobi budget")
    clock = SearchClock(ins, cfg.time_limit_s, checkpoints=points, on_checkpoint=on_checkpoint)
    with environment(cfg) as (gp, env), gp.Model("compact_dispatch", env=env) as model:
        _configure(model, cfg)
        model.Params.MIPGap = model.Params.MIPGapAbs = 0.0
        model.Params.FeasibilityTol = model.Params.IntFeasTol = 1e-9
        variables = _build(ins, gp, model)
        model.update()
        recover = _incumbent_reader(ins, variables)
        cb = gp.GRB.Callback
        errors = []

        def callback(m, where):
            # Gurobi swallows Python callback exceptions. Propagate them after optimize().
            try:
                if where not in (cb.MIP, cb.MIPSOL) or errors or clock.expired():
                    return
                if where == cb.MIPSOL:
                    value = m.cbGet(cb.MIPSOL_OBJ)
                    if value > clock.best_value + 1e-8:
                        plan = recover(m)
                        clock.consider(plan, _validated(ins, plan, value))
            except Exception as exc:
                errors.append(exc)
                m.terminate()

        build_s = clock.elapsed()
        remaining = max(0., cfg.time_limit_s - build_s)
        model.Params.TimeLimit = remaining
        model.optimize(callback)
        elapsed = clock.elapsed()
        if errors:
            raise errors[0]
        status = _status(gp, int(model.Status))
        if status not in ("OPTIMAL", "TIME_LIMIT", "INFEASIBLE"):
            raise RuntimeError(f"Gurobi stopped with {status}")
        upper = native = gap = None
        if status != "INFEASIBLE":
            try:
                upper = _number(gp, model.ObjBound)
            except (AttributeError, gp.GurobiError):
                pass  # Time limit before the root bound was computed.
        if model.SolCount:
            native = float(model.ObjVal)
            final = _recover(ins, variables)
            ev = _validated(ins, final, native)
            clock.consider(final, ev)  # SearchClock rejects post-budget improvements.
            gap = _number(gp, model.MIPGap)
        if status == "OPTIMAL" and native is None:
            raise RuntimeError("Missing optimal incumbent")
        if status == "INFEASIBLE" and clock.history:
            raise RuntimeError("Infeasible model with a feasible incumbent")
        if clock.history and (native is None or native < clock.best_value - 1e-5):
            raise RuntimeError("Callback incumbent contradicts solver result")
        if upper is not None and native is not None and upper < native - 1e-5:
            raise RuntimeError("Upper bound below an incumbent")
        try:
            clock.finish(GUROBI, None, {})
        except SearchExpired:
            if clock.history:
                raise
        best = clock.best_value if clock.history else None
        proven = (status == "OPTIMAL" and elapsed <= cfg.time_limit_s and best is not None
                  and math.isclose(best, native, rel_tol=1e-9, abs_tol=1e-5))
        outcome = ("optimal" if proven else "infeasible" if status == "INFEASIBLE" else
                   "limit_feasible" if best is not None else "limit_no_incumbent")
        meta = dict(method=GUROBI, solver="Gurobi", solver_version=_version(gp),
                    config=asdict(cfg), status=outcome, solver_status=status,
                    solver_runtime_s=float(model.Runtime), solver_time_limit_s=remaining,
                    solver_objective=native, solver_relative_gap=gap, global_upper_bound=upper,
                    global_optimal=proven, global_infeasible=status == "INFEASIBLE",
                    objective=best, build_s=build_s, runtime_s=elapsed,
                    variables=int(model.NumVars), constraints=int(model.NumConstrs),
                    nodes=float(model.NodeCount), solver_solution_count=int(model.SolCount))
    return dict(metadata=meta, snapshots=clock.snapshots, history=clock.history)
