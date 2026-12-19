"""Gurobi setup and status handling for the compact model."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np


class SolverFailure(RuntimeError):
    """A solver failure with machine-readable status."""

    def __init__(self, message: str, metadata: dict):
        super().__init__(message)
        self.metadata = {"solver": "Gurobi", "global_optimal": False,
                         "global_infeasible": False, **metadata}


def _version(gp):
    return ".".join(map(str, gp.gurobi.version()))


@contextmanager
def environment(config):
    """Open one Gurobi environment per independent solve."""
    try:
        import gurobipy as gp
    except (ImportError, OSError) as exc:
        raise SolverFailure(
            "Cannot import gurobipy. Install a compatible Python package in this environment.",
            {"status": "gurobi_import_error"}) from exc
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", int(config.solver_log))
            env.start()
            yield gp, env
    except gp.GurobiError as exc:
        code = int(exc.errno)
        if code == 10009:
            status, reason = "gurobi_license_error", "Gurobi authorization unavailable."
        elif code == 10010:
            status, reason = "gurobi_size_limit", "Model exceeds the permitted size."
        else:
            status, reason = "gurobi_error", str(exc)
        raise SolverFailure(f"Gurobi error {code}. {reason}", {
            "status": status, "gurobi_error_code": code, "solver_version": _version(gp)
        }) from exc


def _configure(model, config):
    from gurobipy import GRB
    model.Params.Threads = config.threads
    model.Params.Seed = config.solver_seed
    model.Params.DualReductions = 0  # distinguish infeasible from unbounded
    model.ModelSense = GRB.MAXIMIZE


def _status(gp, code):
    for label in ("OPTIMAL", "INFEASIBLE", "INF_OR_UNBD", "UNBOUNDED", "CUTOFF",
                  "ITERATION_LIMIT", "NODE_LIMIT", "TIME_LIMIT", "SOLUTION_LIMIT",
                  "INTERRUPTED", "NUMERIC", "SUBOPTIMAL", "INPROGRESS", "USER_OBJ_LIMIT",
                  "WORK_LIMIT", "MEM_LIMIT", "LOCALLY_OPTIMAL", "LOCALLY_INFEASIBLE"):
        if code == getattr(gp.GRB, label, None):
            return label
    return f"GUROBI_STATUS_{code}"


LIMITS = {"TIME_LIMIT", "NODE_LIMIT", "ITERATION_LIMIT", "INTERRUPTED", "SOLUTION_LIMIT",
          "WORK_LIMIT", "MEM_LIMIT", "USER_OBJ_LIMIT", "SUBOPTIMAL"}


def _number(gp, value):
    if value is not None and np.isfinite(value) and abs(value) < gp.GRB.INFINITY:
        return float(value)
    return None
