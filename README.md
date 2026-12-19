# Intelligent truck dispatching at Diantai

**Quick check** — Run `python -B reproduce.py` in the extracted directory to replay the archived experiments, verify parameter selection, and regenerate the computational tables and time profiles.

## Replication guide

### 1. Review the archived results

Extract the archive and run the commands from the `Diantai-code` directory. We recommend 64-bit Python 3.11. The experiments reported in the paper used Python 3.11.5. In a new environment, install the dependencies before running the replication script:

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

On Windows, you can also double-click **Verify-results.bat** after installing the dependencies. Both options read the archived results, recompute profits and rankings locally, and write the results to `reproduced/`. Neither starts a new search or requires a Gurobi license.

To inspect the tuning results without running any scripts, open `tuning/table.csv` for the average rank of each parameter setting for all three algorithms, or `tuning/trials.csv` for the individual results of all 120 trials. The raw tuning records are in `tuning/trials/`, and the evaluation records are in `archive/`.

| Location in the revised manuscript | Implementation | Files to inspect in `reproduced/` after verification |
| --- | --- | --- |
| Main text, p. 7, and Appendix A, pp. 17–25 | `dispatch/compact.py` implements the full compact model, `dispatch/timed_compact.py` handles callbacks for time-limited solves, and `validate.py` independently reconstructs routes and service times. | `validation/endpoints.csv`, `validation/stops.csv` |
| Appendix B, pp. 26–29 | `dispatch/ce_apso.py`, `dispatch/ce_moves.py`, `dispatch/core.py`, `dispatch/warmstart.py` | `search_runs.csv`, `validation/examples.csv` |
| Appendix C, pp. 30–32 | `dispatch/legacy.py` generates instances, `dispatch/heuristics.py` implements Manual-EDD, and `dispatch/alns.py` implements both ALNS variants. | `table_C2.csv`, `table_C3.csv` |
| Appendix C, pp. 33–34 | `dispatch/design.py` defines the candidate settings, and `tune.py` evaluates them and saves the selected settings for the evaluation runs. | `table_C4.csv`, `tuning/candidates.csv`, `tuning/trials.csv`, `tuning/ranking.csv`, `tuning/table.csv`, `tuning/parameters.json` |
| Main text, pp. 9–12, and Appendix D, pp. 35–39 | `run.py`, `dispatch/jobs.py`, and `dispatch/timing.py` run the experiments and record results at each checkpoint. `report.py` generates the reports. | `table_D1.csv` through `table_D4.csv`, `figure_D1.csv`, `figure_D1.svg`, `comparisons.csv`, `decomposition.csv`, `paired.csv`, `summary.json` |
| Algorithm behavior and single-truck examples in the main text | `reproduce.py` summarizes the initial population, repairs, and operator usage. `validate.py` recomputes the examples. | `search_summary.csv`, `validation/examples.csv`, `validation/differences.csv` |

`metrics.csv` contains 865 observations. All methods, algorithm seeds, and checkpoints refer to the same set of evaluation instances. Each instance has one Manual-EDD run and one Gurobi solve. Manual-EDD reports the same schedule at every checkpoint.

Order counts include completed container and bulk cargo orders. Orders per truck and kilometers per order are calculated for each run before averaging across runs. Monetary amounts are in yuan, distances in kilometers, and service times and work durations in hours.

### 2. Verify or rerun parameter selection

Choose one command: the first replays the archived tuning trials, and the second reruns them from scratch.

```sh
python -B tune.py --verify --out verified_tuning
python -B tune.py --run --workers 4 --out rerun_tuning
```

Tuning uses five development instances from ISG2 and five from ISG4, with instance seeds 1–5 and algorithm seed 0. For each algorithm, all four settings (P0–P3) use the same instances and starting schedules. Each trial runs for 60 seconds. The 120 trials have a search budget of 40 minutes per algorithm, or two hours in total when run sequentially. With four workers, the program distributes tasks by development instance.

`dispatch/design.py` defines the four settings per algorithm. The effective settings include defaults in `dispatch/ce_apso.py` and `dispatch/alns.py`. For each algorithm and instance, `tune.py` ranks the four settings by profit, highest first. Profits within 1e-7 yuan of one another receive the average of the tied ranks. The lowest average rank across instances wins. Mean relative loss and then the candidate label break ties. The archived trials selected **P1 for CE-APSO**, **P1 for ALNS-1**, and **P3 for ALNS-2**. Verification compares the recomputed choices with the supplied controls after ranking.

### 3. Run the full evaluation after tuning

The full evaluation requires Gurobi and a license that supports the model sizes used in the study. The example uses the settings saved by the tuning rerun in step 2. To use the published settings instead, omit `--parameters rerun_tuning/parameters.json`. By default, `run.py` reads `parameters.json` from the project root.

```sh
python -m pip install gurobipy==12.0.3
python -B run.py --parameters rerun_tuning/parameters.json --workers 4 --case all --method all --seed all --seconds 600 --out full_study
python -B reproduce.py --input full_study --out rerun_report
```

The evaluation uses five instances in each of four size groups, with instance seeds 11–15. All three search algorithms use seeds 0, 1, and 2. Each combination of an instance and an algorithm seed forms one task. Within a task, the three algorithms share the same starting schedule and initialization time. Each search has a 600-second limit that includes its share of initialization. Results are recorded at 10, 60, 300, and 600 seconds. A full rerun produces 180 stochastic searches, 20 Manual-EDD runs, and 20 Gurobi solves. The published study used four workers with one numerical thread each. The default is one worker.

Gurobi solves run separately and sequentially, with one solver thread, seed 0, and no external starting solution. For ISG1, the program records the final result and reports the optimal value at a checkpoint only if Gurobi has proved optimality by then. For ISG2–ISG4, the time budget includes environment initialization and model construction. The report lists feasible solutions found within the time limit, the final upper bound, and the optimality gap.

To resume an interrupted study, rerun the command with the same parameters, worker count, and output directory. The program checks completed records before resuming. Use a new output directory for each new experiment. Differences in the computing environment, system load, or solver version can change rankings, routes, and profits even under the same time limit.

### 4. Run smoke tests

Use these short runs only to check the workflow. Keep their output separate from the full evaluation results.

```sh
python -B tune.py --run --case ISG2_S1 --seconds 3 --out smoke_tuning
python -B run.py --case ISG1_S11 --seed 0 --method heuristics --seconds 5 --out smoke_search
python -B run.py --case ISG2_S11 --method Gurobi --seconds 10 --out smoke_model
```

## Command reference

The scripts resolve supplied inputs relative to their own location. Output directories are relative to the current working directory.

| Purpose | Command |
| --- | --- |
| Replay the full archive without a solver | `python -B reproduce.py` |
| Recompute the tuning ranks and selected parameters | `python -B tune.py --verify --out verified_tuning` |
| Repeat all 120 development trials | `python -B tune.py --run --workers 4 --out rerun_tuning` |
| Check evaluation inputs and deterministic controls | `python -B run.py --verify` |
| Repeat the study using the newly selected settings | `python -B run.py --parameters rerun_tuning/parameters.json --workers 4 --case all --method all --seed all --seconds 600 --out full_study` |
| Validate new runs and generate the tables and figure | `python -B reproduce.py --input full_study --out rerun_report` |
| Rebuild Appendix D from recorded metrics alone | `python -B report.py --input archive --out report` |
| Independently check the schedules and examples | `python -B validate.py --input archive --out validation` |

## Archive and diagnostics

The archive contains ten development instances, 20 evaluation instances and their shared starts. Each development case has 12 trials. Each evaluation case has nine stochastic runs, one rule-based schedule and one compact solve. The published inputs use generated orders and coordinates. The examples of company orders, the ten-day company chart, the interface and the financial estimates in the manuscript are descriptive material. This package covers the computational study and contains no private company system or customer records.

**Records.** The archive keeps assignments, checkpoint times, objective components, incumbent histories and solver diagnostics. Shared starting schedules are in `starts/` beneath the two data directories. The original search and model logic is packaged with a standalone runner. Record formats have been standardized, including a single snapshot for the small exact solves and a common Gurobi method label. The program validates the archived schedules and recomputes each metric. It writes the new analysis to `reproduced/` by default. Check `reproduced/README.txt` for statistical definitions. CSV output is UTF-8. The SVG figure can be opened in a browser.

**Schedule diagnostics.** In `search_summary.csv` the fraction of unchanged trials is the total unchanged iterations divided by total iterations. For ALNS-2 the repair operator group counts each bulk-only improvement once. `validation/examples.csv` and `validation/stops.csv` show the routes for instances 1-1, 1-3, 4-5 and 2-2. `validation/differences.csv` compares complete schedules at the times or between the methods used in the text.

