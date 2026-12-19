# Intelligent truck dispatching at Diantai

**Quick check** — Run `python -B reproduce.py` in the extracted directory to replay the archived experiments, verify parameter selection, and regenerate the computational tables and time profiles. See the English instructions below.

## 中文使用说明

### 1. 先查看已有结果

解压后进入 `Diantai-code` 文件夹。建议使用 64 位 Python 3.11，论文实验使用 Python 3.11.5。新环境中先安装依赖。

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

Windows 也可以在安装好依赖后双击 **Verify-results.bat**。此入口读取归档结果，在本地重算利润和排名，生成 `reproduced/`。它不会启动长时间搜索，也不需要 Gurobi 许可证。

只想看筛选结果时，打开包内 `tuning/table.csv` 查看三种算法各组合的平均名次，打开 `tuning/trials.csv` 查看 120 次调参的逐次结果。原始调参记录在 `tuning/trials/`，正式实验记录在 `archive/`。

| 修订稿位置 | 对应程序 | 复核后在 reproduced 下查看 |
| --- | --- | --- |
| 第 7 页和附录 A，第 17–25 页 | dispatch/compact.py 实现完整紧凑模型，dispatch/timed_compact.py 处理限时回调，validate.py 独立重建路径与服务时刻 | validation/endpoints.csv、validation/stops.csv |
| 附录 B，第 26–29 页 | dispatch/ce_apso.py、dispatch/ce_moves.py、dispatch/core.py、dispatch/warmstart.py | search_runs.csv、validation/examples.csv |
| 附录 C，第 30–32 页 | dispatch/legacy.py 生成算例，dispatch/heuristics.py 实现 Manual-EDD，dispatch/alns.py 实现两种 ALNS | table_C2.csv、table_C3.csv |
| 附录 C，第 33–34 页 | dispatch/design.py 构造候选参数，tune.py 执行筛选与参数冻结 | table_C4.csv、tuning/candidates.csv、tuning/trials.csv、tuning/ranking.csv、tuning/table.csv、tuning/parameters.json |
| 正文第 9–12 页和附录 D，第 35–39 页 | run.py、dispatch/jobs.py、dispatch/timing.py 执行实验及记录时间点，report.py 生成结果 | table_D1.csv 至 table_D4.csv、figure_D1.csv、figure_D1.svg、comparisons.csv、decomposition.csv、paired.csv、summary.json |
| 正文的算法行为与单车案例 | reproduce.py 汇总初代、修复及算子记录，validate.py 重算案例 | search_summary.csv、validation/examples.csv、validation/differences.csv |

`metrics.csv` 有 865 条观测记录。算法种子、时间点和不同方法的记录来自同一批算例。每个算例只做一次人工规则和一次 Gurobi 求解。人工规则在多个时间点记录的是同一个方案。订单数按完成的集装箱和散货订单合计。每车单数、公里/单先在每次运行内算出，再取平均。金额为元，距离为公里，服务时刻和工时以小时计。

### 2. 复核或重新运行参数筛选

下方第一条命令回放原始调参记录，第二条从头求解。可以任选一条。

```sh
python -B tune.py --verify --out verified_tuning
python -B tune.py --run --workers 4 --out rerun_tuning
```

ISG2 与 ISG4 各取 5 个开发算例，算例种子为 1–5，算法种子为 0。每个算法的 P0–P3 使用同一批实例与公共起点，各运行 60 秒，共 120 次。每法的搜索预算为 40 分钟。单进程顺序执行的总预算为 2 小时。使用 4 个进程时按开发算例分配任务。每个算法在每个算例内按利润由高到低排名，并列取平均名次。先比较平均名次，再按平均相对损失和候选标签依次打破平局。归档结果依次选出 CE-APSO P1、ALNS-1 P1、ALNS-2 P3。

### 3. 从筛选到正式实验

完整求解要求已配置 Gurobi 且许可证支持所需规模。下例使用上一步重新筛选后生成的文件。想使用论文锁定的组合时，省略 `--parameters rerun_tuning/parameters.json`。默认读取根目录的 `parameters.json`。

```sh
python -m pip install gurobipy==12.0.3
python -B run.py --parameters rerun_tuning/parameters.json --workers 4 --case all --method all --seed all --seconds 600 --out full_study
python -B reproduce.py --input full_study --out rerun_report
```

四个规模各 5 个正式算例，算例种子为 11–15，三个搜索算法的种子为 0、1、2。每个算例和种子形成一个任务，同一任务的三种算法共用初始方案、初始构造用时和 600 秒上限。四个时间点为 10、60、300、600 秒。正式重跑会产生 180 次随机搜索、20 次 Manual-EDD 和 20 次 Gurobi 求解。Gurobi 单独串行求解，每例使用 1 个线程、种子 0，无外部起始解。ISG1 记录最终结果，仅在证优后将最优值用于相应时间点。ISG2–ISG4 从环境初始化和建模起计时，报告时限内可行解、最终上界和间隙。

中断后使用相同参数、并行度和输出目录即可续跑。新试验请选用新的输出目录。程序会校验已完成的记录。搜索受运行环境、负载和求解器版本影响，重新运行可能改变名次、路线与利润。

### 4. 短时测试

以下命令只用于检查流程。请将测试输出与正式实验分开保存。

```sh
python -B tune.py --run --case ISG2_S1 --seconds 3 --out smoke_tuning
python -B run.py --case ISG1_S11 --seed 0 --method heuristics --seconds 5 --out smoke_search
python -B run.py --case ISG2_S11 --method Gurobi --seconds 10 --out smoke_model
```

## English replication guide

Install the dependencies from `requirements.txt` in 64-bit Python 3.11. Run commands from the extracted directory. The scripts resolve supplied inputs relative to their own location. Output directories are relative to the current working directory.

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

The archive contains ten development instances, 20 evaluation instances and their shared starts. Each development case has 12 trials. Each evaluation case has nine stochastic runs, one rule-based schedule and one compact solve. The published inputs use generated orders and coordinates. The examples of company orders, the ten-day company chart, the interface and the financial estimates in the manuscript are descriptive material. This package covers the computational study and contains no private company system or customer records.

**Selection.** `dispatch/design.py` defines the four settings per algorithm. The effective settings include defaults in `dispatch/ce_apso.py` and `dispatch/alns.py`. For each method and case, `tune.py` ranks the four profits in descending order with midranks for ties within 1e-7 yuan. The lowest average rank wins. Mean relative loss and then the candidate label break ties. The selected numerical settings feed directly into `run.py`. Omitting `--parameters` uses the published settings. Verification compares the recomputed choices with the supplied controls after ranking.

**Execution.** Each development trial receives 60 seconds. Each evaluation search receives 600 seconds including its share of common initialization. The published study used four workers with one numerical thread each. The default is one worker. Rerun the same command to resume a matching study. Fresh comparisons need separate output directories. Install `gurobipy==12.0.3` and configure a suitable license for fresh MILP solves. Each compact solve uses a single solver thread and seed zero. The same wall-clock limit may produce different solutions on another machine.

**Records.** The archive keeps assignments, checkpoint times, objective components, incumbent histories and solver diagnostics. Shared starting schedules are in `starts/` beneath the two data directories. The original search and model logic is packaged with a standalone runner. Record formats have been standardized, including a single snapshot for the small exact solves and a common Gurobi method label. The program validates the archived schedules and recomputes each metric. It writes the new analysis to `reproduced/` by default. Check `reproduced/README.txt` for statistical definitions. CSV output is UTF-8. The SVG figure can be opened in a browser.

**Schedule diagnostics.** In `search_summary.csv` the fraction of unchanged trials is the total unchanged iterations divided by total iterations. For ALNS-2 the repair operator group counts each bulk-only improvement once. `validation/examples.csv` and `validation/stops.csv` show the routes for instances 1-1, 1-3, 4-5 and 2-2. `validation/differences.csv` compares complete schedules at the times or between the methods used in the text.

