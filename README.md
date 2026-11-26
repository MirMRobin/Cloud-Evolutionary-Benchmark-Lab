# Cloud Evolutionary Benchmark Lab

A reproducible research tool for studying how crossover choice changes adaptive Differential Evolution (DE), with a companion simulation for constrained cloud task placement.

The initial study is deliberately aligned with your existing work on adaptive DE crossover strategies. The included DE method uses a success-history style update of `F` and `CR` (a compact experimental implementation, not a claim of exact JADE/LSHADE reproduction) and compares binomial, exponential, blend, and semi-consecutive crossover under equal objective-evaluation budgets.

## Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cebl --runs 10 --dimensions 10 30 --evaluations 6000
pytest
```

Or use `python -m cebl.cli ...` after installation. Results are written to `results/runs.csv`, `results/summary.json`, and (when Matplotlib is installed) `results/summary.png`.

## Included algorithms

- Mutation: `DE/rand/1` and `current-to-best/1` through the Python API.
- Crossovers: binomial, exponential, blend, and semi-consecutive.
- Bound handling: reflection into the feasible interval.
- Adaptation: successful trial parameters update `F` and `CR`; disable with `DEConfig(adaptation=False)` for fixed-parameter runs.
- Objectives: Sphere, Rastrigin, and Rosenbrock, all minimized.

Every run records seed, function, dimension, crossover, final best value, evaluation count, and generation count. Re-run comparison conditions with the same seed list. The suite currently uses the same seed index across crossover variants to support paired analysis; extend seed handling deliberately for new protocols.

## Cloud task-placement simulation

`allocate_tasks(tasks, nodes)` places tasks under CPU and memory constraints using a deterministic best-fit heuristic. It is a small, synthetic simulator for validating objective definitions and comparing scheduling policies; it is not a Kubernetes integration or a production performance model. A next research extension is to encode placements as candidate vectors and compare DE against first-fit/best-fit on generated workloads, measuring feasibility, utilization, makespan, and scheduling overhead.

## Research direction

A project-specific roadmap describes the next study: evolutionary placement under changing workloads, with explicit feasibility checks and heuristic baselines. See [docs/research-roadmap.md](docs/research-roadmap.md).

## Reproducibility and interpretation

- Results depend on the declared bounds, population, evaluation budget, parameter defaults, and seed.
- Standard functions are software checks and method demonstrations; they are not the CEC benchmark suite. Use official benchmark code/data and cite its version before reporting CEC results.
- The bundled crossover names follow the project definitions. In particular, blend and semi-consecutive operators need to be described precisely if used in a paper.
- No algorithm is presented as universally superior. Use adequate independent runs, report uncertainty and per-run data, and compare at equal function-evaluation budgets.

## Verification

The checked-in test suite covers repeatability, exact evaluation budgets, Sphere convergence on the test configuration, each crossover operator, and placement feasibility/rejection. The browser demo JavaScript was syntax-checked and its benchmark and placement controls were exercised with a DOM stub. The Python CLI was run on 240 benchmark trials; run counts and evaluation budgets were inspected and its plot output was generated.

## Layout

```text
index.html                 interactive research dashboard
src/cebl/                  DE implementation and command-line interface
tests/                     correctness tests
docs/                      research roadmap
results/demo/              reproducible run data and figure
```

## License

MIT. See `LICENSE`.
