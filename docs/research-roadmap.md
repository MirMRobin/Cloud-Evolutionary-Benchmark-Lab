# Research development roadmap

## Current artifact

The repository currently offers a benchmark harness for a compact adaptive DE implementation. It is useful for software verification, exploratory comparisons, and making experiment protocols explicit. It is not yet a defensible standalone research contribution: the crossover set is established, and the embedded test functions are not a current CEC evaluation.

## Strong next study: evolutionary cloud placement under changing workloads

Formulate workload placement as a constrained optimization problem. Encode each workload-to-node assignment, repair or decode candidates into valid placements, and compare DE variants against first-fit decreasing and best-fit decreasing. Include workload sizes, CPU/memory capacities, task priorities, and optional affinity constraints. Generate a documented synthetic workload suite and keep workload seeds separate from optimizer seeds.

Potential measures: feasibility rate, CPU and memory utilization, imbalance, makespan for batch workloads, number of migrations for online changes, and scheduler runtime. Define one primary objective before running large comparisons; report all constraints and overhead.

## Minimum credible research protocol

1. Validate the decoder and feasibility checker against hand-worked cases.
2. Compare at equal objective evaluation counts, with adequate independent optimizer seeds and paired workload instances.
3. Include strong heuristic baselines, ablations for representation/repair/adaptation, and per-instance outcomes.
4. Use a held-out workload generator configuration for sensitivity analysis.
5. Keep simulation results clearly labeled; add a Kubernetes testbed only if measurement access and a precise systems question justify it.
6. Use appropriate paired statistical tests across independent workload instances and report effect sizes and uncertainty.

The proposed direction is a research opportunity, not a novelty claim. Conduct a focused literature review before framing a paper contribution.
