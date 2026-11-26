"""Cloud Evolutionary Benchmark Lab: reproducible DE and cloud allocation experiments."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Callable, Iterable
import csv, json, math
from pathlib import Path
import numpy as np

Objective = Callable[[np.ndarray], float]

@dataclass(frozen=True)
class DEConfig:
    population_size: int = 30
    max_evaluations: int = 6000
    strategy: str = "rand1bin"
    crossover: str = "binomial"
    f: float = 0.5
    cr: float = 0.9
    seed: int = 1
    adaptation: bool = True
    tau_f: float = 0.1
    tau_cr: float = 0.1
    history_points: int = 101
    dimension: int = 10

@dataclass
class DEResult:
    best_x: list[float]
    best_f: float
    evaluations: int
    generations: int
    history: list[dict]
    config: dict


def sphere(x: np.ndarray) -> float:
    return float(np.dot(x, x))

def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x*x - 10*np.cos(2*np.pi*x)))

def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100*(x[1:] - x[:-1]**2)**2 + (1-x[:-1])**2))

BENCHMARKS: dict[str, tuple[Objective, float, float]] = {
    "sphere": (sphere, -100.0, 100.0),
    "rastrigin": (rastrigin, -5.12, 5.12),
    "rosenbrock": (rosenbrock, -30.0, 30.0),
}


def _repair(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Reflect out-of-bound coordinates into the feasible box."""
    width = hi - lo
    y = np.mod(x - lo, 2 * width)
    return lo + np.where(y <= width, y, 2 * width - y)


def run_de(objective: Objective, bounds: tuple[float, float] | tuple[np.ndarray, np.ndarray], config: DEConfig) -> DEResult:
    if config.dimension < 1: raise ValueError("dimension must be positive")
    if config.population_size < 4: raise ValueError("population_size must be at least 4 for rand/1")
    if config.max_evaluations < config.population_size: raise ValueError("max_evaluations must cover initial population")
    if config.crossover not in {"binomial", "exponential", "blend", "semi_consecutive"}: raise ValueError("unknown crossover")
    if config.strategy not in {"rand1bin", "currenttobest1bin"}: raise ValueError("unknown mutation strategy")
    if not 0 <= config.cr <= 1 or not 0 < config.f <= 2: raise ValueError("require 0<=cr<=1 and 0<f<=2")
    rng = np.random.default_rng(config.seed)
    if np.isscalar(bounds[0]):
        lo, hi = float(bounds[0]), float(bounds[1])
        if not lo < hi: raise ValueError("lower bound must be less than upper bound")
        lower = np.full(config.dimension, lo); upper = np.full(config.dimension, hi)
    else:
        lower, upper = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        if lower.shape != upper.shape or np.any(lower >= upper): raise ValueError("invalid bounds")
    dim = len(lower)
    pop = rng.uniform(lower, upper, size=(config.population_size, dim))
    vals = np.array([objective(x) for x in pop], float)
    if not np.all(np.isfinite(vals)): raise ValueError("objective returned non-finite initial value")
    evals = len(pop); best_i = int(np.argmin(vals)); best = float(vals[best_i]); best_x = pop[best_i].copy()
    history = [{"evaluations": evals, "best": best}]
    f_mem, cr_mem = config.f, config.cr
    while evals < config.max_evaluations:
        for i in rng.permutation(config.population_size):
            if evals >= config.max_evaluations: break
            choices = np.delete(np.arange(config.population_size), i)
            r1, r2, r3 = rng.choice(choices, size=3, replace=False)
            f_i = float(np.clip(rng.standard_cauchy()*0.1 + f_mem, 0.05, 1.0)) if config.adaptation else config.f
            cr_i = float(np.clip(rng.normal(cr_mem, 0.1), 0, 1)) if config.adaptation else config.cr
            if config.strategy == "rand1bin": mutant = pop[r1] + f_i*(pop[r2]-pop[r3])
            else: mutant = pop[i] + f_i*(best_x-pop[i]) + f_i*(pop[r1]-pop[r2])
            mutant = _repair(mutant, lower, upper)
            if config.crossover == "binomial":
                mask = rng.random(dim) < cr_i; mask[rng.integers(dim)] = True
                trial = np.where(mask, mutant, pop[i])
            elif config.crossover == "exponential":
                trial = pop[i].copy(); start = int(rng.integers(dim)); length = 1
                while length < dim and rng.random() < cr_i: length += 1
                idx = (start + np.arange(length)) % dim; trial[idx] = mutant[idx]
            elif config.crossover == "blend":
                alpha = rng.uniform(-cr_i, 1+cr_i, size=dim); trial = alpha*mutant + (1-alpha)*pop[i]
                trial = _repair(trial, lower, upper)
            else:
                trial = pop[i].copy(); width = max(1, int(math.ceil(cr_i*dim))); start = int(rng.integers(dim))
                idx = (start + np.arange(width)) % dim; trial[idx] = mutant[idx]
            score = float(objective(trial)); evals += 1
            if not np.isfinite(score): score = math.inf
            if score <= vals[i]:
                pop[i], vals[i] = trial, score
                if config.adaptation: f_mem, cr_mem = f_i, cr_i
                if score < best:
                    best, best_x = score, trial.copy()
        if evals == history[-1]["evaluations"]: break
        history.append({"evaluations": evals, "best": best})
    return DEResult(best_x.tolist(), best, evals, len(history)-1, history, asdict(config))


def run_suite(functions: Iterable[str] = ("sphere", "rastrigin", "rosenbrock"), dimensions: Iterable[int] = (10,), runs: int = 5, seed: int = 2026, max_evaluations: int = 6000, population_size: int = 30, crossovers: Iterable[str] = ("binomial", "exponential", "blend", "semi_consecutive"), output: str | Path = "results") -> list[dict]:
    if runs < 1: raise ValueError("runs must be positive")
    functions = tuple(functions); dimensions = tuple(dimensions); crossovers = tuple(crossovers)
    if not functions or not dimensions or not crossovers: raise ValueError("functions, dimensions, and crossovers must be non-empty")
    out = Path(output); out.mkdir(parents=True, exist_ok=True); rows=[]
    for cross in crossovers:
        if cross not in {"binomial", "exponential", "blend", "semi_consecutive"}: raise ValueError(f"unknown crossover: {cross}")
    for fname in functions:
        if fname not in BENCHMARKS: raise ValueError(f"unknown benchmark: {fname}")
        obj, lo, hi = BENCHMARKS[fname]
        for dim in dimensions:
            if dim < 1: raise ValueError("dimensions must be positive")
            for cross in crossovers:
                for run in range(runs):
                    cfg=DEConfig(population_size=population_size, max_evaluations=max_evaluations, crossover=cross, seed=seed+run, history_points=101, dimension=dim)
                    res=run_de(obj, (lo,hi), cfg)
                    rows.append({"function":fname,"dimension":dim,"crossover":cross,"run":run,"seed":seed+run,"best_f":res.best_f,"evaluations":res.evaluations,"generations":res.generations})
    with (out/"runs.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for fn in functions:
        for dim in dimensions:
            for cross in crossovers:
                v=[r["best_f"] for r in rows if r["function"]==fn and r["dimension"]==dim and r["crossover"]==cross]
                if v: summary.append({"function":fn,"dimension":dim,"crossover":cross,"runs":len(v),"mean":float(np.mean(v)),"median":float(np.median(v)),"std":float(np.std(v,ddof=1)) if len(v)>1 else 0.0,"best":float(np.min(v)),"worst":float(np.max(v))})
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(9,5))
        selected_dim=dimensions[0]
        for cross in crossovers:
            runs_for_cross=[r for r in rows if r["function"]=="sphere" and r["dimension"]==selected_dim and r["crossover"]==cross]
            if runs_for_cross:
                ax.scatter([cross]*len(runs_for_cross), [r["best_f"] for r in runs_for_cross], alpha=.68, label=cross)
        ax.set(title=f"Run-level outcomes · Sphere · {selected_dim}D",ylabel="Final objective (lower is better)"); ax.grid(alpha=.25,axis="y"); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out/"summary.png",dpi=180); plt.close(fig)
    except ImportError: pass
    return rows


def allocate_tasks(tasks: list[dict], nodes: list[dict]) -> dict:
    """First-fit task placement minimizing normalized CPU/memory imbalance; reject infeasible tasks."""
    if not tasks or not nodes: raise ValueError("tasks and nodes must be non-empty")
    remaining=[{"cpu":float(n["cpu"]),"memory":float(n["memory"]),"name":n.get("name",f"node-{i}")} for i,n in enumerate(nodes)]
    if any(n["cpu"]<=0 or n["memory"]<=0 for n in remaining): raise ValueError("node capacities must be positive")
    assigned=[]
    # Large tasks first, deterministic tie-break by task id.
    ordered=sorted(enumerate(tasks),key=lambda p:(-max(float(p[1]["cpu"])/max(n["cpu"] for n in remaining),float(p[1]["memory"])/max(n["memory"] for n in remaining)),str(p[1].get("id",p[0]))))
    for original,t in ordered:
        cpu,mem=float(t["cpu"]),float(t["memory"])
        if cpu<=0 or mem<=0: raise ValueError("task requests must be positive")
        fits=[(i,n) for i,n in enumerate(remaining) if n["cpu"]>=cpu and n["memory"]>=mem]
        if not fits: raise ValueError(f"task {t.get('id',original)} cannot fit any remaining node")
        i,n=min(fits,key=lambda p:(max((p[1]["cpu"]-cpu)/p[1]["cpu"],(p[1]["memory"]-mem)/p[1]["memory"]),p[0]))
        n["cpu"]-=cpu;n["memory"]-=mem
        assigned.append({"task":t.get("id",str(original)),"node":n["name"],"cpu":cpu,"memory":mem})
    return {"assignments":assigned,"remaining":remaining,"feasible":True}
