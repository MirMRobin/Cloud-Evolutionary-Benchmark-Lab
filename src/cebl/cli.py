import argparse
from .core import run_suite

def main():
    p=argparse.ArgumentParser(description="Run reproducible DE crossover benchmark experiments")
    p.add_argument("--functions",nargs="+",default=["sphere","rastrigin","rosenbrock"])
    p.add_argument("--dimensions",nargs="+",type=int,default=[10])
    p.add_argument("--runs",type=int,default=5)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--evaluations",type=int,default=6000)
    p.add_argument("--population",type=int,default=30)
    p.add_argument("--output",default="results")
    a=p.parse_args()
    rows=run_suite(a.functions,a.dimensions,a.runs,a.seed,a.evaluations,a.population,output=a.output)
    print(f"Saved {len(rows)} runs to {a.output}")
if __name__=="__main__": main()
