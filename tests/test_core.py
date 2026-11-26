import numpy as np
import pytest
from cebl import DEConfig, run_de, sphere, rastrigin, allocate_tasks

def test_sphere_converges_and_budget_exact():
    r=run_de(sphere,(-5.12,5.12),DEConfig(population_size=20,max_evaluations=1000,seed=42))
    assert r.evaluations==1000
    assert r.best_f < 2.0

def test_all_crossovers_run_and_repeat():
    for cross in ["binomial","exponential","blend","semi_consecutive"]:
        cfg=DEConfig(population_size=8,max_evaluations=80,crossover=cross,seed=7)
        a=run_de(rastrigin,(-5.12,5.12),cfg); b=run_de(rastrigin,(-5.12,5.12),cfg)
        assert a.best_f==b.best_f
        assert a.evaluations==80

def test_budget_below_population_rejected():
    with pytest.raises(ValueError): run_de(sphere,(-1,1),DEConfig(population_size=8,max_evaluations=7))

def test_allocation_feasible_and_conserves_capacity():
    r=allocate_tasks([{"id":"a","cpu":2,"memory":4},{"id":"b","cpu":1,"memory":2}], [{"name":"n1","cpu":4,"memory":8}])
    assert r["feasible"] and len(r["assignments"])==2
    assert r["remaining"][0]["cpu"]==1 and r["remaining"][0]["memory"]==2

def test_allocation_rejects_overcommit():
    with pytest.raises(ValueError): allocate_tasks([{"id":"a","cpu":5,"memory":1}], [{"cpu":4,"memory":8}])

def test_run_suite_supports_multiple_dimensions_and_outputs(tmp_path):
    from cebl import run_suite
    rows=run_suite(['sphere'],[2,3],runs=2,seed=9,max_evaluations=40,population_size=8,crossovers=['binomial'],output=tmp_path)
    assert len(rows)==4
    assert {r['dimension'] for r in rows}=={2,3}
    assert all(r['evaluations']==40 for r in rows)
    assert (tmp_path/'runs.csv').exists() and (tmp_path/'summary.json').exists()
