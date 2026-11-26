import json
from pathlib import Path
from cgprr.matcher import score
from cgprr.fairness import fairness_report
ROOT=Path(__file__).parents[1]
def test_maternity_gap_invariance_exact():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text()); r=next(x for x in resumes if x["gap_reason"]=="maternity"); changed={**r,"history":[dict(r["history"][0],gap_months=30)]}
    assert score(r,jobs[0],True)-score(changed,jobs[0],True)==0.0
def test_fairness_metric_reported():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text()); report=fairness_report(resumes,jobs[0])
    assert 0<=report["impact_ratio"]<=1
