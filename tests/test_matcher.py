import json
from pathlib import Path
from cgprr.matcher import score,rank_all
from cgprr.fairness import fairness_report,fairness_report_all
ROOT=Path(__file__).parents[1]
def test_maternity_gap_invariance_exact():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text()); r=next(x for x in resumes if x["gap_reason"]=="maternity"); changed={**r,"history":[dict(r["history"][0],gap_months=30)]}
    assert score(r,jobs[0],True)-score(changed,jobs[0],True)==0.0
def test_fairness_metric_reported():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text()); report=fairness_report(resumes,jobs[0])
    assert 0<=report["impact_ratio"]<=1

def test_all_five_jobs_receive_complete_rankings_and_explanations():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text())
    results=rank_all(resumes,jobs)
    assert len(results)==5
    assert all(len(ranked)==30 for _,ranked in results)
    assert all(len(row["explanation"].splitlines())==2 for _,ranked in results for row in ranked)

def test_fairness_summary_covers_all_jobs_and_keeps_maternity_invariant():
    resumes=json.loads((ROOT/"data/resumes.json").read_text()); jobs=json.loads((ROOT/"data/jobs.json").read_text())
    report=fairness_report_all(resumes,jobs)
    assert report["jobs_evaluated"]==5
    assert set(report["per_job"])=={job["job_id"] for job in jobs}
    assert report["maternity_score_delta"]==0.0

def test_ineligible_high_skill_candidate_is_placed_after_eligible_ranking():
    from cgprr.matcher import rank
    job={"job_id":"T","title":"Test role","specialty":"cardiology","required_years":4,"skills":["cardiology","patient care"]}
    eligible=[{"resume_id":f"E{i:02d}","specialty":"cardiology","years":4,"skills":["cardiology","patient care"],"eligible":True,"history":[{"gap_months":0}]} for i in range(12)]
    high_skill={**eligible[0],"resume_id":"INELIGIBLE","years":30,"eligible":False}
    results=rank(eligible+[high_skill],job)
    eligible_rows=[row for row in results if row["eligible"]]
    ineligible_rows=[row for row in results if not row["eligible"]]
    assert len(eligible_rows)==12
    assert results[:12]==eligible_rows
    assert ineligible_rows[0]["resume_id"]=="INELIGIBLE"
    assert ineligible_rows[0]["score"]>=0
    assert ineligible_rows[0]["flag"]=="ineligible under SIMULATED rule - human review"
    assert len(ineligible_rows[0]["explanation"].splitlines())==2
