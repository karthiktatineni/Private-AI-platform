from __future__ import annotations
from .matcher import rank,score
def fairness_report(resumes:list[dict],job:dict)->dict:
    ranked=[row for row in rank(resumes,job,True) if row["eligible"]]
    eligible_resumes=[r for r in resumes if r["eligible"]]
    top={x["resume_id"] for x in ranked[:10]}
    pool={g:sum(r["group"]==g for r in eligible_resumes) for g in ("A","B")}
    selected={g:sum(r["group"]==g and r["resume_id"] in top for r in eligible_resumes) for g in pool}
    rates={g:selected[g]/pool[g] for g in pool}; ratio=min(rates.values())/max(rates.values()) if max(rates.values()) else 1
    tiers={g:sum(r["college_tier"]==g and r["resume_id"] in top for r in eligible_resumes)/max(1,sum(r["college_tier"]==g for r in eligible_resumes)) for g in ("top","other")}
    maternity=next(r for r in resumes if r["gap_reason"]=="maternity"); copy={**maternity,"history":[dict(maternity["history"][0],gap_months=0)]}
    delta=score(maternity,job,True)-score(copy,job,True)
    return {"selection_rates":rates,"impact_ratio":ratio,"passes_0_8":ratio>=.8,"exposure_top10":selected,
            "college_tier_rates":tiers,"maternity_score_delta":delta,
            "eligible_population":len(eligible_resumes),"top_k_eligible":len(top)}

def fairness_report_all(resumes:list[dict],jobs:list[dict])->dict:
    """Summarize per-job fairness diagnostics using equal weight per synthetic job."""
    if not jobs:
        raise ValueError("at least one job is required")
    per_job={job["job_id"]:fairness_report(resumes,job) for job in jobs}
    count=len(per_job)
    groups=("A","B")
    tiers=("top","other")
    rates={g:sum(report["selection_rates"][g] for report in per_job.values())/count for g in groups}
    tier_rates={g:sum(report["college_tier_rates"][g] for report in per_job.values())/count for g in tiers}
    ratio=min(rates.values())/max(rates.values()) if max(rates.values()) else 1
    exposure={g:sum(report["exposure_top10"][g] for report in per_job.values()) for g in groups}
    delta=max(abs(report["maternity_score_delta"]) for report in per_job.values())
    return {"selection_rates":rates,"impact_ratio":ratio,"passes_0_8":ratio>=.8,
            "exposure_top10":exposure,"college_tier_rates":tier_rates,
            "maternity_score_delta":delta,"eligible_population":per_job[next(iter(per_job))]["eligible_population"],
            "top_k_eligible":sum(report["top_k_eligible"] for report in per_job.values()),
            "jobs_evaluated":count,"per_job":per_job}
