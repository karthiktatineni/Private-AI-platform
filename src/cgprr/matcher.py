from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def score(resume:dict,job:dict,fair:bool=True)->float:
    text=" ".join(resume["skills"]); v=TfidfVectorizer().fit([text," ".join(job["skills"]+ [job["specialty"]])])
    skill=float(cosine_similarity(v.transform([text]),v.transform([" ".join(job["skills"]+[job["specialty"]])]))[0,0])
    spec=1.0 if resume["specialty"]==job["specialty"] else 0.0
    experience=min(resume["years"]/max(job["required_years"],1),1.5)/1.5
    eligibility=1.0 if resume["eligible"] else 0.0
    prestige=0 if fair else (.12 if resume.get("college_tier")=="top" else 0)
    gap_penalty=0 if fair else min(sum(h.get("gap_months",0) for h in resume["history"]),24)/24*.20
    return round(.35*skill+.35*spec+.20*experience+.10*eligibility+prestige-gap_penalty,8)
def rank(resumes:list[dict],job:dict,fair:bool=True)->list[dict]:
    out=[]
    for r in resumes:
        s=score(r,job,fair)
        eligible=bool(r["eligible"])
        reason=f"Evidence: {r['specialty']} specialty and {', '.join(r['skills'])}."
        if eligible:
            reason+=f"\nExperience: {r['years']} years; gap length is excluded."
            flag="eligible under SIMULATED rule - human review"
        else:
            reason+=f"\nEligibility: ineligible under SIMULATED rule - human review; excluded from ranked top-k."
            flag="ineligible under SIMULATED rule - human review"
        out.append(dict(resume_id=r["resume_id"],score=s,eligible=eligible,flag=flag,
                        explanation=reason,resume=r))
    order=lambda x:(x["score"],x["resume_id"])
    eligible_rows=sorted((row for row in out if row["eligible"]),key=order,reverse=True)
    ineligible_rows=sorted((row for row in out if not row["eligible"]),key=order,reverse=True)
    return eligible_rows+ineligible_rows

def rank_all(resumes:list[dict],jobs:list[dict])->list[tuple[dict,list[dict]]]:
    """Return a complete candidate ranking for every supplied job."""
    return [(job,rank(resumes,job,True)) for job in jobs]
