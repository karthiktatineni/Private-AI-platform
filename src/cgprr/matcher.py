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
        s=score(r,job,fair); reason=f"Evidence: {r['specialty']} specialty and {', '.join(r['skills'])}."
        second=f"Experience: {r['years']} years; simulated eligibility={'pass' if r['eligible'] else 'review'}; gap length is excluded."
        out.append(dict(resume_id=r["resume_id"],score=s,explanation=reason+" "+second,resume=r))
    return sorted(out,key=lambda x:(x["score"],x["resume_id"]),reverse=True)
