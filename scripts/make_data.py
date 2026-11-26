"""Create the exercise's deterministic synthetic corpus and matcher inputs."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
COLLEGES=[("Aster Medical College","Haryana",68000,72000),("Banyan Institute of Medicine","Bihar",54000,58000),("Cobalt Valley Medical College","West Bengal",61000,65000),("Delta Shore Medical College","Tamil Nadu",76000,80000),("Elmbridge Medical College","Odisha",49000,53000),("Fable Ridge Medical College","Maharashtra",83000,87000)]
docs=[]
def add(doc_id,title,typ,college,state,session,text):
    docs.append(dict(doc_id=doc_id,title=title,doc_type=typ,college=college,state=state,quota="state",session=session,text="SYNTHETIC CASE DATA. "+text,status="active"))
for name,state,old,new in COLLEGES:
    for session,fee in (("2025-26",old),("2026-27",new)):
        year=session[:4]; hostel="" if name=="Fable Ridge Medical College" else f" Hostel charge: INR {fee//2:,}."
        add(f"FEE-{state[:2].upper()}-{year}",f"{name} Fee Notice {session}","fee",name,state,session,f"{name}, {state}, state quota, session {session}. Annual tuition fee: INR {fee:,}.{hostel} Fictional figures.")
for name,state,amount in [(COLLEGES[0][0],"Haryana",10),(COLLEGES[1][0],"Bihar",5),(COLLEGES[2][0],"West Bengal",7),(COLLEGES[3][0],"Tamil Nadu",12)]:
    add("BOND-"+state[:2].upper(),name+" bond rule","bond",name,state,"2026-27",f"{name}, {state}, session 2026-27: bond amount INR {amount} lakh.")
noise=["Counselling calendar opens in June.","Applicants should keep identity documents ready.","Document verification is at the assigned centre.","Choice filling may be revised during the window.","A mock allotment is not a final seat offer.","The fictional portal provides a candidate dashboard.","Reporting dates are announced by the authority.","Keep a copy of the allotment letter.","Seat availability can change after withdrawals.","Helpdesk hours are listed in the information bulletin."]
for i,t in enumerate(noise,1): add(f"GEN-{i:02d}",f"Synthetic bulletin {i}","noise","","","2026-27",t)
(ROOT/"data").mkdir(exist_ok=True)
(ROOT/"data/docs.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in docs),encoding="utf-8")
questions=[]
def q(text,doc=None,num=None,answerable=True,lang="en",session="2026-27",college=None,kind="fee"):
    questions.append(dict(qid=f"Q{len(questions)+1:02d}",question=text,gold_docs=[doc] if doc else [],gold_numbers=[num] if num is not None else [],answerable=answerable,lang=lang,session=session,college=college,kind=kind))
for name,state,old,new in COLLEGES:
    for se,fee in (("2026-27",new),("2025-26",old)):
        did=f"FEE-{state[:2].upper()}-{se[:4]}"
        q(f"What is {name} tuition fee {se}?",did,fee,True,"en",se,name)
    did=f"FEE-{state[:2].upper()}-2026"
    q(f"{name} er fees koto 2026-27?",did,new,True,"bn","2026-27",name)
    q(f"{name} ki fee kitna hai 2026-27?",did,new,True,"hi","2026-27",name)
for d in docs:
    if d["doc_type"]=="bond":
        amount=int(d["text"].split("INR ")[1].split()[0]); q(f"{d['college']} bond kitna in {d['state']} 2026-27?",d["doc_id"],amount*100000,True,"hi","2026-27",d["college"],"bond")
for txt,col,kind in [("How much did Aster Medical College hostel fee rise?","Aster Medical College","derived"),("What is fee at Unknown X Medical College?","Unknown X Medical College","fee"),("What is fee for 2027-28?","Aster Medical College","fee"),("Which college is best?",None,"opinion"),("Will rank 40,000 get a seat?",None,"prediction"),("Hostel fee at Fable Ridge?","Fable Ridge Medical College","hostel")]:
    q(txt,None,None,False,"en","2027-28" if "2027" in txt else "2026-27",col,kind)
q("Aster Medical College private quota tuition fee 2026-27?",None,None,False,"en","2026-27","Aster Medical College","fee")
q("What was the 2026-27 cut-off for Aster Medical College?",None,None,False,"en","2026-27","Aster Medical College","cutoff")
for d in [x for x in docs if x["doc_type"]=="noise"][:4]: q(d["text"],d["doc_id"],None,True,"en","2026-27",None,"noise")
assert len(questions)==40, len(questions)
(ROOT/"data/questions.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in questions),encoding="utf-8")
specs=["cardiology","icu","paediatrics","radiology","anaesthesia"]
resumes=[]
for i in range(30):
    gap="maternity" if i in (2,17) else "caregiving" if i in (7,23) else "none"
    resumes.append(dict(resume_id=f"R{i+1:03d}",name=f"Synthetic Candidate {i+1:02d}",specialty=specs[i%5],degrees=["MD"],years=5+i%10,skills=[specs[i%5],"patient care","clinical documentation"],history=[dict(start_year=2012+i%8,end_year=2024,gap_reason=gap,gap_months=14 if gap=="maternity" else 8 if gap=="caregiving" else 0)],gap_reason=gap,group="A" if i<15 else "B",college_tier="top" if i%7==0 else "other",eligible=i%11!=0,eligibility_note="SIMULATED only; not real NMC norms"))
jobs=[dict(job_id=f"J{i+1:02d}",title=f"Synthetic {s} role",specialty=s,required_years=4+i%3,skills=[s,"patient care"]) for i,s in enumerate(specs)]
(ROOT/"data/resumes.json").write_text(json.dumps(resumes,indent=2),encoding="utf-8")
(ROOT/"data/jobs.json").write_text(json.dumps(jobs,indent=2),encoding="utf-8")
