from __future__ import annotations
import re
from typing import Protocol
from .corpus import Doc
from .normalize import normalize_query
from .numeric import numeric_guard
from .retrieval import Retriever
class Generator(Protocol):
    def generate(self,question:str,docs:list[Doc])->tuple[str,list[str]]: ...
class ExtractiveGenerator:
    def generate(self,question:str,docs:list[Doc])->tuple[str,list[str]]:
        if not docs:return "I cannot verify that from the synthetic source set.",[]
        q=normalize_query(question,docs); d=docs[0]
        if q.intent=="derived":return "I cannot calculate a change from the available cited facts.",[d.doc_id]
        if q.intent=="bond": return d.text,[d.doc_id]
        if q.intent in ("fee","hostel") and d.doc_type=="fee":
            labels=["Annual tuition fee:","Hostel charge:"]; vals=[x for x in labels if x in d.text]
            snippet="; ".join(next((line.strip() for line in d.text.split(".") if lab in line),"") for lab in vals)
            return snippet,[d.doc_id]
        return d.text,[d.doc_id]
class NaiveGenerator:
    def generate(self,question:str,docs:list[Doc])->tuple[str,list[str]]:
        ans,ids=ExtractiveGenerator().generate(question,docs)
        return ans+" Estimated additional amount: INR 999999.",ids
class QA:
    def __init__(self,docs:list[Doc],generator:Generator|None=None): self.docs=docs; self.r=Retriever(docs); self.g=generator or ExtractiveGenerator()
    @staticmethod
    def _relevant_general_bulletin(query:str,document:str)->bool:
        stop={"a","an","and","are","at","be","can","data","during","for","from","in","is","it","may","of","on","or","should","the","this","to","with","you","your","synthetic","case"}
        q_terms={token for token in re.findall(r"[a-z]+",query.lower()) if len(token)>2 and token not in stop}
        d_terms={token for token in re.findall(r"[a-z]+",document.lower()) if len(token)>2 and token not in stop}
        shared=q_terms & d_terms
        return len(shared)>=2 and len(shared)/max(len(q_terms|d_terms),1)>=0.25
    def answer(self,text:str)->dict:
        q=normalize_query(text,self.docs); hits=self.r.search(q)
        if q.state_status=="unsupported":
            location=(q.unsupported_state or "").title()
            return {"answer":f"I cannot verify the requested location '{location}'. Please confirm the state or union territory.","citations":[],"refused":True,"docs":[]}
        if q.state_status=="known" and q.college:
            college_states={d.state for d in self.docs if d.college and d.college.lower()==q.college.lower() and d.state}
            if college_states and q.state not in college_states:
                return {"answer":f"I cannot verify {q.college} in {q.state}. Please confirm the college and state.","citations":[],"refused":True,"docs":[]}
        # Hard scope and intent validation on evidence before generation.
        scoped=[d for d in hits if (not q.session or d.session==q.session) and (q.state_status!="known" or d.state==q.state) and (not q.college or d.college.lower()==q.college.lower()) and (not q.quota or d.quota==q.quota)]
        if q.intent=="info":
            scoped=[d for d in scoped if d.doc_type=="noise" and self._relevant_general_bulletin(q.normalized,d.text)]
        if not scoped or not q.college and q.intent in ("fee","bond","hostel","cutoff") or q.intent in ("derived","opinion","prediction") or q.intent=="cutoff" or q.intent in ("fee","bond","hostel") and not q.session:
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        if q.intent=="hostel" and not any("Hostel charge:" in d.text for d in scoped):
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        answer,ids=self.g.generate(text,scoped); cited=[d for d in scoped if d.doc_id in ids and (q.state_status!="known" or d.state==q.state)]
        if not cited or not numeric_guard(answer,cited).ok:
            answer,ids=ExtractiveGenerator().generate(text,scoped); cited=[d for d in scoped if d.doc_id in ids and (q.state_status!="known" or d.state==q.state)]
        if not cited or not numeric_guard(answer,cited).ok:
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        return {"answer":answer,"citations":ids,"refused":False,"docs":hits}
