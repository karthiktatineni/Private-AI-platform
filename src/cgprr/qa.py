from __future__ import annotations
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
    def answer(self,text:str)->dict:
        q=normalize_query(text,self.docs); hits=self.r.search(q)
        # Hard scope and intent validation on evidence before generation.
        scoped=[d for d in hits if (not q.session or d.session==q.session) and (not q.state or d.state==q.state) and (not q.college or d.college.lower()==q.college.lower()) and (not q.quota or d.quota==q.quota)]
        if not scoped or not q.college and q.intent in ("fee","bond","hostel","cutoff") or q.intent in ("derived","opinion") or q.intent=="cutoff" or q.intent in ("fee","bond","hostel") and not q.session:
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        if q.intent=="hostel" and not any("Hostel charge:" in d.text for d in scoped):
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        answer,ids=self.g.generate(text,scoped); cited=[d for d in scoped if d.doc_id in ids]
        if not cited or not numeric_guard(answer,[d.text for d in cited]).ok:
            answer,ids=ExtractiveGenerator().generate(text,scoped); cited=[d for d in scoped if d.doc_id in ids]
        if not cited or not numeric_guard(answer,[d.text for d in cited]).ok:
            return {"answer":"I cannot verify that from the available sources.","citations":[],"refused":True,"docs":hits}
        return {"answer":answer,"citations":ids,"refused":False,"docs":hits}
