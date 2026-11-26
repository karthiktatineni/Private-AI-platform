from __future__ import annotations
import json
from pathlib import Path
from .corpus import load_docs
from .qa import QA,NaiveGenerator
from .numeric import numeric_guard
ROOT=Path(__file__).resolve().parents[2]
def run()->dict:
    docs=load_docs(ROOT/"data/docs.jsonl"); qs=[json.loads(x) for x in (ROOT/"data/questions.jsonl").read_text(encoding="utf-8").splitlines()]
    qa=QA(docs); naive=QA(docs,NaiveGenerator()); recall=[]; rr=[]; cp=[]; faithful_off=[]; faithful_on=[]; refusal=[]
    for q in qs:
        result=qa.answer(q["question"]); got=[d.doc_id for d in result["docs"]]; gold=q["gold_docs"]
        if gold:
            recall.append(float(bool(set(gold)&set(got))))
            rr.append(next((1/(i+1) for i,x in enumerate(got) if x in gold),0.0))
        if q["answerable"]:
            cp.extend(float(doc_id in gold) for doc_id in result["citations"])
        # Bypass the QA guard so this is a genuine guard-off comparison.
        from .normalize import normalize_query
        raw_docs=naive.r.search(normalize_query(q["question"],docs))
        raw_answer,raw_ids=NaiveGenerator().generate(q["question"],raw_docs)
        cited=[d for d in raw_docs if d.doc_id in raw_ids]
        if raw_ids: faithful_off.append(float(numeric_guard(raw_answer,[d.text for d in cited]).ok))
        if result["citations"]: faithful_on.append(float(numeric_guard(result["answer"],[d.text for d in [x for x in docs if x.doc_id in result["citations"]]]).ok))
        refusal.append(float(result["refused"] == (not q["answerable"])))
    vals={"recall@5":sum(recall)/len(recall),"MRR":sum(rr)/len(rr),"citation_precision":sum(cp)/len(cp) if cp else 0.0,"numeric_faithfulness_guard_off":sum(faithful_off)/len(faithful_off),"numeric_faithfulness_guard_on":sum(faithful_on)/len(faithful_on),"refusal_accuracy":sum(refusal)/len(refusal)}
    print("Metric | Score\n---|---")
    for k,v in vals.items(): print(f"{k} | {v:.3f}")
    print("Failure: the derived hostel-fee change asks for subtraction of two source values; this prototype refuses instead of computing a provenance-carrying result. A verified calculator node is out of scope for this stub.")
    return vals
if __name__=="__main__": run()
