from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from cgprr.corpus import load_docs
from cgprr.qa import QA
from cgprr.evaluate import run
from cgprr.matcher import rank
from cgprr.fairness import fairness_report
def main()->None:
    docs=load_docs(ROOT/"data/docs.jsonl"); qa=QA(docs)
    print("Synthetic grounded-QA demo:")
    for question in ("Aster Medical College fee 2026-27 koto?","Aster Medical College bond amount in Haryana 2026-27","How much did Aster Medical College hostel fee rise?"):
        result=qa.answer(question); print(f"Q: {question}\nA: {result['answer']} [{', '.join(result['citations']) or 'no citation'}]")
    print("\nEvaluation (real run):"); run()
    resumes=json.loads((ROOT/"data/resumes.json").read_text(encoding="utf-8")); jobs=json.loads((ROOT/"data/jobs.json").read_text(encoding="utf-8"))
    print("\nMatcher sample:")
    for item in rank(resumes,jobs[0])[:3]: print(f"{item['resume_id']} {item['score']:.3f}: {item['explanation']}")
    print("Fairness report:",json.dumps(fairness_report(resumes,jobs[0]),sort_keys=True))
if __name__=="__main__": main()
