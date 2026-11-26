from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from cgprr.corpus import load_docs
from cgprr.qa import QA
from cgprr.evaluate import run
from cgprr.matcher import rank_all
from cgprr.fairness import fairness_report_all

def main()->None:
    parser=argparse.ArgumentParser(description="Run the local test suite and offline demo.")
    parser.add_argument("--no-tests",action="store_true",help="Skip pytest and run only the demo.")
    parser.add_argument("--test-target",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if not args.no_tests:
        target=args.test_target or "tests"
        check=subprocess.run([sys.executable,"-m","pytest","-q",target],cwd=ROOT)
        if check.returncode:
            raise SystemExit(check.returncode)
    docs=load_docs(ROOT/"data/docs.jsonl"); qa=QA(docs)
    print("Synthetic grounded-QA demo:")
    for question in ("Aster Medical College fee 2026-27 koto?","Aster Medical College bond amount in Haryana 2026-27","How much did Aster Medical College hostel fee rise?"):
        result=qa.answer(question); print(f"Q: {question}\nA: {result['answer']} [{', '.join(result['citations']) or 'no citation'}]")
    print("\nEvaluation (real run):"); run()
    resumes=json.loads((ROOT/"data/resumes.json").read_text(encoding="utf-8")); jobs=json.loads((ROOT/"data/jobs.json").read_text(encoding="utf-8"))
    rankings=rank_all(resumes,jobs)
    print(f"\nResume matcher: {len(resumes)} synthetic profiles ranked for {len(rankings)} jobs.")
    for job,ranked in rankings:
        print(f"\n{job['job_id']} - {job['title']}")
        for position,item in enumerate(ranked,1):
            print(f"{position:02d}. {item['resume_id']} {item['score']:.3f} | {item['flag']}")
            print(f"    {item['explanation'].replace(chr(10),chr(10)+'    ')}")
    fairness=fairness_report_all(resumes,jobs)
    build=ROOT/"build"; build.mkdir(exist_ok=True)
    (build/"fairness.json").write_text(json.dumps(fairness,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("\nFairness report (macro-average across all jobs):",json.dumps({k:v for k,v in fairness.items() if k!="per_job"},sort_keys=True))
    for job_id,report in fairness["per_job"].items():
        print(f"{job_id} fairness:",json.dumps(report,sort_keys=True))
if __name__=="__main__": main()
