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
from cgprr.matcher import rank
from cgprr.fairness import fairness_report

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
    ranked=rank(resumes,jobs[0])
    print("\nEligible matcher sample:")
    for item in [row for row in ranked if row["eligible"]][:3]:
        print(f"{item['resume_id']} {item['score']:.3f}: {item['explanation'].replace(chr(10),' | ')}")
    print("\nIneligible candidates (simulated rule; human review required):")
    for item in [row for row in ranked if not row["eligible"]]:
        print(f"{item['resume_id']} {item['score']:.3f} | {item['flag']} | {item['explanation'].replace(chr(10),' | ')}")
    fairness=fairness_report(resumes,jobs[0])
    build=ROOT/"build"; build.mkdir(exist_ok=True)
    (build/"fairness.json").write_text(json.dumps(fairness,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("Fairness report:",json.dumps(fairness,sort_keys=True))
if __name__=="__main__": main()
