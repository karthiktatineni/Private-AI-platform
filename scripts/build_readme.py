"""Build README.md from verified run outputs; no metrics are typed by hand."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "build" / "metrics.json").read_text(encoding="utf-8"))
fairness = json.loads((ROOT / "build" / "fairness.json").read_text(encoding="utf-8"))
capacity = json.loads((ROOT / "build" / "capacity.json").read_text(encoding="utf-8"))
m = metrics["metrics"]
primary = metrics["subgroups"]
stress = metrics["stress"]["subgroups"]
tco = capacity["tco"]

text = f'''# CGPRR AI Developer Case — Part E

Part E is an offline prototype with synthetic fixtures and tests. The submission also includes a separate calculation workbook and six-page design note. Every college, person, record, question, score and eligibility rule in the data is constructed for this case.

## Run it

Tested with Python 3.14.6. Install the pinned open-source dependencies from `requirements.txt` if needed, then run **`python run_demo.py`** from this folder. That single command runs the test suite first and stops on failure, then runs the QA demo, evaluation, resume matcher and fairness report. Runtime makes no network calls and uses no paid API. `python calc/capacity.py --help` shows the separate capacity model's live-planning flags.

## What is implemented and what is stubbed

**Implemented:** synthetic JSONL; BM25 plus character n-gram TF-IDF/SVD with reciprocal-rank fusion; state and session filters; Decimal-based numeric and citation checks; deterministic extractive answers; structured-JSON resume matching; eligibility hard filter; and a diagnostic fairness report.

**Stubbed or proposed:** there is no pretrained embedding model, language model, OCR/PDF/table ingestion, resume parsing, production serving, source approval/version retirement, deletion workflow, monitoring or load-test evidence. The answer generator is local deterministic logic. Eligibility rules are simulated and are not NMC norms or legal guidance. The matcher is not a validated hiring tool.

## Measured results from the included synthetic data

The primary set contains {metrics['question_count']} questions: recall@5 **{m['recall@5']:.3f}**, MRR **{m['MRR']:.3f}**, citation precision **{m['citation_precision']:.3f}**, numeric faithfulness **{m['numeric_faithfulness_guard_off']:.3f} unguarded / {m['numeric_faithfulness_guard_on']:.3f} guarded**, and refusal accuracy **{m['refusal_accuracy']:.3f}**. These are scores on this fixture, not production guarantees. Primary answerable-source recall by language: English n={primary['en']['n']} **{primary['en']['recall@5']:.3f}**, Hindi n={primary['hi']['n']} **{primary['hi']['recall@5']:.3f}**, Bengali n={primary['bn']['n']} **{primary['bn']['recall@5']:.3f}**.

A separately authored {metrics['stress']['question_count']}-question stress set is small and synthetic: Hindi n={stress['hi']['n']} **{stress['hi']['recall@5']:.3f}**, Bengali n={stress['bn']['n']} **{stress['bn']['recall@5']:.3f}**, mixed-language n={stress['mixed']['n']} **{stress['mixed']['recall@5']:.3f}**. The matcher fixture reports an impact ratio of **{fairness['impact_ratio']:.3f}** (below its proposed 0.80 screen) and maternity-gap score delta **{fairness['maternity_score_delta']:.1f}**. This diagnostic does not establish real-world fairness. A derived hostel-fee change is deliberately refused because provenance-carrying arithmetic has not been implemented.

## Next two weeks

Have counsellors review a larger gold set and source-linked fact schema; get counsel to verify the applicable privacy and retention requirements; then run a measured CPU/GPU load replay and fairness review before considering any pilot. Capacity figures are modeled estimates, not benchmark results. The three-year TCO estimates are on-prem one GPU ₹{tco['onprem_1']/100000:.1f} lakh, two GPUs ₹{tco['onprem_2']/100000:.1f} lakh, raw cloud ₹{tco['cloud_total']/100000:.1f} lakh and cloud with modeled levers ₹{tco['cloud_total_lever']/100000:.1f} lakh. They depend on editable assumptions in `CGPRR_Calculations.xlsx` and `calc/capacity.py`.
'''
(ROOT / "README.md").write_text(text, encoding="utf-8")
print(f"Wrote {ROOT / 'README.md'} from build/metrics.json, build/fairness.json and build/capacity.json")
