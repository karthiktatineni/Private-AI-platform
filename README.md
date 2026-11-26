# CGPRR AI Developer Case — Part E

Part E is an offline prototype with synthetic fixtures and tests. The submission also includes a separate calculation workbook and six-page design note. Every college, person, record, question, score and eligibility rule in the data is constructed for this case.

## Run it

Tested with Python 3.14.6. Install the pinned open-source dependencies from `requirements.txt` if needed, then run **`python run_demo.py`** from this folder. That single command runs the test suite first and stops on failure, then runs the QA demo, evaluation, resume matcher and fairness report. Runtime makes no network calls and uses no paid API. `python calc/capacity.py --help` shows the separate capacity model's live-planning flags.

## What is implemented and what is stubbed

**Implemented:** synthetic JSONL; BM25 plus character n-gram TF-IDF/SVD with reciprocal-rank fusion; state and session filters; Decimal-based numeric and citation checks; deterministic extractive answers; structured-JSON resume matching; eligibility hard filter; and a diagnostic fairness report.

**Stubbed or proposed:** there is no pretrained embedding model, language model, OCR/PDF/table ingestion, resume parsing, production serving, source approval/version retirement, deletion workflow, monitoring or load-test evidence. The answer generator is local deterministic logic. Eligibility rules are simulated and are not NMC norms or legal guidance. The matcher is not a validated hiring tool.

## Measured results from the included synthetic data

The primary set contains 40 questions: recall@5 **1.000**, MRR **1.000**, citation precision **1.000**, numeric faithfulness **0.000 unguarded / 1.000 guarded**, and refusal accuracy **1.000**. These are scores on this fixture, not production guarantees. Primary answerable-source recall by language: English n=16 **1.000**, Hindi n=10 **1.000**, Bengali n=6 **1.000**.

A separately authored 36-question stress set is small and synthetic: Hindi n=10 **1.000**, Bengali n=9 **1.000**, mixed-language n=7 **1.000**. The matcher fixture reports an impact ratio of **0.269** (below its proposed 0.80 screen) and maternity-gap score delta **0.0**. This diagnostic does not establish real-world fairness. A derived hostel-fee change is deliberately refused because provenance-carrying arithmetic has not been implemented.

## Next two weeks

Have counsellors review a larger gold set and source-linked fact schema; get counsel to verify the applicable privacy and retention requirements; then run a measured CPU/GPU load replay and fairness review before considering any pilot. Capacity figures are modeled estimates, not benchmark results. The three-year TCO estimates are on-prem one GPU ₹63.6 lakh, two GPUs ₹74.6 lakh, raw cloud ₹131.3 lakh and cloud with modeled levers ₹57.6 lakh. They depend on editable assumptions in `CGPRR_Calculations.xlsx` and `calc/capacity.py`.
