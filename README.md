# Private AI platform — CGPRR case submission

This repository contains the Part E offline prototype, its synthetic input data and tests, the six-page design note, and the calculation workbook. All colleges, people, documents, questions, scores, and eligibility examples in the prototype are fictional and constructed for this case.

## Run the offline demo

Requirements: Python 3.10 or newer and the open-source packages listed in `requirements.txt`. From this directory:

```sh
python -m pip install -r requirements.txt
make demo
```

`make demo` runs the unit tests and then prints a grounded-Q&A evaluation, a resume-matching example, and a fairness report. If GNU Make is unavailable, the equivalent commands are `python -m pytest -q` followed by `python run_demo.py`. The program itself makes no network calls and uses no paid APIs. `calc/capacity.py` is a separate model; its CLI help is available with `python calc/capacity.py --help`.

## What is implemented and what is stubbed

- **Implemented locally:** synthetic data generation, query normalization, session-year and other metadata filters, BM25 plus character n-gram TF-IDF retrieval, a numeric/citation guard, deterministic evaluation, TF-IDF resume matching, a fairness report, and tests.
- **Stubbed / not production AI:** the dense-retrieval component is represented by local TF-IDF/SVD, and the answer generator is deterministic extractive logic. There is no pretrained embedding model or LLM. No real institutional data or resumes are included.
- **Eligibility is simulated:** it is not an NMC rule or a legal interpretation. Validate any real policy with the appropriate authority and counsel.

## Measured prototype results

On the included 40-question synthetic evaluation set: recall@5 **0.875**, MRR **0.875**, citation precision **1.000**, numeric faithfulness **0.000 raw / 1.000 guarded**, and refusal accuracy **0.900**. The raw baseline intentionally adds an unsupported number; the guard removes it. Refusal accuracy misses the proposed launch gate. A genuine unresolved case is a derived hostel-fee change: the prototype refuses rather than calculating a provenance-backed difference. These small synthetic-set results are demonstrations, not production-quality claims.

The 30-candidate synthetic fairness example has group impact ratio **0.429** (below the proposed 0.8 screen); the maternity-gap score delta is exactly **0.0**. The report must be treated as a diagnostic, not evidence of fairness in real hiring.

## Files

- `CGPRR_Design_Note.pdf` — design and analysis for Parts B, C, D, F, and G; executive summary on page 1.
- `CGPRR_Calculations.xlsx` — editable inputs and formula-driven capacity, load, cost, spare-capacity, and sensitivity calculations. The staffing-cost input is the supplied expected CTC of INR 10,00,000/year. Current CTC is INR 0 because the internship is unpaid; it is not used as the future staffing cost. Review other blue inputs before using estimates.
- `src/cgprr/`, `data/`, `scripts/`, `tests/` — prototype, fictional data, deterministic data generator, and unit tests.

## Important assumptions

The figures and rules are case assumptions, not measured deployment data. Proposed quality gates are targets, not achieved results. The workbook and design note identify assumptions and source inputs; review and update them before using the estimates for a real deployment.

