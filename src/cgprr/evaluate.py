from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .corpus import load_docs
from .normalize import normalize_query
from .numeric import numeric_guard
from .qa import NaiveGenerator, QA

ROOT = Path(__file__).resolve().parents[2]


def _evaluate_set(questions: list[dict[str, Any]], docs: list[Any]) -> dict[str, Any]:
    qa = QA(docs)
    naive = QA(docs, NaiveGenerator())
    recall_values: list[float] = []
    reciprocal_ranks: list[float] = []
    citation_checks: list[float] = []
    faithful_off: list[float] = []
    faithful_on: list[float] = []
    refusal_checks: list[float] = []
    per_question: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []

    for question in questions:
        result = qa.answer(question["question"])
        top5 = [doc.doc_id for doc in result["docs"]]
        gold = question["gold_docs"]
        answerable_with_gold = bool(question["answerable"] and gold)
        hit = bool(set(gold) & set(top5)) if answerable_with_gold else None
        if gold:
            recall_values.append(float(bool(set(gold) & set(top5))))
            reciprocal_ranks.append(next((1 / (i + 1) for i, doc_id in enumerate(top5) if doc_id in gold), 0.0))
        if question["answerable"]:
            citation_checks.extend(float(doc_id in gold) for doc_id in result["citations"])

        raw_docs = naive.r.search(normalize_query(question["question"], docs))
        raw_answer, raw_ids = NaiveGenerator().generate(question["question"], raw_docs)
        raw_cited = [doc for doc in raw_docs if doc.doc_id in raw_ids]
        if raw_ids:
            faithful_off.append(float(numeric_guard(raw_answer, raw_cited).ok))
        if result["citations"]:
            cited_docs = [doc for doc in docs if doc.doc_id in result["citations"]]
            faithful_on.append(float(numeric_guard(result["answer"], cited_docs).ok))

        refusal_correct = result["refused"] == (not question["answerable"])
        refusal_checks.append(float(refusal_correct))
        if answerable_with_gold:
            verdict = "hit" if hit else "retrieval miss"
        elif question["answerable"]:
            verdict = "answerable without gold ID"
        else:
            verdict = "refused" if result["refused"] else "unexpected answer"
        row = {
            "qid": question.get("qid", "unknown"),
            "lang": question.get("lang", "unknown"),
            "answerable": bool(question["answerable"]),
            "gold": gold,
            "top5": top5,
            "refused": bool(result["refused"]),
            "verdict": verdict,
            "refusal_correct": refusal_correct,
        }
        per_question.append(row)
        if (answerable_with_gold and not hit) or (question["answerable"] and not result["citations"]) or not refusal_correct:
            misses.append(row)

    values = {
        "recall@5": sum(recall_values) / len(recall_values) if recall_values else 0.0,
        "MRR": sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0,
        "citation_precision": sum(citation_checks) / len(citation_checks) if citation_checks else 0.0,
        "numeric_faithfulness_guard_off": sum(faithful_off) / len(faithful_off) if faithful_off else 0.0,
        "numeric_faithfulness_guard_on": sum(faithful_on) / len(faithful_on) if faithful_on else 0.0,
        "refusal_accuracy": sum(refusal_checks) / len(refusal_checks) if refusal_checks else 0.0,
    }
    subgroups: dict[str, dict[str, float | int]] = {}
    languages = sorted({str(q.get("lang", "unknown")) for q in questions})
    for language in languages:
        group = [
            row for row, question in zip(per_question, questions)
            if question.get("lang", "unknown") == language and question["answerable"] and question["gold_docs"]
        ]
        subgroups[language] = {
            "n": len(group),
            "recall@5": sum(row["verdict"] == "hit" for row in group) / len(group) if group else 0.0,
        }
    return {
        "metrics": values,
        "question_count": len(questions),
        "answerable_gold_count": len(recall_values),
        "citation_count": len(citation_checks),
        "guard_off_count": len(faithful_off),
        "guard_on_count": len(faithful_on),
        "refusal_count": len(refusal_checks),
        "subgroups": subgroups,
        "per_question": per_question,
        "misses": misses,
    }


def run() -> dict[str, Any]:
    docs = load_docs(ROOT / "data" / "docs.jsonl")
    primary = [
        json.loads(line)
        for line in (ROOT / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    stress = [
        json.loads(line)
        for line in (ROOT / "data" / "questions_stress.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    result = _evaluate_set(primary, docs)
    stress_result = _evaluate_set(stress, docs)

    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    payload = {
        **{key: value for key, value in result.items() if key not in {"per_question", "misses"}},
        "metrics": result["metrics"],
        "primary_subgroups": result["subgroups"],
        "per_question": result["per_question"],
        "misses": result["misses"],
        "stress": {
            "synthetic_small_sample": True,
            "question_count": stress_result["question_count"],
            "answerable_gold_count": stress_result["answerable_gold_count"],
            "subgroups": stress_result["subgroups"],
            "per_question": stress_result["per_question"],
            "misses": stress_result["misses"],
        },
    }
    (build / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("Metric | Score")
    print("---|---")
    for key, value in result["metrics"].items():
        print(f"{key} | {value:.3f}")
    print("\nPrimary-set recall@5 by language (answerable with gold source):")
    for lang, row in result["subgroups"].items():
        print(f"{lang}: n={row['n']} recall@5={row['recall@5']:.3f}")
    print("\nStress-set recall@5 by language (synthetic small sample, separate from primary set):")
    for lang, row in stress_result["subgroups"].items():
        print(f"{lang}: n={row['n']} recall@5={row['recall@5']:.3f}")
    print("\nQuestion-level misses")
    print("id | lang | answerable | gold | top5 | refused | verdict")
    for row in result["misses"]:
        print(
            f"{row['qid']} | {row['lang']} | {row['answerable']} | "
            f"{','.join(row['gold'])} | {','.join(row['top5'])} | {row['refused']} | {row['verdict']}"
        )
    if not result["misses"]:
        print("None on the primary 40-question set.")
    if stress_result["misses"]:
        print("\nStress-set misses")
        print("id | lang | answerable | gold | top5 | refused | verdict")
        for row in stress_result["misses"]:
            print(
                f"{row['qid']} | {row['lang']} | {row['answerable']} | "
                f"{','.join(row['gold'])} | {','.join(row['top5'])} | {row['refused']} | {row['verdict']}"
            )
    print(
        "\nPrototype limitation: the derived hostel-fee change is refused because a "
        "provenance-carrying calculator step showing both inputs and the subtraction is not implemented."
    )
    return result["metrics"]


if __name__ == "__main__":
    run()
