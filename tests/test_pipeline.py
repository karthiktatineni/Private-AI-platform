from pathlib import Path
from cgprr.corpus import load_docs
from cgprr.normalize import normalize_query
from cgprr.retrieval import Retriever
from cgprr.qa import QA
DOCS=load_docs(Path(__file__).parents[1]/"data/docs.jsonl")
def test_session_hard_filter():
    q=normalize_query("Aster Medical College fee 2026-27",DOCS)
    assert all(d.session=="2026-27" for d in Retriever(DOCS).search(q))
def test_retrieval_uses_one_full_corpus_fit():
    retriever=Retriever(DOCS)
    fitted_rows=retriever.embedder.x.shape[0]
    q1=normalize_query("Aster Medical College fee 2026-27",DOCS)
    q2=normalize_query("bond amount Haryana 2026-27",DOCS)
    first=[d.doc_id for d in retriever.search(q1)]
    retriever.search(q2)
    second=[d.doc_id for d in retriever.search(q1)]
    assert retriever.embedder.x.shape[0]==fitted_rows==len(retriever.docs)
    assert first==second
def test_unanswerable_refused():
    assert QA(DOCS).answer("What is fee at Unknown X Medical College?")["refused"]
def test_derived_number_refused_without_provenance_calculator():
    assert QA(DOCS).answer("How much did Aster Medical College hostel fee rise?")["refused"]
def test_unavailable_hostel_and_quota_are_refused():
    qa=QA(DOCS)
    assert qa.answer("Hostel fee at Fable Ridge Medical College?")["refused"]
    assert qa.answer("Aster Medical College private quota tuition fee 2026-27?")["refused"]
def test_numeric_lookup_without_session_is_refused():
    assert QA(DOCS).answer("Aster Medical College tuition fee?")["refused"]

def test_unknown_state_is_not_treated_as_missing():
    r=QA(DOCS).answer("Aster Medical College fee in Karnataka 2026-27")
    assert r["refused"] and r["citations"]==[]

def test_unsupported_roman_hindi_state_is_not_silently_dropped():
    from cgprr.normalize import normalize_query
    q=normalize_query("Wakanda me Aster Medical College fee 2026-27",DOCS)
    assert q.state_status=="unsupported"
    assert q.unsupported_state=="wakanda"
    result=QA(DOCS).answer(q.original)
    assert result["refused"] and not result["citations"]

def test_roman_hindi_locative_after_common_noun_is_not_a_state():
    from cgprr.normalize import normalize_query
    q=normalize_query("Choice filling ki window me changes kar sakte hain?",DOCS)
    assert q.state_status=="not_mentioned"

def test_unsupported_state_has_separate_resolution_state():
    from cgprr.normalize import normalize_query
    q=normalize_query("Aster Medical College fee in Wakanda 2026-27",DOCS)
    assert q.state_status=="unsupported" and q.unsupported_state=="wakanda"
    r=QA(DOCS).answer(q.original)
    assert r["refused"] and not r["citations"] and "Wakanda" in r["answer"]

def test_state_aliases_resolve_without_corpus_lookup():
    from cgprr.normalize import normalize_query
    assert normalize_query("fee in Orissa",DOCS).state=="Odisha"
    assert normalize_query("fee in Pondicherry",DOCS).state=="Puducherry"
    assert normalize_query("fee in West Bengal",DOCS).state=="West Bengal"
    assert normalize_query("Aster fee 2026-27",DOCS).state_status=="not_mentioned"

def test_known_state_hard_filter_and_college_state_mismatch():
    qa=QA(DOCS)
    known=qa.answer("Aster Medical College fee in Haryana 2026-27")
    mismatch=qa.answer("Aster Medical College fee in Karnataka 2026-27")
    assert not known["refused"] and all(d.state=="Haryana" for d in known["docs"])
    assert mismatch["refused"] and not mismatch["citations"]

def test_incident_one_never_cites_wrong_state_chunk():
    from cgprr.normalize import normalize_query
    from cgprr.retrieval import Retriever
    q=normalize_query("Aster Medical College bond amount in Haryana 2026-27",DOCS)
    hits=Retriever(DOCS).search(q)
    assert hits and all(d.state=="Haryana" for d in hits)
    result=QA(DOCS).answer(q.original)
    assert result["citations"]==["BOND-HA"]

def test_generic_information_questions_retrieve_bulletins_without_weakening_factual_refusal():
    import json
    root=Path(__file__).parents[1]
    questions=[json.loads(line) for line in (root/"data/questions.jsonl").read_text(encoding="utf-8").splitlines()]
    qa=QA(DOCS)
    for q in questions:
        if q["qid"] in {"Q37","Q38","Q39","Q40"}:
            result=qa.answer(q["question"])
            assert not result["refused"]
            assert result["citations"]==q["gold_docs"]
    assert qa.answer("What is the tuition fee for an unspecified college?")["refused"]
    assert qa.answer("Will rank 40,000 get a seat?")["refused"]

def test_stress_questions_are_independent_and_grouped_by_language():
    import json
    root=Path(__file__).parents[1]
    rows=[json.loads(line) for line in (root/"data/questions_stress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows)>=30
    assert len({row["question"] for row in rows})==len(rows)
    assert {lang:sum(row["lang"]==lang for row in rows) for lang in ("hi","bn","mixed")}=={"hi":12,"bn":12,"mixed":12}
    assert all(row["gold_docs"] for row in rows if row["answerable"])
