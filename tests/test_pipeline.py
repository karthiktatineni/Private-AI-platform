from pathlib import Path
from cgprr.corpus import load_docs
from cgprr.normalize import normalize_query
from cgprr.retrieval import Retriever
from cgprr.qa import QA
DOCS=load_docs(Path(__file__).parents[1]/"data/docs.jsonl")
def test_session_hard_filter():
    q=normalize_query("Aster Medical College fee 2026-27",DOCS)
    assert all(d.session=="2026-27" for d in Retriever(DOCS).search(q))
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
