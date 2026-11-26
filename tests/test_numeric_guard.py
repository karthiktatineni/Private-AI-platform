from cgprr.numeric import numeric_guard,parse_numbers

def test_indian_grouping_and_lakh():
    assert parse_numbers("INR 1,25,000 and 5 lakh")=={125000.0,500000.0}
def test_session_and_doc_id_ignored():
    assert parse_numbers("FEE-HR-2026 2026-27 INR 45,000")=={45000.0}
def test_unsupported_number_blocked():
    assert not numeric_guard("Fee is INR 900",["Fee is INR 800"]).ok
def test_incident_one_wrong_state_value_blocked_by_scope():
    from cgprr.corpus import load_docs
    from cgprr.qa import QA,NaiveGenerator
    from pathlib import Path
    docs=load_docs(Path(__file__).parents[1]/"data/docs.jsonl")
    r=QA(docs,NaiveGenerator()).answer("Aster Medical College bond amount in Haryana 2026-27")
    assert r["citations"]==["BOND-HA"]
    assert "10 lakh" in r["answer"]
