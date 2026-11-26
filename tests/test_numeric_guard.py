from decimal import Decimal
from cgprr.numeric import numeric_guard,parse_numbers

def test_indian_grouping_and_lakh():
    parsed=parse_numbers("INR 1,25,000 and 5 lakh")
    assert [n.value for n in parsed.numbers]==[Decimal("125000"),Decimal("500000")]
    assert not parsed.unparseable
def test_session_and_doc_id_ignored():
    parsed=parse_numbers("FEE-HR-2026 2026-27 INR 45,000")
    assert [n.value for n in parsed.numbers]==[Decimal("45000")]
    assert not parsed.unparseable
def test_unsupported_number_blocked():
    assert not numeric_guard("Fee is INR 900",["Fee is INR 800"]).ok

def test_western_grouping_is_one_number_and_cannot_split_bypass():
    parsed=parse_numbers("Amount INR 1,234,567")
    assert [n.value for n in parsed.numbers]==[Decimal("1234567")]
    assert not numeric_guard("Amount INR 1,234,567",["Amounts 1,234 and 567"]).ok

def test_negative_sign_is_preserved():
    assert not numeric_guard("Amount -5 lakh",["Amount 5 lakh"]).ok
    assert not numeric_guard("Amount −5 lakh",["Amount 5 lakh"]).ok

def test_number_words_are_compared_to_numeric_evidence():
    assert numeric_guard("Bond amount five lakh",["Bond amount 5 lakh"]).ok
    assert not numeric_guard("Bond amount five lakh",["Bond amount 10 lakh"]).ok

def test_indian_and_western_grouping_and_decimal_multipliers():
    parsed=parse_numbers("INR 1,20,000; Rs 1,234,567; 1.25 lakh")
    assert [n.value for n in parsed.numbers]==[Decimal("120000"),Decimal("1234567"),Decimal("125000")]
    assert not parsed.unparseable

def test_decimal_field_claim_uses_the_full_decimal_value():
    assert numeric_guard("Annual tuition fee: INR 1.25 lakh",["Annual tuition fee: INR 1.25 lakh."]).ok

def test_malformed_grouping_fails_closed():
    assert not numeric_guard("Claim 12,34,56",["Claim 12,34,56"]).ok

def test_unicode_digits_and_mixed_script_rejection():
    assert parse_numbers("INR १२३").numbers[0].value==Decimal("123")
    assert parse_numbers("INR ১২৩").numbers[0].value==Decimal("123")
    assert parse_numbers("INR 1२३").unparseable

def test_separate_unicode_number_tokens_may_use_different_scripts():
    parsed=parse_numbers("INR १२३ and INR ৪৫৬")
    assert [n.value for n in parsed.numbers]==[Decimal("123"),Decimal("456")]
    assert not parsed.unparseable

def test_malformed_number_words_fail_closed():
    assert parse_numbers("five billion").unparseable
    assert parse_numbers("five hundred and").unparseable
    assert parse_numbers("five five lakh").unparseable

def test_ranges_dates_and_ids():
    rng=parse_numbers("FEE-HR-2026 2026-27 amount INR 5-6 lakh")
    assert [(n.value,n.is_range) for n in rng.numbers]==[(Decimal("500000"),True),(Decimal("600000"),True)]
    assert not rng.unparseable
    assert parse_numbers("Date 15/03/2027, session 2026-27").numbers==()
    assert numeric_guard("Amount INR 5-6 lakh",["Amount INR 5-6 lakh"]).ok
    assert not numeric_guard("Amount INR 5-6 lakh",["Amount INR 5 lakh"]).ok

def test_field_specific_validation_blocks_hostel_as_tuition():
    source="Annual tuition fee: INR 72,000. Hostel charge: INR 36,000."
    assert not numeric_guard("Annual tuition fee: INR 36,000",[source]).ok
    assert numeric_guard("Annual tuition fee: INR 72,000",[source]).ok

def test_bond_field_facts_are_source_bound():
    assert not numeric_guard("Bond amount: INR 5 lakh",["Annual tuition fee: INR 5 lakh."]).ok
def test_incident_one_wrong_state_value_blocked_by_scope():
    from cgprr.corpus import load_docs
    from cgprr.qa import QA,NaiveGenerator
    from pathlib import Path
    docs=load_docs(Path(__file__).parents[1]/"data/docs.jsonl")
    r=QA(docs,NaiveGenerator()).answer("Aster Medical College bond amount in Haryana 2026-27")
    assert r["citations"]==["BOND-HA"]
    assert "10 lakh" in r["answer"]
