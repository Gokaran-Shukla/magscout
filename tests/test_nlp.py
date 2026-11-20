import json

from magscout.nlp import canonical_formula, extract_llm, extract_regex

TEXT = ("Hexagonal MnTe is an altermagnet with a Neel temperature of 307 K. "
        "In contrast, CrSb orders antiferromagnetically above room temperature, "
        "with T_N = 705 K reported from neutron diffraction.")


def fake_llm(prompt: str) -> str:
    return json.dumps({"records": [
        {"formula": "MnTe", "order": "altermagnetic", "T_type": "T_N", "T_value": 307,
         "T_unit": "K", "method": "experiment",
         "evidence": "MnTe is an altermagnet with a Neel temperature of 307 K"},
        {"formula": "CrSb", "order": "antiferromagnetic", "T_type": "TN", "T_value": "705",
         "T_unit": "K", "evidence": "T_N = 705 K reported from neutron diffraction"},
        # hallucination: value and evidence not in the text -> must be dropped
        {"formula": "FeSb", "order": "ferromagnetic", "T_value": 900,
         "evidence": "FeSb is ferromagnetic up to 900 K"},
    ]})


def test_llm_extraction_filters_hallucinations():
    recs = extract_llm(TEXT, fake_llm, source="test")
    assert [r.formula for r in recs] == ["MnTe", "CrSb"]
    assert recs[0].order == "AM" and recs[0].T_K == 307
    assert recs[1].T_type == "T_N" and recs[1].T_K == 705


def test_llm_bad_json():
    assert extract_llm(TEXT, lambda p: "not json") == []


def test_celsius_conversion():
    recs = extract_llm("Fe3O4 has T_C of 585 C.", lambda p: json.dumps({"records": [
        {"formula": "Fe3O4", "order": "ferrimagnetic", "T_value": 585, "T_unit": "C",
         "evidence": "Fe3O4 has T_C of 585 C"}]}))
    assert abs(recs[0].T_K - 858.15) < 1e-6 and recs[0].T_type == "T_C"


def test_regex_baseline():
    recs = extract_regex(TEXT)
    assert any(r.formula == "MnTe" and r.T_K == 307 and r.T_type == "T_N" for r in recs)


def test_canonical_formula():
    assert canonical_formula("Fe2O3") == canonical_formula("Fe4O6") == "Fe2O3"
    assert canonical_formula("TeMn") == "MnTe"
