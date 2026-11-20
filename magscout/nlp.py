"""Literature mining layer: structured magnetic records from abstracts/papers.

Designed for a *local* LLM served by Ollama (e.g. on an Ibex GPU node), so no
paid API key is needed. The LLM is asked for strict JSON against a fixed
schema; every record is validated and normalised (units, vocabulary) and kept
only if its evidence string is actually found in the source text, which
guards against hallucinated values. A regex extractor provides a no-LLM
baseline and a cross-check.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, field
from typing import Callable, Iterable, List, Optional

ORDERS = {
    "ferromagnet": "FM", "ferromagnetic": "FM", "fm": "FM",
    "antiferromagnet": "AFM", "antiferromagnetic": "AFM", "afm": "AFM",
    "altermagnet": "AM", "altermagnetic": "AM", "am": "AM",
    "ferrimagnet": "FiM", "ferrimagnetic": "FiM", "fim": "FiM",
    "paramagnet": "PM", "paramagnetic": "PM", "pm": "PM",
    "spin glass": "SG", "spin-glass": "SG", "helimagnet": "HM", "helical": "HM",
    "noncollinear": "NC", "non-collinear": "NC",
}


@dataclass
class MagneticRecord:
    formula: str
    order: Optional[str] = None            # FM / AFM / AM / FiM / PM / SG / HM / NC
    T_type: Optional[str] = None           # "T_C" or "T_N"
    T_K: Optional[float] = None
    moment_muB: Optional[float] = None
    structure: Optional[str] = None        # prototype or space group as written
    method: Optional[str] = None           # experiment / DFT / other
    evidence: str = ""                     # verbatim snippet supporting the record
    source: str = ""                       # DOI / arXiv id / file name
    flags: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


SCHEMA_HINT = {
    "records": [{
        "formula": "chemical formula as written, e.g. MnTe",
        "order": "one of ferromagnetic, antiferromagnetic, altermagnetic, ferrimagnetic, "
                 "paramagnetic, spin glass, helical, noncollinear, or null",
        "T_type": "T_C or T_N or null",
        "T_value": "number or null", "T_unit": "K or C",
        "moment_muB": "number per magnetic atom or null",
        "structure": "crystal structure / space group if stated, else null",
        "method": "experiment, DFT, or other",
        "evidence": "SHORT verbatim quote (<25 words) from the text that states the value",
    }]
}

PROMPT = """You extract magnetic-materials data from scientific text.
Return ONLY JSON matching this schema: {schema}
Rules: one record per (compound, property) pair actually stated in the text.
Never infer values that are not written. Copy evidence verbatim.
If nothing is stated, return {{"records": []}}.

TEXT:
\"\"\"{text}\"\"\"
"""


# ------------------------------------------------------------------ LLM client
class OllamaClient:
    """Thin client for a local Ollama server (POST /api/generate, JSON mode)."""

    def __init__(self, model: str = "llama3.1:8b", host: str = "http://localhost:11434",
                 timeout: float = 300.0, temperature: float = 0.0):
        self.model, self.host, self.timeout, self.temperature = model, host.rstrip("/"), timeout, temperature

    def __call__(self, prompt: str) -> str:
        import urllib.request
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "format": "json", "options": {"temperature": self.temperature}}).encode()
        req = urllib.request.Request(f"{self.host}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"]


# ----------------------------------------------------------------- normalise
_FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*(?:\.\d+)?)+$")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def normalise(raw: dict, text: str, source: str = "") -> Optional[MagneticRecord]:
    formula = str(raw.get("formula") or "").replace(" ", "").replace("$", "").replace("_", "")
    formula = re.sub(r"[{}]", "", formula)
    if not formula:
        return None
    rec = MagneticRecord(formula=formula, source=source,
                         evidence=str(raw.get("evidence") or "").strip())
    if not _FORMULA.match(formula):
        rec.flags.append("formula_unparsed")
    o = raw.get("order")
    if o:
        rec.order = ORDERS.get(str(o).strip().lower())
        if rec.order is None:
            rec.flags.append(f"order_unknown:{o}")
    tt = raw.get("T_type")
    if tt:
        t = str(tt).upper().replace(" ", "").replace("_", "")
        rec.T_type = {"TC": "T_C", "TN": "T_N"}.get(t)
    val = raw.get("T_value")
    if val not in (None, "", "null"):
        try:
            v = float(re.sub(r"[^0-9.\-]", "", str(val)))
            unit = str(raw.get("T_unit") or "K").strip().upper().lstrip("°")
            rec.T_K = v + 273.15 if unit.startswith("C") else v
            if not (0 < rec.T_K < 2000):
                rec.flags.append("T_out_of_range")
        except ValueError:
            rec.flags.append("T_unparsed")
    if rec.T_type is None and rec.T_K is not None and rec.order:
        rec.T_type = "T_C" if rec.order in ("FM", "FiM") else "T_N"
    m = raw.get("moment_muB")
    if m not in (None, "", "null"):
        try:
            rec.moment_muB = float(m)
        except (TypeError, ValueError):
            rec.flags.append("moment_unparsed")
    rec.structure = raw.get("structure") or None
    meth = str(raw.get("method") or "").lower()
    rec.method = "DFT" if ("dft" in meth or "first" in meth or "calc" in meth) else \
        ("experiment" if meth.startswith("exp") or "measur" in meth else (meth or None))
    # anti-hallucination: evidence must occur in the source, and so must the formula
    if not rec.evidence or _norm_ws(rec.evidence) not in _norm_ws(text):
        rec.flags.append("evidence_not_found")
    if formula.lower() not in text.replace(" ", "").replace("_", "").lower():
        rec.flags.append("formula_not_in_text")
    return rec


# ----------------------------------------------------------------- extractors
def extract_llm(text: str, llm: Callable[[str], str], source: str = "",
                strict: bool = True) -> List[MagneticRecord]:
    prompt = PROMPT.format(schema=json.dumps(SCHEMA_HINT), text=text)
    try:
        data = json.loads(llm(prompt))
    except (json.JSONDecodeError, TypeError):
        return []
    rows = data.get("records", []) if isinstance(data, dict) else data
    out = []
    for raw in rows or []:
        if not isinstance(raw, dict):
            continue
        r = normalise(raw, text, source)
        if r is None:
            continue
        if strict and ("evidence_not_found" in r.flags or "formula_not_in_text" in r.flags):
            continue
        out.append(r)
    return out


_T_RE = re.compile(
    r"(?P<formula>(?:[A-Z][a-z]?\d*(?:\.\d+)?){2,})[^.;]{0,120}?"
    r"(?P<kind>N[ée]el|Curie|T_?\{?[NC]\}?|ordering)\s*(?:temperature)?[^.;0-9]{0,40}?"
    r"(?P<val>\d{1,4}(?:\.\d+)?)\s*(?P<unit>K|°C|C)\b")


def extract_regex(text: str, source: str = "") -> List[MagneticRecord]:
    """No-LLM baseline: 'MnTe ... Neel temperature of 307 K' patterns."""
    out = []
    for m in _T_RE.finditer(text):
        kind = m.group("kind").lower()
        t_type = "T_N" if ("n" in kind and "curie" not in kind) or "néel" in kind else "T_C"
        v = float(m.group("val"))
        if m.group("unit") != "K":
            v += 273.15
        out.append(MagneticRecord(formula=m.group("formula"), T_type=t_type, T_K=v,
                                  order="AFM" if t_type == "T_N" else "FM",
                                  evidence=m.group(0), source=source,
                                  method=None, flags=["regex"]))
    return out


def extract(texts: Iterable[tuple], llm: Optional[Callable[[str], str]] = None
            ) -> List[MagneticRecord]:
    """texts: iterable of (source_id, text). Uses the LLM if given, else regex."""
    out: List[MagneticRecord] = []
    for src, txt in texts:
        out.extend(extract_llm(txt, llm, src) if llm else extract_regex(txt, src))
    return out


def known_compounds(records: Iterable[MagneticRecord]) -> set:
    """Reduced formulas already reported (used to flag novelty in ranking)."""
    return {canonical_formula(r.formula) for r in records}


def canonical_formula(f: str) -> str:
    from collections import Counter
    from math import gcd
    from functools import reduce
    parts = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", f)
    c = Counter()
    for el, n in parts:
        c[el] += float(n) if n else 1.0
    if not c:
        return f
    if all(abs(v - round(v)) < 1e-6 for v in c.values()):
        g = reduce(gcd, [int(round(v)) for v in c.values()])
        c = Counter({k: int(round(v)) // g for k, v in c.items()})
    return "".join(f"{k}{'' if v == 1 else v}" for k, v in sorted(c.items()))
