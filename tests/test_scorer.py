"""
W1 — Scorer unit tests
Ground truth anchors from VETONCO_GROUND_TRUTH_BENCHMARKS.mdc
All assertions are exact numeric comparisons — no tolerance bands.
H1: full DRUG_PANEL scored; quarantined == [].
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from services.tcc_scorer import score_tcc, build_score_rationale
from services.tcc_gene_panels import DRUG_PANEL, PASS_DRUGS

PANEL = {
    "toceranib", "mitoxantrone", "piroxicam", "vinblastine",
    "carboplatin", "gemcitabine", "trametinib",
}


# ── H1: Full panel scored — BRAF+ Scottish Terrier ──────────────────────────
def test_full_panel_scored_braf_positive():
    r = score_tcc(braf_status="positive", breed="scottish terrier", expr={})
    names = [x.drug for x in r.recommendations]
    assert len(r.recommendations) == 7
    assert set(names) == PANEL
    assert r.quarantined == []
    by = {x.drug: x for x in r.recommendations}
    assert by["toceranib"].score == 0.38
    assert by["mitoxantrone"].score == 0.35
    assert by["gemcitabine"].score == 0.28
    assert by["carboplatin"].score == 0.266
    assert by["trametinib"].score == 0.2
    assert by["piroxicam"].score == 0.18
    assert by["vinblastine"].score == 0.154
    assert names[0] == "toceranib"
    assert by["toceranib"].feasibility_verdict == "PASS"
    assert by["toceranib"].gap_ratio == 0.6494
    assert by["piroxicam"].feasibility_verdict == "INCOMPLETE_PK"
    assert by["mitoxantrone"].feasibility_verdict == "INCOMPLETE_PK"


def test_full_panel_braf_negative_rank():
    r = score_tcc(braf_status="negative", breed="other", expr={})
    assert [x.drug for x in r.recommendations] == [
        "mitoxantrone", "gemcitabine", "carboplatin", "toceranib",
        "piroxicam", "vinblastine", "trametinib",
    ]
    assert r.recommendations[-1].drug == "trametinib"
    assert r.recommendations[-1].score == 0.0
    assert r.quarantined == []


def test_cannot_hide_behind_pass_filter():
    """Fails if someone restores PASS_DRUGS-only scoring."""
    r = score_tcc(braf_status="positive")
    assert len(PASS_DRUGS) == 1
    assert len(r.recommendations) == len(DRUG_PANEL) == 7


# ── A1-01: BRAF+ Scottish Terrier → toceranib rank 1, score 0.380 ──────────
def test_braf_positive_scottish_terrier():
    result = score_tcc(braf_status="positive", breed="scottish terrier")
    assert len(result.recommendations) == 7
    assert result.quarantined == []
    top = result.recommendations[0]
    assert top.drug == "toceranib", f"Expected toceranib rank 1, got {top.drug}"
    assert top.rank == 1
    assert top.score == 0.380, f"Expected score=0.380, got {top.score}"
    assert top.orr == 0.26
    assert top.pk_status == "VERIFIED"
    assert top.feasibility_verdict == "PASS"
    assert top.gap_ratio == 0.6494, f"Expected gap_ratio=0.6494 (0.010/0.0154), got {top.gap_ratio}"


# ── A1-02: BRAF unknown → toceranib score 0.310 ─────────────────────────────
def test_braf_unknown():
    result = score_tcc(braf_status="unknown", breed="other")
    by = {x.drug: x for x in result.recommendations}
    assert by["toceranib"].score == 0.310, f"Expected 0.310, got {by['toceranib'].score}"
    assert len(result.recommendations) == 7
    assert result.quarantined == []


# ── A1-03: BRAF negative → toceranib score 0.260 ────────────────────────────
def test_braf_negative():
    result = score_tcc(braf_status="negative", breed="other")
    by = {x.drug: x for x in result.recommendations}
    assert by["toceranib"].score == 0.260, f"Expected 0.260, got {by['toceranib'].score}"
    assert len(result.recommendations) == 7
    assert result.quarantined == []


# ── A1-06: Rationale is hard-coded template, not natural language ────────────
def test_rationale_format():
    result = score_tcc(braf_status="positive", breed="scottish terrier")
    assert len(result.recommendations) == 7
    assert result.quarantined == []
    rationale = result.recommendations[0].rationale
    assert "score=" in rationale, f"Missing 'score=' in rationale: {rationale}"
    assert "orr_base=" in rationale, f"Missing 'orr_base=' in rationale: {rationale}"
    assert "braf_delta=" in rationale, f"Missing 'braf_delta=' in rationale: {rationale}"
    bad_phrases = ["I recommend", "This drug", "The patient", "Based on", "Therefore"]
    for phrase in bad_phrases:
        assert phrase not in rationale, f"LLM-style phrase found: '{phrase}'"


# ── A1-07: BRAF probability for Scottish Terrier ────────────────────────────
def test_braf_probability_scottish_terrier():
    result = score_tcc(braf_status="positive", breed="scottish terrier")
    assert result.braf_probability == 0.90, f"Expected 0.90, got {result.braf_probability}"


# ── A1-08: Subtype classification ────────────────────────────────────────────
def test_subtype_braf_positive():
    result = score_tcc(braf_status="positive")
    assert result.subtype == "BRAF-mutant TCC"

def test_subtype_msh2_loss():
    result = score_tcc(braf_status="negative", msh2_loss=True)
    assert result.subtype == "MMR-deficient TCC"

def test_subtype_nos():
    result = score_tcc(braf_status="unknown", msh2_loss=False)
    assert result.subtype == "TCC-NOS"


# ── A1-09: Summary reports panel size + PK-incomplete (no quarantine hide) ──
def test_summary_full_panel():
    result = score_tcc()
    assert result.quarantined == []
    assert "Panel scored: 7" in result.summary
    assert "PK-incomplete:" in result.summary
    assert "Quarantined:" not in result.summary


# ── A1-10: Score is clipped to [0, 1] ────────────────────────────────────────
def test_score_clipping():
    high_expr = {t: 4.0 for t in ["VEGFR2", "PDGFR", "KIT", "BRAF"]}
    result = score_tcc(expr=high_expr, braf_status="positive")
    assert len(result.recommendations) == 7
    assert result.quarantined == []
    for rec in result.recommendations:
        assert 0.0 <= rec.score <= 1.0, f"Score out of bounds: {rec.score}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
