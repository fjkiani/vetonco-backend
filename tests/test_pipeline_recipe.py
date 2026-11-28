"""
H5 — recipe_node attribute access + JSON-safe pipeline recipe serialization.

These tests hit the agent path (recipe_node / build_pipeline_result) and the
/tcc/pipeline router. They MUST fail if:
  - d["drug"] is restored on PharmacistDrugEntry
  - TypeError is soft-swallowed while claiming status=ok without a real recipe
  - recipe drugs are raw dataclasses (not asdict → dict)
  - PASS_DRUGS filter is restored in the scorer (full-panel score step)
"""
import json
import sys
import os
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.state import initial_tcc_state
from agents.tcc_pipeline_agent import score_node, dosing_node, recipe_node, build_pipeline_result
from services.recipe_generator import PharmacistDrugEntry
from services.tcc_gene_panels import DRUG_PANEL, PASS_DRUGS


def _angus_state():
    return initial_tcc_state(
        pet_name="Angus", breed="scottish terrier", weight_kg=12.0,
        braf_status="positive", prescribing_vet="Dr. Smith DVM DACVIM",
        creatinine_mg_dl=1.8,
    )


def test_recipe_node_attribute_access_angus():
    """Fails if d['drug'] is restored or exception is soft-swallowed without recipe."""
    state = _angus_state()
    state = score_node(state)
    # H1 must hold on the agent path too — not hideable behind PASS_DRUGS
    assert len(state["score_result"].recommendations) == len(DRUG_PANEL) == 7
    assert state["score_result"].quarantined == []
    assert len(PASS_DRUGS) == 1

    state = dosing_node(state)
    assert state.get("dosage_data"), "dosing must produce rows before recipe"
    state = recipe_node(state)

    # TypeError must not be soft-swallowed as "handled" with a missing recipe
    assert not any(str(e).startswith("recipe_node:") for e in state.get("errors", []))
    card = state["recipe_data"]
    assert card is not None, "recipe_data must be present (soft-swallow with None is forbidden)"
    assert all(isinstance(d, PharmacistDrugEntry) for d in card.drugs)

    by = {d.drug: d for d in card.drugs}
    assert "toceranib" in by
    # Exact Angus toceranib dose anchors
    assert by["toceranib"].final_dose_mg == 33.0
    assert by["toceranib"].concentration_mg_ml == 10.0
    assert by["toceranib"].vehicle == "Ora-Plus/Ora-Sweet 1:1"
    assert by["toceranib"].beyond_use_date_days == 60
    assert by["toceranib"].pk_status == "VERIFIED"

    trace = state["trace"][-1]
    assert trace.status == "ok"
    assert trace.node == "recipe_node"
    # Preview names must come from attribute access on real drug objects
    assert trace.output_preview["drugs"] == [d.drug for d in card.drugs]
    assert "toceranib" in trace.output_preview["drugs"]
    json.dumps(trace.output_preview)


def test_build_pipeline_result_recipe_json_safe():
    """Fails if recipe embeds raw dataclasses or recipe is None while claiming success."""
    state = _angus_state()
    state = score_node(state)
    state = dosing_node(state)
    state = recipe_node(state)
    result = build_pipeline_result(state)

    assert result["recipe"] is not None, "recipe must be present"
    assert len(result["errors"]) == 0
    assert result["complete"] is True

    drugs = result["recipe"]["drugs"]
    assert isinstance(drugs[0], dict), "drugs must be dicts (asdict), not dataclasses"
    assert not isinstance(drugs[0], PharmacistDrugEntry)
    by = {d["drug"]: d for d in drugs}
    assert by["toceranib"]["final_dose_mg"] == 33.0
    assert by["toceranib"]["concentration_mg_ml"] == 10.0
    assert by["toceranib"]["vehicle"] == "Ora-Plus/Ora-Sweet 1:1"

    # Must be JSON-serializable (kills raw dataclass embed)
    payload = json.dumps(result)
    assert '"final_dose_mg": 33.0' in payload or '"final_dose_mg":33.0' in payload
    assert "toceranib" in payload

    # Full panel on agent score path
    assert len(result["recommendations"]) == 7
    assert result["quarantined"] == []


def test_canine_pipeline_recipe_step_returns_dict_drugs():
    """
    Production /tcc/pipeline path — not a source-string grep.

    Invokes the route handler directly (before FastAPI jsonable_encoder) so
    embedding raw card.drugs is visible as PharmacistDrugEntry, not silently
    coerced to dict by the HTTP encoder.
    """
    import asyncio
    from routers.canine import tcc_pipeline, PipelineRequest

    req = PipelineRequest(
        pet_name="Angus",
        breed="scottish terrier",
        weight_kg=12.0,
        braf_status="positive",
        prescribing_vet="Dr. Smith DVM DACVIM",
        creatinine_mg_dl=1.8,
        expr={},
        msh2_loss=False,
    )
    with (
        patch("routers.canine.enrich_panel", new_callable=AsyncMock, return_value=[]),
        patch("routers.canine.generate_drug_rationale", new_callable=AsyncMock, return_value=None),
    ):
        body = asyncio.run(tcc_pipeline(req, user_id="dev-user"))

    assert body["errors"] == []
    assert body["complete"] is True

    # Score step must expose full panel (anti PASS_DRUGS hide)
    score_step = next(s for s in body["steps"] if s["step"] == "score")
    assert score_step["status"] == "ok"
    assert len(score_step["top_drugs"]) == 3
    assert "toceranib" in score_step["top_drugs"]

    recipe_step = next(s for s in body["steps"] if s["step"] == "recipe")
    assert recipe_step["status"] == "ok"
    drugs = recipe_step["recipe"]["drugs"]
    assert isinstance(drugs, list) and len(drugs) >= 1
    # Pre-encoder check: must already be plain dicts (asdict), not dataclasses
    assert isinstance(drugs[0], dict), (
        f"pipeline recipe drugs must be dicts via asdict, got {type(drugs[0])}"
    )
    assert not isinstance(drugs[0], PharmacistDrugEntry)
    by = {d["drug"]: d for d in drugs}
    assert by["toceranib"]["final_dose_mg"] == 33.0
    assert by["toceranib"]["concentration_mg_ml"] == 10.0
    assert by["toceranib"]["vehicle"] == "Ora-Plus/Ora-Sweet 1:1"
    # Must be JSON-serializable without FastAPI's dataclass coercion
    payload = json.dumps(body)
    assert "toceranib" in payload
    assert "33.0" in payload
