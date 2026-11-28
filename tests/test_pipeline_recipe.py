"""
H5 — recipe_node attribute access + JSON-safe pipeline recipe serialization.
Integration tests call generate_recipe_card directly; these hit the agent path.
"""
import json
import pathlib
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.state import initial_tcc_state
from agents.tcc_pipeline_agent import score_node, dosing_node, recipe_node, build_pipeline_result
from services.recipe_generator import PharmacistDrugEntry


def test_recipe_node_attribute_access_angus():
    """Fails if d['drug'] is restored or exception is soft-swallowed."""
    state = initial_tcc_state(
        pet_name="Angus", breed="scottish terrier", weight_kg=12.0,
        braf_status="positive", prescribing_vet="Dr. Smith DVM DACVIM",
        creatinine_mg_dl=1.8,
    )
    state = score_node(state)
    state = dosing_node(state)
    assert state.get("dosage_data"), "dosing must produce rows before recipe"
    state = recipe_node(state)
    assert not any(str(e).startswith("recipe_node:") for e in state.get("errors", []))
    card = state["recipe_data"]
    assert card is not None
    assert all(isinstance(d, PharmacistDrugEntry) for d in card.drugs)
    names = [d.drug for d in card.drugs]
    assert "toceranib" in names
    by = {d.drug: d for d in card.drugs}
    # Exact Angus toceranib dose anchors (same as test_integration.TestAngus)
    assert by["toceranib"].final_dose_mg == 33.0
    assert by["toceranib"].concentration_mg_ml == 10.0
    assert by["toceranib"].vehicle == "Ora-Plus/Ora-Sweet 1:1"
    assert by["toceranib"].beyond_use_date_days == 60
    assert by["toceranib"].pk_status == "VERIFIED"
    trace = state["trace"][-1]
    assert trace.status == "ok"
    assert trace.node == "recipe_node"
    assert "toceranib" in trace.output_preview["drugs"]
    # Preview must be plain data (JSON-safe)
    json.dumps(trace.output_preview)


def test_build_pipeline_result_recipe_json_safe():
    state = initial_tcc_state(
        pet_name="Angus", breed="scottish terrier", weight_kg=12.0,
        braf_status="positive", prescribing_vet="Dr. Smith DVM DACVIM",
        creatinine_mg_dl=1.8,
    )
    state = score_node(state)
    state = dosing_node(state)
    state = recipe_node(state)
    result = build_pipeline_result(state)
    assert result["recipe"] is not None
    assert isinstance(result["recipe"]["drugs"][0], dict)
    assert result["recipe"]["drugs"][0]["drug"] == "toceranib"
    # Must be JSON-serializable (kills raw dataclass embed)
    payload = json.dumps(result)
    assert "toceranib" in payload
    assert result["complete"] is True or (
        # If llm_node not run, complete may still be True when errors==[]
        len(result["errors"]) == 0
    )
    assert len(result["errors"]) == 0


def test_cannot_hide_behind_dict_access():
    """Static guard: recipe_node must not use d['drug'] on card.drugs."""
    src = pathlib.Path("agents/tcc_pipeline_agent.py").read_text()
    assert 'd["drug"] for d in card.drugs' not in src
    assert "d['drug'] for d in card.drugs" not in src


def test_canine_pipeline_recipe_step_serializes_dicts():
    """Grep-equivalent: /tcc/pipeline must not embed raw card.drugs."""
    src = pathlib.Path("routers/canine.py").read_text()
    assert '"drugs": card.drugs' not in src
    assert "[asdict(d) for d in card.drugs]" in src
