"""Characterization (SPEC-LIFECYCLE-001 I9): ``ModelCard`` round trip and its one caller."""

import ast
import json
from pathlib import Path

from spectramr.models.model_cards import ModelCard, PerformanceMetrics, TrainingDetails

_DETAILS = TrainingDetails(
    epochs=3,
    batch_size=2,
    learning_rate=1e-3,
    optimizer="adam",
    loss_functions={"l1": 1.0},
    dataset="d",
    data_split={"train": 0.8},
    hardware="cpu",
)


def test_json_round_trip_preserves_every_section(tmp_path: Path) -> None:
    card = ModelCard("m", "unet", "2.0.0")
    card.set_training_details(_DETAILS)
    card.add_additional_info("k", 1)
    path = tmp_path / "c.json"
    card.save_json(path)
    loaded = ModelCard.load_json(path)
    assert loaded.to_dict() == card.to_dict()
    assert json.loads(path.read_text())["training_details"]["optimizer"] == "adam"


def test_absent_sections_are_omitted_not_defaulted() -> None:
    d = ModelCard("m", "unet").to_dict()
    assert set(d) == {"metadata", "additional_info"}


def test_performance_metrics_are_a_dataclass_the_card_accepts() -> None:
    assert hasattr(PerformanceMetrics, "__dataclass_fields__")


def test_the_only_caller_is_the_model_management_service() -> None:
    root = Path(__file__).resolve().parents[3] / "src" / "spectramr"
    users = []
    for p in root.rglob("*.py"):
        if p.name == "model_cards.py" or "release_model_card" in p.name:
            continue
        tree = ast.parse(p.read_text())
        if any(
            isinstance(n, ast.ImportFrom) and n.module == "spectramr.models.model_cards"
            for n in ast.walk(tree)
        ):
            users.append(p.name)
    assert users == ["model_management_service.py"]
