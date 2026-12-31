"""``score_field_tomography_step`` names the score terms the strategy delegates to."""

from types import SimpleNamespace

from spectramr.infrastructure.training.strategies.score_field_tomography_step import own_terms


def test_the_hermitian_residual_is_monitoring_only() -> None:
    terms = own_terms(SimpleNamespace(cond_dim=5, _dim_x=64))

    assert {t.name: t.weight for t in terms} == {
        "score_field_loss_x": "score_matching",
        "score_field_loss_c": "conditional_score_matching",
        "score_field_herm_residual": None,
    }
