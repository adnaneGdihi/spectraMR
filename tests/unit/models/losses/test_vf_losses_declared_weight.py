"""An explicit enable_*_loss: false zeroes the VF weight; an unwritten flag does not (audit B3-3)."""

from spectramr.config.schemas.loss import ReconstructionLossesConfig
from spectramr.models.losses.vf_losses import declared_vf_weight


def test_unwritten_flag_leaves_the_weight_in_force():
    assert declared_vf_weight(ReconstructionLossesConfig(lambda_marker=3.0), "marker") == 3.0


def test_explicit_false_flag_disables_the_term():
    cfg = ReconstructionLossesConfig(enable_marker_loss=False, lambda_marker=3.0)
    assert declared_vf_weight(cfg, "marker") == 0.0


def test_explicit_true_flag_keeps_the_weight():
    cfg = ReconstructionLossesConfig(enable_prior_loss=True, lambda_prior=4.0)
    assert declared_vf_weight(cfg, "prior") == 4.0


def test_the_table_and_the_vf_reader_agree_on_every_flag_shape():
    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.models.losses.weights import build_loss_weight_table, resolve_loss_weight

    shapes = [
        {},
        {"lambda_marker": 3.0},
        {"enable_marker_loss": False},
        {"enable_marker_loss": False, "lambda_marker": 3.0},
        {"enable_marker_loss": True},
        {"enable_marker_loss": True, "lambda_marker": 3.0},
    ]
    for shape in shapes:
        recon = ReconstructionLossesConfig(**shape)
        table = build_loss_weight_table(LossConfigSchema(reconstruction=recon))
        assert resolve_loss_weight(table, "marker_corruption", iteration=0) == declared_vf_weight(recon, "marker"), shape


def test_managed_losses_read_the_flag_the_same_way():
    from spectramr.config.schemas.loss import LossConfigSchema

    def managed(**kw):
        return LossConfigSchema(
            reconstruction=ReconstructionLossesConfig(**kw)
        ).reconstruction_managed_losses()

    assert "marker" in managed(enable_marker_loss=True)
    assert "marker" not in managed(enable_marker_loss=False, lambda_marker=3.0)
    assert "prior" in managed(enable_prior_loss=True)
