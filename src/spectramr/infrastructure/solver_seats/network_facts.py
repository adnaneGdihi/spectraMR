"""What the network of a seated arm takes, and what of the arm would run it without its seats."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.loss import LOSS_LIST_DOMAINS
from spectramr.core.parameter_free import class_is_parameter_free
from spectramr.data.index.solver_items_index import ROUTE as ITEMS
from spectramr.infrastructure.solver_seats.plane_facts import SERIES, PlaneState
from spectramr.infrastructure.solver_seats.verdict import Defect
from spectramr.models.generators.classical_recon_arrays import SERIES_MAPS

__all__ = ["arm_defects", "has_slot", "is_trained", "network_class", "network_reads"]

_IN = "model.in_channels"
_SCORE_IMAGE = ("sense_magnitude", "sense_weighted_magnitude")


def network_class(settings: Any) -> type:
    """The class ``model.model_type`` names."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import get_model_class

    populate_model_registry()
    return get_model_class(str(settings.model.model_type))


def has_slot(cls: type) -> bool:
    """The model takes a solver for its data-consistency steps."""
    return getattr(cls, "solver_data_consistency_slot", False) is True


def is_trained(settings: Any, cls: type) -> bool:
    """The arm trains its network: it holds weights, and the arm does not declare a run that only
    validates them."""
    training = getattr(settings, "training", None)
    frozen = getattr(training, "validate_only", False) is True
    return not frozen and not class_is_parameter_free(cls)


def _takes_images(settings: Any, cls: type) -> bool | None:
    """The network's declared input: images, k-space (``False``), or not stated (``None``)."""
    from spectramr.models.registry import get_model_capabilities

    if getattr(cls, "takes_sense_combined_input", False) is True:
        return True
    declared = getattr(get_model_capabilities(str(settings.model.model_type)), "input_domain", None)
    if declared is None:
        return None
    return "image" in (declared if isinstance(declared, tuple) else (declared,))


def network_reads(
    settings: Any, cls: type, state: PlaneState, *, makes_image: bool
) -> tuple[str, list[Defect]]:
    """Which of ``NETWORK_INPUTS`` the network is handed on a loader of slices, and why not."""
    channels, model = settings.model.in_channels, settings.model.model_type
    if state.route == SERIES:
        maps = len(settings.data.quantitative.target_maps)
        serial = SERIES_MAPS & set(settings.data.quantitative.target_maps)
        if channels == maps or serial:  # the width it returns is judged with the maps' scoring
            return "maps", []
        said = f"the network refines the {maps} map(s) of data.quantitative.target_maps: set {maps}"
        return "maps", [(_IN, said)]
    images = _takes_images(settings, cls)
    if images is None and not makes_image:
        said = (
            f"{model} does not state whether it takes images or k-space; name an initial_recon, "
            "whose image it then refines"
        )
        return "image", [("model.model_type", said)]
    if images is False:
        if makes_image:
            said = f"{model} takes k-space, and initial_recon gives an image"
            return "kspace", [("physics.solvers.initial_recon", said)]
        return "kspace", _width(settings, state)
    if channels == 2:
        if state.maps:
            return "image", []
        said = (
            "the network's input is one combined image, and nothing gives coil maps: declare "
            "data.coil_maps_root or a coil_maps solver"
        )
        return "image", [("data.coil_maps_root", said)]
    if makes_image:
        said = f"the network takes one complex image: set {_IN}: 2, not {channels}"
        return "image", [(_IN, said)]
    return "coil_images", _width(settings, state)


def _width(settings: Any, state: PlaneState) -> list[Defect]:
    """The channels of the loader's coils against the network's."""
    wanted, channels = state.coils, settings.model.in_channels
    if wanted is None or channels == 2 * wanted:
        return []
    said = (
        f"the loader serves {wanted} coils: set {_IN}: {2 * wanted} (or 2 for one combined image), "
        f"not {channels}"
    )
    return [(_IN, said)]


def arm_defects(settings: Any, cls: type, route: str) -> list[Defect]:
    """What else the arm declares that the seats could not honour."""
    out: list[Defect] = []
    model = settings.model.model_type
    if getattr(cls, "reads_acquisition", False) or class_is_parameter_free(cls):
        said = (
            f"{model} is itself a solver, and physics.solvers stands around a network: remove the "
            "block, or name a network"
        )
        out.append(("model.model_type", said))
    if settings.adapters is not None and settings.adapters.pre_model:
        said = "adapters.pre_model rewrites the k-space the solvers read: remove it"
        out.append(("adapters.pre_model", said))
    if settings.model.conditioning.enabled:
        said = "model.conditioning modulates the generator's input, here the measured k-space"
        out.append(("model.conditioning.enabled", said))
    if settings.data.multi_contrast.enabled:
        said = "data.multi_contrast conditions a network through its forward, which the seats hide"
        out.append(("data.multi_contrast.enabled", said))
    if settings.losses.lambda_deep_supervision > 0:
        said = "the stages of a seated network are not handed to deep supervision: set 0"
        out.append(("losses.lambda_deep_supervision", said))
    for block in (name for name in LOSS_LIST_DOMAINS if name != "image_losses"):
        if names := [entry.name for entry in getattr(settings.losses, block)]:
            said = (
                f"training grades the pair validation grades, not {block}: declare {names} under "
                "losses.image_losses or remove them"
            )
            out.append((f"losses.{block}", said))
    if route == ITEMS:
        if settings.model.in_channels != settings.model.out_channels:
            said = "on solver_items the network returns the shape it takes: set it to in_channels"
            out.append(("model.out_channels", said))
        return out
    out += _strategy_defects(settings)
    transform = (
        None if settings.validation is None else settings.validation.scoring.output_transform
    )
    if route != SERIES and transform not in _SCORE_IMAGE:  # maps: ``fit_scoring_defects``
        said = f"the network returns an image and the target is k-space: use one of {_SCORE_IMAGE}"
        out.append(("validation.scoring.output_transform", said))
    return out


def _strategy_defects(settings: Any) -> list[Defect]:
    """The arm trains by the step that hands the generator the measurement."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.reconstruction import ReconstructionStepMixin
    from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating

    strategy, refusal = strategy_class_tolerating(settings, tolerate=(ConfigurationError,))
    if (
        strategy is not None
        and issubclass(strategy, ReconstructionStepMixin)
        and strategy.runs_plain_step()
    ):
        return []
    said = (
        "the seats run in the reconstruction training step, which hands them the measured k-space, "
        f"mask and maps; this arm resolves {refusal or getattr(strategy, '__name__', None)}. Use "
        "ReconstructionTrainingStrategy"
    )
    return [("training.strategy_class", said)]
