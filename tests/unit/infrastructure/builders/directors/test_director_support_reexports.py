"""The helpers split out of the data pipeline director stay importable from its module."""

from spectramr.infrastructure.builders.directors import (
    build_support,
    data_pipeline_director,
    domain_overrides,
    validation_subset,
    volume_sampling,
    wrapper_flags,
)

_OWNERS = {
    build_support: ("_Build", "_self_indexed_dataset_types", "_slice_records_fill_patch"),
    domain_overrides: ("_DOMAIN_OVERRIDE_DESTINATIONS", "_apply_domain_overrides"),
    validation_subset: ("strided_validation_subset",),
    volume_sampling: ("_build_slice_sampler",),
    wrapper_flags: ("optional_wrappers_declared", "resolve_sfc_expose_flags"),
}


def test_the_director_module_names_the_split_out_helpers() -> None:
    for owner, names in _OWNERS.items():
        for name in names:
            assert getattr(data_pipeline_director, name) is getattr(owner, name)
