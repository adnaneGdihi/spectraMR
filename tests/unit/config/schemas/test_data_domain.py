"""``DataDomainConfigSchema`` lives in ``data_domain`` and stays importable from ``split_domain``."""

from spectramr.config.schemas.data import data_domain, split_domain


def test_the_old_path_names_the_same_class() -> None:
    assert split_domain.DataDomainConfigSchema is data_domain.DataDomainConfigSchema
