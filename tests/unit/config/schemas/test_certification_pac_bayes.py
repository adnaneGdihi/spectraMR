"""``PACBayesCertificateConfig`` after its move out of ``certification``."""

from __future__ import annotations

from spectramr.config.schemas.certification import CertificationConfigSchema
from spectramr.config.schemas.certification_pac_bayes import PACBayesCertificateConfig


def test_the_certification_block_mounts_the_pac_bayes_class() -> None:
    field = CertificationConfigSchema.model_fields["pac_bayes"]
    assert field.annotation is PACBayesCertificateConfig
    assert PACBayesCertificateConfig().enabled is False
