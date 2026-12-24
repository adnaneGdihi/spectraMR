"""Unit tests for the elected batch container (``TrainingBatch``)."""

import pytest


class TestBatchTypes:
    """Test batch type definitions."""

    def test_batch_types_import(self):
        """The elected batch container is importable.

        This asserted on ``MRIBatch``, which ``batch_types`` has never defined,
        inside ``except ImportError: pytest.skip("MRIBatch not available")`` —
        so it always skipped and reported green while covering nothing. The
        import is now unguarded: if it fails, that IS the finding (D23).
        """
        from spectramr.data.batch_types import TrainingBatch

        assert TrainingBatch is not None

    def test_batch_type_fields(self):
        """The container declares the fields the contract promises.

        The previous version was doubly inert: it skipped on an import that
        could never succeed, and its assertion was ``if field in fields:
        assert True`` — which passes whether or not the field exists. Both
        halves are now real.
        """
        from spectramr.data.batch_types import TrainingBatch

        fields = TrainingBatch.__dataclass_fields__
        # `coil_maps` is first-class since C11; `kspace` deliberately is not a
        # field — it rides in `metadata`, which is why the old expectation list
        # naming it could never have held.
        assert {"input", "target", "mask", "coil_maps", "metadata"} <= set(fields)

    def test_the_retired_batch_declarations_are_gone(self):
        """D23 elected ``TrainingBatch`` from FOUR competing declarations.

        ``data.structures.MRIBatch`` was a TypedDict used only as
        ``dict[str, Any] | MRIBatch`` — a vacuous union, since a TypedDict IS a
        dict — and ``domain.entities.data.MRIBatch`` was a dataclass with zero
        importers. ``MRIBatchDict`` survives: it is the domain-layer protocol
        type, a different job.
        """
        import importlib

        with pytest.raises(ImportError):
            importlib.import_module("spectramr.data.structures")

        import spectramr.domain.entities.data as domain_data

        assert not hasattr(domain_data, "MRIBatch")
        assert "MRIBatch" not in domain_data.__all__

        from spectramr.domain.entities.data.types import MRIBatchDict

        assert MRIBatchDict is not None
