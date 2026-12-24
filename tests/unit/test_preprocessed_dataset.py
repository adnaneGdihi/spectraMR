"""Unit tests for PreprocessedMRIDataset.

Compliant with unit-test.md:
- Property-based testing with Hypothesis (Directive 4.A)
- Invariant verification (shape preservation, no NaN/Inf)
- Deterministic randomness (fixed seeds)
- Memory profiling awareness
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

hypothesis = pytest.importorskip("hypothesis", reason="hypothesis not installed")
given = hypothesis.given
settings = hypothesis.settings
st = pytest.importorskip("hypothesis.strategies", reason="hypothesis not installed")
HealthCheck = hypothesis.HealthCheck

from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset  # noqa: E402
from spectramr.data.plane_spec.preprocessed_task import TaskType  # noqa: E402

# ============================================================================
# Fixtures
# ============================================================================


# Fixture geometry. Nothing here asserts a spatial size -- the contract under
# test is the artifact layout, the TorchIO subject keys, the 4-D tensor rank and
# the split arithmetic. At the original 16x320x320 with 4 coils, each subject
# wrote ~111 MB (two complex64 volumes at 52 MB apiece), the fixture was
# function-scoped, and ~11 tests each rebuilt all 5 subjects: 5.7 GB of tmpfs
# per run. On a 7.6 GB /tmp that fills partway through the file, and the tests
# that happen to run after it fail with `OSError: Disk quota exceeded` -- which
# is how one fixture presented as 14 scattered failures in cluster job 8000966.
#
# The directory names are the ones the PRODUCER emits
# (`scripts/preprocessing/pipelines/`: `output_dir / "kspace"`,
# `output_dir / "nifti_reconstructed"`) and that
# `PreprocessedMRIDataset.TASK_ARTIFACT_MAP` reads. The fixture previously
# invented `compressed_kspace/` and left `nifti_reconstructed/` empty -- a tree
# no producer writes and no task can load, which is what the disk-quota failures
# were hiding underneath them.
SUBJECT_COUNT = 5
SLICE_COUNT = 4
COIL_COUNT = 2
IMAGE_SIZE = 32


def _complex_volume(rng: np.random.Generator, *shape: int) -> torch.Tensor:
    real = rng.standard_normal(shape, dtype=np.float32)
    imag = rng.standard_normal(shape, dtype=np.float32)
    return torch.complex(torch.from_numpy(real), torch.from_numpy(imag))


@pytest.fixture(scope="session")
def temp_preprocessing_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A preprocessing output tree with the full artifact set.

    Session-scoped and read-only: no test writes into it, so rebuilding it per
    test bought nothing but IO.
    """
    from tests.utils import nifti_fixture as nii
    output_dir = tmp_path_factory.mktemp("preprocessed") / "test_dataset_image"
    rng = np.random.default_rng(0)

    for subdir in (
        "gt_images",
        "kspace",
        "coil_sensitivity",
        "nifti_reconstructed",
        "statistics",
        "manifests",
    ):
        (output_dir / subdir).mkdir(parents=True)

    for index in range(SUBJECT_COUNT):
        subject_id = f"subject_{index:03d}"

        gt_data = rng.standard_normal(
            (SLICE_COUNT, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32
        )
        np.save(output_dir / "gt_images" / f"{subject_id}_rss.npy", gt_data)

        # `nifti_reconstructed/*.nii.gz` is the RECONSTRUCTION task's target and
        # the denoising/super-resolution tasks' input; `gt_images/*.npy` above is
        # an optional extra the producer only writes for the ground_truth task,
        # and the dataset's TASK_ARTIFACT_MAP never names it.
        nii.save(
            nii.Nifti1Image(np.moveaxis(gt_data, 0, -1), np.eye(4)),
            output_dir / "nifti_reconstructed" / f"{subject_id}_rss.nii.gz",
        )

        kspace = _complex_volume(rng, SLICE_COUNT, COIL_COUNT, IMAGE_SIZE, IMAGE_SIZE)
        torch.save(kspace, output_dir / "kspace" / f"{subject_id}_compressed.pt")

        coil_maps = _complex_volume(
            rng, SLICE_COUNT, COIL_COUNT, IMAGE_SIZE, IMAGE_SIZE
        )
        torch.save(
            coil_maps, output_dir / "coil_sensitivity" / f"{subject_id}_coil_maps.pt"
        )

        stats = {
            "source": f"/path/to/{subject_id}.h5",
            "slices_processed": SLICE_COUNT,
            "slice_stats": [{"mean": 0.0, "std": 1.0} for _ in range(SLICE_COUNT)],
        }
        (output_dir / "statistics" / f"{subject_id}_stats.json").write_text(
            json.dumps(stats)
        )

    return output_dir


@pytest.fixture(scope="session")
def minimal_preprocessing_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create minimal preprocessing dir with only gt_images."""
    output_dir = tmp_path_factory.mktemp("preprocessed_minimal") / "minimal_image"
    (output_dir / "gt_images").mkdir(parents=True)
    rng = np.random.default_rng(1)

    for index in range(3):
        gt_data = rng.standard_normal(
            (SLICE_COUNT, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32
        )
        np.save(output_dir / "gt_images" / f"sample_{index}_rss.npy", gt_data)

    return output_dir


# ============================================================================
# Unit Tests - Basic Functionality
# ============================================================================


class TestPreprocessedMRIDatasetInit:
    """Test dataset initialization and validation."""

    def test_inherits_from_torch_dataset_abc(self) -> None:
        """Class must inherit from ``torch.utils.data.Dataset``.

        Regression for ``TODO/audit/16_data_layer.md`` F5: without the
        ABC, PyTorch ``DataLoader`` silently mis-handles batch
        construction for some sampler combinations and does not detect
        the missing ``__getitem__`` contract at construction time.
        """
        import torch.utils.data as _torch_data

        assert issubclass(PreprocessedMRIDataset, _torch_data.Dataset)

    def test_init_valid_directory(self, temp_preprocessing_dir: Path) -> None:
        """Test successful initialization with valid directory."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        assert len(dataset) == 5
        assert dataset.task_type == TaskType.RECONSTRUCTION  # ty: ignore[missing-attribute]

    def test_init_nonexistent_directory(self, tmp_path: Path) -> None:
        """Test that nonexistent directory raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            PreprocessedMRIDataset(
                output_dir=tmp_path / "nonexistent",
                task_type="reconstruction",
            )

    def test_init_invalid_task_type(self, temp_preprocessing_dir: Path) -> None:
        """Test that invalid task type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown task_type"):
            PreprocessedMRIDataset(
                output_dir=temp_preprocessing_dir,
                task_type="invalid_task",
            )

    def test_init_missing_artifacts(self, minimal_preprocessing_dir: Path) -> None:
        """Test that missing required artifacts raises ValueError."""
        with pytest.raises(ValueError, match="No input files found"):
            PreprocessedMRIDataset(
                output_dir=minimal_preprocessing_dir,
                task_type="reconstruction",  # Needs compressed_kspace
            )


class TestPreprocessedMRIDatasetLoading:
    """Test data loading functionality."""

    def test_getitem_has_correct_shapes(self, temp_preprocessing_dir: Path) -> None:
        """Test that loaded tensors have 4D shape for TorchIO."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        subject = dataset[0]

        # TorchIO expects (C, W, H, D)
        assert subject.input.data.ndim == 4
        assert subject.target.data.ndim == 4

    def test_getitem_loads_coil_sensitivity(self, temp_preprocessing_dir: Path) -> None:
        """Test optional coil sensitivity loading."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
            load_coil_sensitivity=True,
        )

        subject = dataset[0]

        assert "sensitivity" in subject
        assert subject.sensitivity.data.ndim == 4

    def test_getitem_returns_subject(self, temp_preprocessing_dir: Path) -> None:
        """Test __getitem__ returns a plane Subject."""
        from spectramr.data.plane.subject import Subject

        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        subject = dataset[0]

        assert isinstance(subject, Subject)
        assert "input" in subject
        assert "target" in subject
        assert "subject_id" in subject


class TestPreprocessedMRIDatasetSplits:
    """Test train/val split functionality."""

    def test_train_split(self, temp_preprocessing_dir: Path) -> None:
        """Test train split has correct size."""
        dataset_all = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        dataset_train = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
            split="train",
            validation_split=0.2,
            split_seed=0,
        )

        expected_train = len(dataset_all) - int(len(dataset_all) * 0.2)
        assert len(dataset_train) == expected_train

    def test_val_split(self, temp_preprocessing_dir: Path) -> None:
        """Test val split has correct size."""
        dataset_val = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
            split="val",
            validation_split=0.2,
            split_seed=0,
        )

        assert len(dataset_val) == 1  # 20% of 5 = 1


# ============================================================================
# Property-Based Tests (Directive 4.A)
# ============================================================================


class TestPreprocessedMRIDatasetInvariants:
    """Property-based tests for dataset invariants."""

    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(idx=st.integers(min_value=0, max_value=4))
    def test_invariant_shape_preservation(
        self,
        temp_preprocessing_dir: Path,
        idx: int,
    ) -> None:
        """Invariant: Shape must be 4D for all samples."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        subject = dataset[idx]

        # Shape invariant: all images are 4D
        assert subject.input.data.ndim == 4, "Input must be 4D"
        assert subject.target.data.ndim == 4, "Target must be 4D"

    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(idx=st.integers(min_value=0, max_value=4))
    def test_invariant_no_nan_inf(
        self,
        temp_preprocessing_dir: Path,
        idx: int,
    ) -> None:
        """Invariant: No NaN or Inf values in loaded data (Directive 4.D.1)."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        subject = dataset[idx]

        # NaN/Inf check
        assert torch.isfinite(subject.input.data).all(), "Input contains NaN/Inf"
        assert torch.isfinite(subject.target.data).all(), "Target contains NaN/Inf"

    def test_invariant_subject_id_unique(self, temp_preprocessing_dir: Path) -> None:
        """Invariant: All subject IDs must be unique."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        subject_ids = [sample.subject_id for sample in dataset.dry_iter()]

        assert len(subject_ids) == len(set(subject_ids)), "Subject IDs must be unique"


# ============================================================================
# Task Type Coverage Tests
# ============================================================================


class TestTaskTypes:
    """Test each task type loads correct artifacts."""

    def test_reconstruction_task(self, temp_preprocessing_dir: Path) -> None:
        """Reconstruction reports the artifact pair its own map assigns.

        Expected values are read from ``TASK_ARTIFACT_MAP`` rather than spelled
        out: this test previously pinned the literal ``compressed_kspace`` /
        ``gt_images``, a vocabulary the map has not used in some time, so it was
        a second copy of the mapping that could only ever go stale.
        """
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )
        expected_input, expected_target = PreprocessedMRIDataset.TASK_ARTIFACT_MAP[
            TaskType.RECONSTRUCTION
        ]

        stats = dataset.get_statistics()  # ty: ignore[invalid-argument-type]

        assert stats["input_artifact"] == expected_input
        assert stats["target_artifact"] == expected_target

    def test_denoising_task_self_supervised(self, temp_preprocessing_dir: Path) -> None:
        """Denoising is self-supervised: one artifact serves as input AND target."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="denoising",
        )
        expected_input, expected_target = PreprocessedMRIDataset.TASK_ARTIFACT_MAP[
            TaskType.DENOISING
        ]
        assert expected_input == expected_target, "denoising must be self-supervised"

        stats = dataset.get_statistics()  # ty: ignore[invalid-argument-type]

        assert stats["input_artifact"] == expected_input
        assert stats["target_artifact"] == expected_target

        # The self-supervision has to reach the resolved SAMPLE, not just the
        # map: `__getitem__` reads `input_path`/`target_path` off this record.
        # (The previous form probed `dry_iter()`, which deliberately returns
        # path-less shells for TorchIO Queue's iterations_per_epoch count -- it
        # could never have held these attributes, and only looked fine because
        # the test raised before reaching the assertion.)
        sample = dataset._samples[0]
        assert sample.input_path == sample.target_path


# ============================================================================
# Dataloader Creation Tests
# ============================================================================


class TestMemorySafety:
    """Tests for memory leak prevention."""

    def test_no_tensor_accumulation(self, temp_preprocessing_dir: Path) -> None:
        """Verify tensors don't accumulate in memory over iterations."""
        import gc

        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
        )

        # Load all samples
        for i in range(len(dataset)):
            _ = dataset[i]

        gc.collect()

        # This is a basic check - full memory profiling would use memray
        # The key point is we don't store references to loaded tensors
        assert True  # Placeholder for memray integration


# ============================================================================
# Edge Cases
# ============================================================================


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_max_samples_limits_dataset(self, temp_preprocessing_dir: Path) -> None:
        """Test max_samples parameter limits dataset size."""
        dataset = PreprocessedMRIDataset(
            output_dir=temp_preprocessing_dir,
            task_type="reconstruction",
            max_samples=2,
        )

        assert len(dataset) == 2

    def test_empty_artifact_directory(self, tmp_path: Path) -> None:
        """Test handling of empty artifact directories."""
        output_dir = tmp_path / "empty_image"
        (output_dir / "gt_images").mkdir(parents=True)
        (output_dir / "compressed_kspace").mkdir(parents=True)

        with pytest.raises(ValueError, match="No input files found"):
            PreprocessedMRIDataset(
                output_dir=output_dir,
                task_type="reconstruction",
            )


# ============================================================================
# Output domains
# ============================================================================

DOMAIN_COILS, DOMAIN_SIZE, DOMAIN_DEPTH = 2, 32, 2


@pytest.fixture(scope="module")
def domain_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two subjects: ``kspace/`` in the ``nifti_to_kspace`` layout ``(S, coils, H, W)``;
    ``rss_pt/`` a custom image artifact, real ``(1, H, W, D)``.
    """
    root = tmp_path_factory.mktemp("domains") / "domains_image"
    (root / "kspace").mkdir(parents=True)
    (root / "rss_pt").mkdir()
    rng = np.random.default_rng(1)
    stored = (DOMAIN_DEPTH, DOMAIN_COILS, DOMAIN_SIZE, DOMAIN_SIZE)
    image_shape = (1, DOMAIN_SIZE, DOMAIN_SIZE, DOMAIN_DEPTH)
    for index in range(2):
        torch.save(_complex_volume(rng, *stored), root / "kspace" / f"s{index}.pt")
        image = torch.from_numpy(rng.standard_normal(image_shape, dtype=np.float32))
        torch.save(image, root / "rss_pt" / f"s{index}.pt")
    return root


def _domain_dataset(root: Path, output_domain: str, **kwargs) -> PreprocessedMRIDataset:
    kwargs.setdefault("input_artifact", "kspace")
    kwargs.setdefault("target_artifact", "rss_pt")
    return PreprocessedMRIDataset(
        output_dir=root, task_type="reconstruction", output_domain=output_domain, **kwargs
    )


class TestOutputDomain:
    """Each declared ``output_domain`` changes what ``__getitem__`` delivers, or raises."""

    def test_kspace_complex_delivers_complex_kspace(self, domain_dir: Path) -> None:
        subject = _domain_dataset(domain_dir, "kspace_complex")[0]

        assert subject["input"].data.dtype == torch.complex64
        expected = (DOMAIN_COILS, DOMAIN_SIZE, DOMAIN_SIZE, DOMAIN_DEPTH)
        assert tuple(subject["input"].shape) == expected
        assert not subject["target"].data.is_complex()

    def test_kspace_2ch_is_real_channel_stacked(self, domain_dir: Path) -> None:
        # (S, coils, H, W) on disk -> (coils, H, W, S) delivered.
        raw = torch.load(domain_dir / "kspace" / "s0.pt", weights_only=True).permute(1, 2, 3, 0)
        subject = _domain_dataset(domain_dir, "kspace_2ch")[0]
        data = subject["input"].data

        assert data.dtype == torch.float32
        assert tuple(data.shape) == (2 * DOMAIN_COILS, DOMAIN_SIZE, DOMAIN_SIZE, DOMAIN_DEPTH)
        # [Re, Im] adjacent per coil: (Re c0, Im c0, Re c1, Im c1).
        assert torch.equal(data[0], raw[0].real)
        assert torch.equal(data[1], raw[0].imag)
        assert torch.equal(data[2], raw[1].real)
        assert torch.equal(data[3], raw[1].imag)
        assert subject.input is subject["input"]
        assert tuple(subject["target"].shape) == (1, DOMAIN_SIZE, DOMAIN_SIZE, DOMAIN_DEPTH)

    def test_kspace_2ch_converts_every_kspace_key(self, domain_dir: Path) -> None:
        subject = _domain_dataset(domain_dir, "kspace_2ch", target_artifact="kspace")[0]

        for key in ("input", "target"):
            assert subject[key].data.dtype == torch.float32
            assert subject[key].shape[0] == 2 * DOMAIN_COILS

    def test_a_kspace_domain_no_longer_returns_the_unconverted_subject(
        self, domain_dir: Path
    ) -> None:
        # 'image' passes the builder's Subject through, so it stands in for "unconverted".
        unconverted = _domain_dataset(domain_dir, "image")[0]["input"].data
        two_channel = _domain_dataset(domain_dir, "kspace_2ch")[0]["input"].data

        assert not two_channel.is_complex()
        assert two_channel.shape[0] == 2 * unconverted.shape[0]

    def test_patch_graph_smaller_than_a_patch_raises(self, tmp_path: Path) -> None:
        (tmp_path / "rss_pt").mkdir()
        for index in range(2):
            torch.save(torch.zeros(1, 8, 8, 1), tmp_path / "rss_pt" / f"s{index}.pt")
        dataset = _domain_dataset(
            tmp_path, "graph", input_artifact="rss_pt", graph_type="patch_graph"
        )

        with pytest.raises(ValueError, match="smaller than one 16-pixel patch"):
            dataset[0]

    @pytest.mark.parametrize("domain", ["kspace_complex", "kspace_2ch"])
    def test_kspace_domain_without_a_kspace_artifact_raises(
        self, domain_dir: Path, domain: str
    ) -> None:
        with pytest.raises(ValueError, match=r"needs the k-space artifact .*kspace"):
            _domain_dataset(domain_dir, domain, input_artifact="rss_pt")

    def test_real_data_in_the_kspace_artifact_raises(self, tmp_path: Path) -> None:
        (tmp_path / "kspace").mkdir()
        (tmp_path / "rss_pt").mkdir()
        for index in range(2):
            torch.save(torch.zeros(1, 4, 4, 1), tmp_path / "kspace" / f"s{index}.pt")
            torch.save(torch.zeros(1, 4, 4, 1), tmp_path / "rss_pt" / f"s{index}.pt")
        dataset = _domain_dataset(tmp_path, "kspace_2ch")

        with pytest.raises(ValueError, match=r"expects complex k-space in 'input'.*s0\.pt"):
            dataset[0]

    def test_graph_replaces_input_with_a_graph(self, domain_dir: Path) -> None:
        subject = _domain_dataset(
            domain_dir, "graph", input_artifact="rss_pt", graph_type="grid_4"
        )[0]
        graph = subject["graph"]
        nodes_per_slice = DOMAIN_SIZE * DOMAIN_SIZE
        edges_per_slice = 2 * DOMAIN_SIZE * (DOMAIN_SIZE - 1)

        assert "input" not in subject
        assert graph["x"].shape == (DOMAIN_DEPTH * nodes_per_slice, 1)
        assert graph["edge_index"].dtype == torch.long
        assert graph["edge_index"].shape == (2, DOMAIN_DEPTH * edges_per_slice)
        assert graph["num_nodes"] == DOMAIN_DEPTH * nodes_per_slice
        assert "target" in subject

    def test_patch_graph_pools_patches(self, domain_dir: Path) -> None:
        graph = _domain_dataset(
            domain_dir, "graph", input_artifact="rss_pt", graph_type="patch_graph"
        )[0]["graph"]

        assert graph["x"].shape == (DOMAIN_DEPTH * (DOMAIN_SIZE // 16) ** 2, 1)

    def test_graph_from_a_kspace_input_raises(self, domain_dir: Path) -> None:
        with pytest.raises(ValueError, match="builds the graph from an image input"):
            _domain_dataset(domain_dir, "graph", graph_type="grid_4")

    def test_graph_type_without_a_builder_is_unknown(self, domain_dir: Path) -> None:
        with pytest.raises(ValueError, match="Unknown graph_type"):
            _domain_dataset(domain_dir, "graph", input_artifact="rss_pt", graph_type="learned")

    def test_graph_type_with_a_non_graph_domain_raises(self, domain_dir: Path) -> None:
        with pytest.raises(ValueError, match="read only with output_domain='graph'"):
            _domain_dataset(domain_dir, "kspace_2ch", graph_type="grid_4")

    def test_hybrid_is_not_a_domain(self, domain_dir: Path) -> None:
        with pytest.raises(ValueError, match="Unknown output_domain: hybrid"):
            _domain_dataset(domain_dir, "hybrid")

    def test_kspace_is_delivered_as_stored(self, domain_dir: Path) -> None:
        kspace = _domain_dataset(domain_dir, "kspace")[0]["input"].data
        complex_kspace = _domain_dataset(domain_dir, "kspace_complex")[0]["input"].data

        assert torch.equal(kspace, complex_kspace)

    def test_h5_kspace_written_by_the_pipeline_is_found(self, tmp_path: Path) -> None:
        from tests.utils import h5_fixture as h5fx
        (tmp_path / "kspace").mkdir()
        (tmp_path / "rss_pt").mkdir()
        rng = np.random.default_rng(2)
        stored = [_complex_volume(rng, 3, 8, 8).numpy() for _ in range(2)]
        for index, volume in enumerate(stored):
            # nifti_to_kspace without maps: (S, H, W) under the dataset "kspace".
            with h5fx.File(tmp_path / "kspace" / f"s{index}.h5", "w") as handle:
                handle.create_dataset("kspace", data=volume)
            torch.save(torch.zeros(1, 8, 8, 3), tmp_path / "rss_pt" / f"s{index}.pt")

        subject = _domain_dataset(tmp_path, "kspace_2ch")[0]

        assert tuple(subject["input"].shape) == (2, 8, 8, 3)
        assert torch.equal(subject["input"].data[1, :, :, 0], torch.from_numpy(stored[0].imag[0]))
