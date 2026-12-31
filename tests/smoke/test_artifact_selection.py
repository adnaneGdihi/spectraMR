import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset
from tests.utils import nifti_fixture as nii


class TestArtifactSelection(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.root = Path(self.test_dir)

        # Create dummy artifacts
        (self.root / "custom_input").mkdir()
        (self.root / "custom_target").mkdir()

        # Create dummy NIfTI files
        affine = np.eye(4)
        data = np.zeros((10, 10, 10), dtype=np.float32)
        img = nii.Nifti1Image(data, affine)

        nii.save(img, self.root / "custom_input" / "sub-01.nii.gz")
        nii.save(img, self.root / "custom_target" / "sub-01.nii.gz")

        # Create 'default' artifacts to prove we are NOT using them
        (self.root / "compressed_kspace").mkdir()
        (self.root / "gt_images").mkdir()
        (self.root / "compressed_kspace" / "default.pt").touch()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_artifact_override(self):
        """Test that input_artifact and target_artifact args override defaults."""

        # Init dataset with overrides
        ds = PreprocessedMRIDataset(
            output_dir=self.root,
            task_type="reconstruction",  # Defaults to compressed_kspace -> gt_images
            input_artifact="custom_input",
            target_artifact="custom_target",
            load_coil_sensitivity=False,
            load_statistics=False,
        )

        # Check internal state
        self.assertEqual(ds.input_artifact_override, "custom_input")  # ty: ignore[missing-attribute]
        self.assertEqual(ds.target_artifact_override, "custom_target")  # ty: ignore[missing-attribute]

        # Check validation logic (should pass since files exist)
        # Check if samples were found
        self.assertTrue(len(ds) > 0)

        # Check that it actually loaded the correct files
        sample = ds[0]
        # PreprocessedMRIDataset returns sample dict or object?
        # It references file paths

        # Check that it actually loaded the correct files
        sample = ds[0]
        # Verify keys
        assert "input" in sample
        assert "target" in sample

        # Verify path
        input_image = sample["input"]
        # Just check we loaded the data
        self.assertEqual(input_image.data.numel(), 1000)

        # We can also check that the other file corresponds
        # But PreprocessedMRIDataset doesn't expose input_files list directly
        # It's inside _samples which is list of dicts.
        pass

    def test_factory_passing(self):
        """The artifact names of a real config reach both datasets, and the files they read."""
        from spectramr.config.settings import TrainingSettings
        from spectramr.infrastructure.builders.context import BuilderContext
        from spectramr.infrastructure.builders.directors.data_pipeline_director import (
            DataPipelineDirector,
        )
        from tests.unit.config.test_settings import _minimal_config

        settings = TrainingSettings(
            **{
                **_minimal_config(),
                "data": {
                    "dataset_type": "preprocessed",
                    "source": {"root": str(self.root)},
                    "sampling": {
                        "patch_size": (64, 64),
                        "queue_length": 10,
                        "samples_per_volume": 1,
                    },
                    "loader": {"batch_size": 1, "num_workers": 0, "pin_memory": False},
                    "domain": {"input_artifact": "custom_input", "target_artifact": "custom_target"},
                },
            }
        )

        # A second subject: one subject cannot be split into a training and a validation side.
        img = nii.Nifti1Image(np.ones((10, 10, 10), dtype=np.float32), np.eye(4))
        for side in ("custom_input", "custom_target"):
            nii.save(img, self.root / side / "sub-02.nii.gz")

        built = {}
        real = PreprocessedMRIDataset.__init__

        def spy(self, *args, **kwargs):
            built[kwargs["split"]] = self
            real(self, *args, **kwargs)

        with patch.object(PreprocessedMRIDataset, "__init__", spy):
            DataPipelineDirector(BuilderContext(config=settings)).build_dataloaders()

        self.assertEqual(sorted(built), ["train", "val"])
        paths = set()
        for ds in built.values():
            self.assertEqual(ds.input_artifact_override, "custom_input")
            self.assertEqual(ds.target_artifact_override, "custom_target")
            for s in ds._samples:
                self.assertEqual(Path(s.input_path).parent.name, "custom_input")
                self.assertEqual(Path(s.target_path).parent.name, "custom_target")
                paths.add(Path(s.input_path).name)
        self.assertEqual(paths, {"sub-01.nii.gz", "sub-02.nii.gz"})


if __name__ == "__main__":
    unittest.main()
