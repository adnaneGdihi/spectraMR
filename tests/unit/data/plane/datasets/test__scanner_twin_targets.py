"""The mask of the measured lines sits in the centre of the target grid."""

import torch

from spectramr.data.plane.datasets._scanner_twin_targets import line_mask, unit_coils, unshaded


def test_the_mask_marks_the_measured_lines_of_the_smaller_scan() -> None:
    lines = torch.tensor([0, 3])
    mask = line_mask(lines, (8, 12), (4, 6), torch.device("cpu"))
    want = torch.zeros(1, 8, 12)
    want[0, [2, 5], 3:9] = 1.0
    assert torch.equal(mask, want)


def test_a_combined_image_times_the_shading_gives_the_object_back() -> None:
    coils = torch.randn(4, 8, 8, dtype=torch.complex64)
    coils[:, 0] = 0  # no coil sees the first row
    image = torch.randn(2, 8, 8, dtype=torch.complex64)
    maps, rss = unit_coils(coils)
    combined = (maps.conj() * coils * image[:, None]).sum(1)
    found = unshaded(combined, rss)
    torch.testing.assert_close(found[:, 1:], image[:, 1:], atol=1e-4, rtol=1e-4)
    assert not found[:, 0].any()
