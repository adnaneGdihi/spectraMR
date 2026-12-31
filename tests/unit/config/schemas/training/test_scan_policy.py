import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.scan_policy import ScanPolicySchema


@pytest.mark.parametrize(
    "bad",
    [{"policies": [], "budget_s": 1}, {"policies": ["greedy"], "budget_s": 0},
     {"policies": ["greedy"], "budget_s": 1, "unknown": 2}],
)  # fmt: skip
def test_bad_blocks_raise(bad):
    with pytest.raises(ValidationError):
        ScanPolicySchema(**bad)
