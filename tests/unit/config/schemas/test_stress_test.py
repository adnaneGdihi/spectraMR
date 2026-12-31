import pytest

from spectramr.config.schemas.stress_test import StressSpecSchema


@pytest.mark.parametrize(
    "change, match",
    [
        ({"axes": {}}, "at least 1"),
        ({"axes": {"field": {}}}, "without levels"),
        ({"axes": {"field": {"nominal": {}}}}, "reference condition"),
        ({"axes": {"fi=eld": {"a": {}}}}, "letters"),
        ({"axes": {"field": {"a": {"scaner": {}}}}}, "Extra inputs"),
        ({"axes": {"field": {"a": {}}}, "sense": 1}, "Extra inputs"),
    ],
)
def test_a_file_that_would_be_misread_is_refused(change, match):
    with pytest.raises(ValueError, match=match):
        StressSpecSchema.model_validate(change)
