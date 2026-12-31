"""Paired-PNG records: matching by filename and the identity the split guard digests."""

from spectramr.data.index.png_paired_index import build_png_paired_index


def test_a_record_carries_its_filename_as_file_id(tmp_path):
    for folder, names in (("A_LRSI", ("a.png", "b.png")), ("A_HRSI", ("a.png", "c.png"))):
        (tmp_path / folder).mkdir()
        for name in names:
            (tmp_path / folder / name).touch()
    (record,) = build_png_paired_index(tmp_path)
    assert record["file_id"] == record["stem"] == "a.png"
