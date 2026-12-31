"""``codecs.reuse_reads``: one decode per file inside the block, none cached after it."""

import pytest

from spectramr.infrastructure.checkpointing import codecs


@pytest.fixture
def decodes(tmp_path, monkeypatch):
    path = tmp_path / "a.pt"
    path.write_bytes(b"")
    seen = []

    class _Codec:
        def read(self, p):
            seen.append(p)
            return {"n": len(seen)}

    monkeypatch.setattr(codecs, "codec_for", lambda _fmt: _Codec())
    monkeypatch.setattr(codecs, "validate", lambda state, source: state)
    return path, seen


def test_reads_are_shared_only_inside_the_block(decodes):
    path, seen = decodes
    with codecs.reuse_reads():
        assert codecs.read(path) is codecs.read(str(path))
    assert len(seen) == 1
    codecs.read(path)
    codecs.read(path)
    assert len(seen) == 3


def test_the_block_releases_on_error(decodes):
    path, seen = decodes
    with pytest.raises(RuntimeError), codecs.reuse_reads():
        codecs.read(path)
        raise RuntimeError("load failed")
    codecs.read(path)
    assert len(seen) == 2


def test_a_block_within_another_shares_its_reads(decodes):
    path, seen = decodes
    with codecs.reuse_reads():
        with codecs.reuse_reads():
            codecs.read(path)
        codecs.read(path)
    assert len(seen) == 1
