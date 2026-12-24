"""At exit every feed ends before any pass, and one that cannot close does not stop the others."""

from spectramr.data.plane import open_passes


class _One:
    def __init__(self, name, log, fails=False):
        self.name, self.log, self.fails = name, log, fails

    def close(self):
        self.log.append(self.name)
        if self.fails:
            raise RuntimeError("Already borrowed")


def test_the_feeds_end_first_and_a_borrowed_pass_does_not_stop_the_rest(monkeypatch, caplog):
    import weakref

    monkeypatch.setattr(open_passes, "_FEEDS", weakref.WeakSet())
    monkeypatch.setattr(open_passes, "_PASSES", weakref.WeakSet())
    log = []
    kept = [open_passes.track_pass(_One(f"pass{i}", log, fails=True)) for i in range(3)]
    kept.append(open_passes.track_feed(_One("feed", log)))
    open_passes._close_all()
    assert log[0] == "feed" and sorted(log[1:]) == ["pass0", "pass1", "pass2"]
    assert len(caplog.records) == 3
