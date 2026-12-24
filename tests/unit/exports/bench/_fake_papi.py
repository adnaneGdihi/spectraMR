"""A fake ``pypapi.papi_low``: counters, conflicts and denials are configurable per test."""

from spectramr.exports.bench.capability import PapiBinding


class FakePapi:
    def __init__(self, missing=(), conflicts=(), hwctrs=4, denied=(), init_error=None):
        self.missing, self.conflicts, self.hwctrs = set(missing), list(conflicts), hwctrs
        self.denied, self.init_error = set(denied), init_error
        self.sets: dict[int, list[str]] = {}
        self.destroyed: list[int] = []

    def library_init(self, ver):
        if self.init_error:
            raise self.init_error
        return 0x07010000

    def num_hwctrs(self):
        return self.hwctrs

    def query_named_event(self, name):
        if name in self.missing:
            raise RuntimeError(f"PAPI_ENOEVNT: {name} does not exist")

    def create_eventset(self):
        self.sets[len(self.sets)] = []
        return len(self.sets) - 1

    def add_named_event(self, es, name):
        if name in self.denied:
            raise PermissionError("Permission denied (perf_event_open)")
        for a, b in self.conflicts:
            if name in (a, b) and {a, b} - {name} & set(self.sets[es]):
                raise RuntimeError("PAPI_ECNFLCT: counter conflict")
        self.sets[es].append(name)

    def cleanup_eventset(self, es):
        self.sets[es] = []

    def destroy_eventset(self, es):
        self.destroyed.append(es)

    def start(self, es):
        return None

    def stop(self, es):
        return [7 * (i + 1) for i in range(len(self.sets[es]))]


def binding(**kw) -> PapiBinding:
    return PapiBinding(FakePapi(**kw), 0x07010000)
