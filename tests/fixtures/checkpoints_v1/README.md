# Schema-1 checkpoint fixtures

Real files from a 6-iteration CPU run of `tests/fixtures/tiny_cpu_run.py` (dummy model, safetensors), kept so the
1 -> 2 converter is tested on what a writer produced rather than on a hand-built state.

- `with_manifest_run/`: written by `lifecycle/wave6-base` at `05a48195e3` (G2: `meta["manifest"]` present).
- `no_manifest_run/`: written by `lifecycle/wave5-base` at `1adbd6df16` (no manifest).
- Each run keeps its `checkpoints/step_00000006.safetensors` and `provenance.json` only.
