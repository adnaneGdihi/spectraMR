"""Load harvested runs into a local MLflow store, so MLflow's compare and image views apply.

Laptop-side only: the clusters keep writing plain files, and this reads the same records
the hub draws (one harvest, so the two never disagree). One MLflow experiment per campaign;
each run keeps its own steps. A run is re-synced only when its source files change, which
a fingerprint tag records. Only validation image strips are copied into the store (they
have a step, so MLflow's slider can use them); every other file stays linked by path.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

from .design import designs
from .discover import campaign_kind
from .harvest import curves, harvest
from .run_assets import validation_images

logger = logging.getLogger(__name__)

try:
    from mlflow.entities import Metric, Param, RunStatus
    from mlflow.tracking import MlflowClient

    HAVE_MLFLOW = True
except ImportError:  # the `tracking` extra is optional; the hub builds without it
    HAVE_MLFLOW = False

IDS = "mlflow_ids.json"
# MLflow 3 opens an experiment in its GenAI (tracing) views unless it is tagged as model training.
KIND_TAG, KIND = "mlflow.experimentKind", "custom_model_development"
_BATCH = 900  # MLflow caps one log_batch at 1000 metrics
_PARAM_MAX = 6000
# MLflow's own charts take more than a page; every row of a long run would be millions.
MLFLOW_TRAIN_POINTS = 2000


def default_uri(out: Path) -> str:
    return f"sqlite:///{(out / 'mlflow.db').resolve()}"


def _ms(iso: str | None) -> int:
    try:
        return int(datetime.fromisoformat(str(iso)).timestamp() * 1000)
    except (TypeError, ValueError):
        return 0


def _folder_ms(run: Path) -> int:
    files = [run / "resolved_config.json", run / "run_summary.json", run]
    times = [f.stat().st_mtime for f in files if f.exists()]
    return int(min(times) * 1000) if times else 0


def fingerprint(run: Path) -> str:
    """Hash of the size and mtime of every file a synced run is built from."""
    files = [run / "run_summary.json", run / "resolved_config.json"]
    files += sorted((run / "logs").glob("*_metrics.csv"))
    files += sorted(run.glob("inference*/test_metrics.json"))
    files += sorted(run.glob("logs/metrics/*_images/*.png"))
    h = hashlib.sha1()
    for f in files:
        if f.exists():
            st = f.stat()
            h.update(f"{f.name}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def _experiment(client: MlflowClient, campaign: str, meta: dict, artifacts: Path) -> str:
    name = f"hub/{campaign}"
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        # Stores synced before the kind tag existed open in MLflow 3's GenAI views; set it again.
        client.set_experiment_tag(exp.experiment_id, KIND_TAG, KIND)
        return exp.experiment_id
    tags = {"hub.campaign": campaign, "hub.kind": campaign_kind(campaign), KIND_TAG: KIND}
    if meta.get("description"):
        tags["mlflow.note.content"] = meta["description"]
    return client.create_experiment(
        name, artifact_location=(artifacts / campaign).resolve().as_uri(), tags=tags
    )


def _metrics(curves: dict | None, tests: list[dict], ts: int) -> list[Metric]:
    out = []
    for phase in ("train", "val"):
        cols = (curves or {}).get(phase) or {}
        steps = cols.get("iteration") or []
        for name, vals in cols.items():
            if name == "iteration":
                continue
            out += [
                Metric(f"{phase}/{name}", v, ts, int(s))
                for s, v in zip(steps, vals, strict=False)
                if v is not None and s is not None
            ]
    for t in tests:
        step = int(t.get("weights_iteration") or 0)
        out += [Metric(f"test/{t['variant']}/{m}", v, ts, step) for m, v in t["metrics"].items()]
    return out


def _params(rec: dict, values: dict) -> list[Param]:
    base = {k: rec.get(k) for k in ("R", "pattern", "model", "strategy", "params", "gpu")}
    items = {**{f"hub.{k}": v for k, v in base.items()}, **values}
    return [
        Param(k, json.dumps(v) if not isinstance(v, str) else v[:_PARAM_MAX])
        for k, v in items.items()
        if v is not None
    ]


def _log_images(client: MlflowClient, run_id: str, run: Path, hub: Path) -> int:
    from PIL import Image

    n = 0
    for entry in validation_images(run, hub):
        for kind, key in (("fake", "val/reconstruction"), ("real", "val/reference")):
            for i, rel in enumerate(entry.get(kind, [])):
                with Image.open((hub / rel).resolve()) as im:
                    client.log_image(run_id, im.copy(), key=f"{key}_{i}", step=entry["step"])
                n += 1
    return n


def sync(root: Path, out: Path, tracking_uri: str | None = None) -> dict:
    """Sync every run under ``root``; write and return the hub's id map (``out/mlflow_ids.json``)."""
    if not HAVE_MLFLOW:
        raise SystemExit("MLflow is not installed: pip install 'spectramr[tracking]'")
    root, out = root.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    uri = tracking_uri or default_uri(out)
    client = MlflowClient(tracking_uri=uri)
    index = harvest(root, out, lambda *_: None)
    camps = designs(root, index["runs"], out)
    ids: dict = {"tracking_uri": uri, "experiments": {}, "runs": {}}
    done = skipped = images = 0
    for rec in index["runs"]:
        if not rec.get("dir"):
            continue
        run = (out / rec["dir"]).resolve()
        meta = camps.get(rec["campaign"], {})
        exp_id = ids["experiments"].setdefault(
            rec["campaign"], _experiment(client, rec["campaign"], meta, out / "mlartifacts")
        )
        fp = fingerprint(run)
        found = client.search_runs([exp_id], filter_string=f"tags.`hub.run_id` = '{rec['id']}'")
        if found and found[0].data.tags.get("hub.fingerprint") == fp:
            ids["runs"][rec["id"]] = [exp_id, found[0].info.run_id]
            skipped += 1
            continue
        for old in found:
            client.delete_run(old.info.run_id)
        tags = {
            "hub.run_id": rec["id"],
            "hub.campaign": rec["campaign"],
            "hub.fingerprint": fp,
            "hub.status": rec["status"],
            "hub.folder": str(run),
            "hub.role": (meta.get("roles") or {}).get(rec["id"], ""),
        }
        note = ((meta.get("text") or {}).get(rec["id"]) or {}).get("description")
        if note:
            tags["mlflow.note.content"] = note
        # A run that crashed before writing its summary has no start time; the folder's
        # oldest marker stands in, so MLflow does not date it to the sync.
        start = _ms(rec.get("started")) or _folder_ms(run)
        mrun = client.create_run(exp_id, start_time=start or None, tags=tags, run_name=rec["name"])
        rid = mrun.info.run_id
        params = _params(rec, (meta.get("values") or {}).get(rec["id"], {}))
        for i in range(0, len(params), 100):
            client.log_batch(rid, params=params[i : i + 100])
        tests = [t for t in index["tests"] if t["run"] == rec["id"]]
        metrics = _metrics(curves(run, MLFLOW_TRAIN_POINTS), tests, start)
        for i in range(0, len(metrics), _BATCH):
            client.log_batch(rid, metrics=metrics[i : i + _BATCH])
        images += _log_images(client, rid, run, out)
        status = RunStatus.FINISHED if rec["status"] == "success" else RunStatus.FAILED
        end = start + int((rec.get("duration_h") or 0) * 3_600_000) if start else None
        client.set_terminated(rid, status=RunStatus.to_string(status), end_time=end)
        ids["runs"][rec["id"]] = [exp_id, rid]
        done += 1
    (out / IDS).write_text(json.dumps(ids, indent=1))
    logger.info("MLflow: %d runs synced, %d unchanged, %d images", done, skipped, images)
    return {**ids, "synced": done, "unchanged": skipped, "images": images}
