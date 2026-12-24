"""CLI subcommand package — main app + regulatory submodule.

The unified CLI entrypoint historically lived in ``src/cli.py`` (a single
1500+ line module). When ``src/cli/regulatory.py`` was added in commit
141f29b6c, the package directory began *shadowing* the file: Python's
import machinery resolves ``spectramr.cli`` to ``src/cli/__init__.py``
whenever both targets exist, leaving the original file's symbols
(``train``, ``predict``, ``list_features``, …) unreachable.

The fix relocates the original module to :mod:`spectramr.cli.app` and re-
exports every public symbol from here so existing call sites
(``from spectramr.cli import list_features``, ``python -m spectramr.cli train …``)
continue to work without changes.
"""

# Re-export the subcommand surface so tests / scripts that do
# ``from spectramr.cli import list_features`` keep resolving. Each name comes
# from the module that owns it.
from spectramr.cli import regulatory
from spectramr.cli.app import main
from spectramr.cli.commands.audit import audit
from spectramr.cli.commands.benchmark import benchmark
from spectramr.cli.commands.campaign_control import campaign_cancel, campaign_status
from spectramr.cli.commands.campaign_evaluate import campaign_evaluate
from spectramr.cli.commands.campaign_submit import campaign_submit
from spectramr.cli.commands.campaign_watch import campaign_watch
from spectramr.cli.commands.export import export
from spectramr.cli.commands.hpo import hpo_cmd
from spectramr.cli.commands.list_features import list_features
from spectramr.cli.commands.meta_evaluate import meta_evaluate
from spectramr.cli.commands.predict import predict
from spectramr.cli.commands.report import report
from spectramr.cli.commands.train import sanity_check, train

__all__ = [
    # App entrypoints — kept in roughly the same order as the original
    # argparse subcommand registration in ``app.main()``.
    "main",
    "train",
    "sanity_check",
    "predict",
    "benchmark",
    "export",
    "list_features",
    "audit",
    "campaign_submit",
    "campaign_status",
    "campaign_evaluate",
    "campaign_cancel",
    "campaign_watch",
    "hpo_cmd",
    "report",
    "meta_evaluate",
    # Specialised entrypoint package.
    "regulatory",
]
