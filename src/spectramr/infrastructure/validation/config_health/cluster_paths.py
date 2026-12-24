"""Hardcoded cluster paths."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class ClusterPathHealthChecks:
    """Hardcoded cluster paths."""

    # ─────────────────────────────────────────────────────────────── #
    # F5 / 2026-05-17 round 6 — hardcoded cluster-path detection
    #
    # 68+13 hits in 2026-05-16 smoke (E16) came from YAMLs hardcoding
    # ``/project/<group>/<user>/spectramr/data/manifests/...`` as the
    # manifest path. On the local box those paths don't exist; on the
    # cluster they only exist after a manual sync. Per CLAUDE.md
    # pitfall #16, the fix is to use ``PathResolver.resolve()`` so the
    # path adapts to the host. The audit-time check catches the
    # hardcoded form and refuses to proceed.
    #
    # F5b / 2026-05-18 — the May 18 cluster smoke surfaced 2 arms that
    # passed audit but failed training start-up with the SAME check.
    # Root cause: a YAML with ``data.data_root: ./data`` (or schema
    # default) was joined against ``PROJECT_ROOT=/project/<user>/...``
    # by ``PathNormalizer`` after the audit had inspected the raw YAML
    # value but before training re-ran the check on the resolved
    # value. The fix exempts paths that live *under* the user's own
    # configured ``SPECTRAMR_DATA_ROOT`` / ``PROJECT_ROOT`` — that's where
    # the data is supposed to be, not a leaked literal.
    #
    # Audit anchor: TODO/audit/smoke_audit_20260516.md §F5,
    # tests_experiments/smoke_test/smoke_test_all_20260518_120147.log
    # (cs_mno_burgers, experiment_75_xdiffusion_latent_bridge).
    # ─────────────────────────────────────────────────────────────── #

    #: Shared-cluster mount roots a config must never hardcode.
    #:
    #: These are GENERIC prefixes, not one site's allocation names. The list
    #: used to enumerate three specific allocations, which made the check fire
    #: only for the sites that happened to be listed -- every other cluster's
    #: hardcoded path sailed through, and the enumeration additionally shipped
    #: this site's identity in the package source. Any absolute path under a
    #: shared mount is unportable regardless of whose allocation it names, so
    #: the general prefix is both identity-free and a strictly stronger check.
    #: The docstring of :meth:`check_hardcoded_cluster_paths` already promised
    #: exactly this behaviour.
    #:
    #: A path under the user's OWN configured root stays exempt --
    #: see :meth:`_user_configured_roots`.
    _FORBIDDEN_PATH_PREFIXES: frozenset[str] = frozenset(
        {
            "/project/",
            "/scratch/",
        }
    )

    _PATH_FIELDS_TO_CHECK = (
        (
            "data.data_root",
            lambda c: getattr(getattr(c, "data", None), "source", None) and c.data.source.root,
        ),
        (
            "data.index_path",
            lambda c: (
                getattr(getattr(c, "data", None), "source", None) and c.data.source.index_path
            ),
        ),
        (
            "data.validation_index_path",
            lambda c: (
                getattr(getattr(c, "data", None), "source", None)
                and c.data.source.validation_index_path
            ),
        ),
        (
            "data.test_index_path",
            lambda c: getattr(getattr(c, "data", None), "test_index_path", None),
        ),
    )

    @classmethod
    def _user_configured_roots(
        cls,
    ) -> tuple[str, ...]:
        """Return the user's configured project/data roots, normalised with a
        trailing slash so prefix checks don't false-positive on a partial
        directory name.

        A path that lives *under* the user's own ``PROJECT_ROOT`` /
        ``SPECTRAMR_DATA_ROOT`` / ``SPECTRAMR_ROOT`` is not a "leak" — it is
        exactly where the data is supposed to live. We want this check to
        fire only when a YAML hardcodes some *other* team's cluster prefix
        (a literal copied from an old config or an upstream sibling repo).

        F5c / 2026-05-20 — Auto-detect the running user's own cluster mount
        from ``$USER`` + ``cwd`` so the check exempts the legitimate case
        ("I am ``$USER`` running from ``/project/<group>/$USER/...``") without
        requiring the cluster ``.env`` to set ``SPECTRAMR_DATA_ROOT``
        explicitly. The auto-detected root is the shortest subtree under a
        forbidden prefix that ENDS at the running user's own segment — a
        colleague's leaked literal (``/project/<group>/<someone-else>/``)
        never matches and still fires.

        ``$USER`` may sit at any depth under the mount: ``/scratch/$USER/``
        and ``/project/<group>/$USER/`` are both real layouts, so the segment
        is searched for rather than assumed to be the first one.
        """
        import os
        from pathlib import Path

        roots: list[str] = []
        for env_var in ("SPECTRAMR_DATA_ROOT", "PROJECT_ROOT", "SPECTRAMR_ROOT"):
            v = os.environ.get(env_var)
            if not v:
                continue
            v = v.rstrip("/") + "/"
            if v not in roots:
                roots.append(v)

        # Auto-detect: if cwd lives under a forbidden cluster prefix AND
        # the running user's name appears as a path segment under that
        # prefix, treat the user's account-level subtree as a configured
        # root. This is the "I AM the cluster owner; this IS my mount"
        # case that the env-var exemption was meant to cover.
        user = os.environ.get("USER", "")
        if user:
            try:
                cwd_parts = Path.cwd().resolve().parts
            except (OSError, RuntimeError):
                cwd_parts = ()
            for prefix in cls._FORBIDDEN_PATH_PREFIXES:
                prefix_parts = Path(prefix).parts
                # ``cwd`` starts with the forbidden prefix?
                if len(cwd_parts) < len(prefix_parts) + 1:
                    continue
                if cwd_parts[: len(prefix_parts)] != prefix_parts:
                    continue
                # SOME segment under the mount must equal $USER -- not
                # necessarily the first, since ``/project/<group>/$USER/`` is
                # as common a layout as ``/scratch/$USER/``. Stop at the
                # shallowest match so the exempted subtree is the user's own
                # directory and no wider; a colleague's directory under the
                # same mount never matches, so their leaked literal still
                # fires.
                for depth in range(len(prefix_parts), len(cwd_parts)):
                    if cwd_parts[depth] != user:
                        continue
                    auto_root = str(Path(*cwd_parts[: depth + 1])) + "/"
                    if auto_root not in roots:
                        roots.append(auto_root)
                    break
        return tuple(roots)

    def check_hardcoded_cluster_paths(
        self,
        config: TrainingSettings,
    ) -> HealthCheckResult:
        """Reject hardcoded cluster paths under ``/project/`` or ``/scratch/``.

        A path that resolves *under* the user's own configured
        ``SPECTRAMR_DATA_ROOT`` or ``PROJECT_ROOT`` is exempt: it indicates
        the user has correctly pointed the framework at their cluster
        mount, not that they hardcoded somebody else's prefix.
        """
        check_name = "hardcoded_cluster_paths"
        user_roots = self._user_configured_roots()
        offenders = []
        for field_name, getter in self._PATH_FIELDS_TO_CHECK:
            value = getter(config)
            if value is None:
                continue
            value_str = str(value)
            # Skip if the path lives under the user's own configured root.
            if any(value_str.startswith(r) for r in user_roots):
                continue
            for forbidden in self._FORBIDDEN_PATH_PREFIXES:
                if value_str.startswith(forbidden):
                    offenders.append((field_name, value_str, forbidden))
                    break
        if not offenders:
            return HealthCheckResult(
                True,
                check_name,
                "no hardcoded cluster paths detected",
                "info",
            )
        first_field, first_val, first_prefix = offenders[0]
        return HealthCheckResult(
            False,
            check_name,
            (
                f"{first_field}={first_val!r} starts with hardcoded "
                f"cluster prefix {first_prefix!r}. Per CLAUDE.md "
                f"pitfall #16, use PathResolver.resolve() or a "
                f"relative path under data/manifests/. "
                f"({len(offenders)} field(s) affected.) "
                f"If this IS your cluster mount, set "
                f"SPECTRAMR_DATA_ROOT={first_prefix.rstrip('/')}/<your-account>/ "
                f"and the check will exempt paths under that root."
            ),
            "error",
            category="hardcoded_cluster_path",
            yaml_keys=[f for f, _, _ in offenders],
            fix_hint=(
                "Replace the hardcoded path with a relative path "
                "(e.g. 'data/manifests/foo.json') and rely on "
                "PathResolver to resolve it via DATA_ROOT or symlinks. "
                "Both local and cluster setups then work without YAML "
                "edits. Alternatively, set SPECTRAMR_DATA_ROOT to your "
                "own cluster mount so the check exempts paths under it."
            ),
        )
