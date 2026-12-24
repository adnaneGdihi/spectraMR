"""``spectramr list-features``."""

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

logger = logging.getLogger(__name__)


def list_features(args: argparse.Namespace) -> int:
    """List available features (models, losses, metrics, strategies, physics, services)."""
    # ``tools/`` is a repo-root dev package, not part of the installed
    # ``spectramr`` distribution, so a bare ``from tools...`` only resolves when
    # CWD is the repo root. On a cluster job dir that ImportErrors. Locate the
    # repo root relative to this file and add it to sys.path so the command
    # works regardless of CWD.
    try:
        from tools.generate_feature_matrix import FeatureMatrixGenerator
    except ImportError:
        repo_root = Path(__file__).resolve().parents[3]  # …/cli/app.py → repo root
        tools_dir = repo_root / "tools"
        if not tools_dir.is_dir():
            logger.error(
                "list-features needs the repo-root 'tools/' package, which was "
                "not found (looked in %s). Run from a source checkout.",
                repo_root,
            )
            return 1
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from tools.generate_feature_matrix import FeatureMatrixGenerator

    try:
        generator = FeatureMatrixGenerator()
        generator.generate()

        if args.module == "all":
            # Generate output for all modules
            if args.format == "markdown":
                output = generator.generate_markdown()
                if args.output:
                    output_path = Path(args.output)
                    generator.generate_markdown(output_path)
                    logger.info(f"Markdown saved to {output_path}")
                else:
                    print(output)
            elif args.format == "json":
                output = generator.generate_json()
                if args.output:
                    output_path = Path(args.output)
                    generator.generate_json(output_path)
                    logger.info(f"JSON saved to {output_path}")
                else:
                    print(output)
            elif args.format == "csv":
                output = generator.generate_csv()
                if args.output:
                    output_dir = Path(args.output)
                    output = generator.generate_csv(output_dir)
                logger.info(f"CSV files generated:\n{output}")
        else:
            # Generate for specific module
            features = generator.introspector.introspect_module(args.module)

            if args.format == "markdown":
                output = generator._create_markdown_table(
                    features, columns=["name", "description", "class_name"]
                )
                print(f"## {args.module.capitalize()} Features\n")
                print(output)
            elif args.format == "json":
                import json

                output = json.dumps([asdict(f) for f in features], indent=2)
                print(output)
            elif args.format == "csv":
                import csv

                writer = csv.DictWriter(
                    sys.stdout,
                    fieldnames=[
                        "name",
                        "class_name",
                        "module",
                        "description",
                    ],
                )
                writer.writeheader()
                for feature in features:
                    writer.writerow(
                        {
                            "name": feature.name,
                            "class_name": feature.class_name,
                            "module": feature.module,
                            "description": feature.description[:60],
                        }
                    )

        return 0

    except Exception as e:
        logger.error(f"Error listing features: {e}")
        import traceback

        traceback.print_exc()
        return 1


def attach_subparsers(subparsers: argparse._SubParsersAction) -> None:
    # List features command
    features_parser = subparsers.add_parser(
        "list-features", help="List available features (models, losses, metrics, etc.)"
    )
    features_parser.add_argument(
        "--module",
        "-m",
        choices=[
            "all",
            "models",
            "losses",
            "metrics",
            "strategies",
            "physics",
            "services",
        ],
        default="all",
        help="Module to list features for",
    )
    features_parser.add_argument(
        "--format",
        "-f",
        choices=["markdown", "json", "csv"],
        default="markdown",
        help="Output format",
    )
    features_parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Output file path (if not provided, prints to stdout)",
    )
    features_parser.set_defaults(func=list_features)
