"""CLI commands for the public prediction-table audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from embedding_bench import __version__
from embedding_bench.study.cli import add_study_parser

from .api import run_audit, validate_predictions
from .example import write_example_inputs
from .outputs import validate_run_directory
from .protocol import freeze_protocol, is_spline_protocol, load_protocol


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _cmd_init(args: argparse.Namespace) -> int:
    files = write_example_inputs(args.directory)
    _print({"status": "PASS", "files": {key: str(value) for key, value in files.items()}})
    return 0


def _cmd_validate_input(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol)
    result = validate_predictions(
        args.predictions,
        minimum_target_evaluation_donors=int(
            protocol["input"]["minimum_target_evaluation_donors"]
        ),
        weighting=(
            "auto" if is_spline_protocol(protocol) else protocol["input"]["weighting"]
        ),
    )
    _print(result.report)
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    result = freeze_protocol(args.protocol, args.out)
    _print(
        {
            "status": "PASS",
            "output_dir": str(result["output_dir"]),
            "protocol_sha256": result["protocol_sha256"],
        }
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    result = run_audit(
        args.predictions,
        args.protocol,
        args.out,
        protocol_sha256=args.protocol_sha256,
    )
    _print(
        {
            "status": result.status,
            "output_dir": str(result.output_dir),
            "combinations": len(result.decomposition),
        }
    )
    return 0 if result.status == "PASS" else 1


def _cmd_validate_run(args: argparse.Namespace) -> int:
    result = validate_run_directory(args.run_directory)
    _print(result)
    return 0 if result["status"] == "PASS" else 1


def _cmd_example(args: argparse.Namespace) -> int:
    destination = Path(args.out).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="embedding_bench_example_") as temporary:
        inputs = write_example_inputs(Path(temporary) / "inputs")
        result = run_audit(inputs["predictions"], inputs["protocol"], destination)
    _print(
        {
            "status": result.status,
            "output_dir": str(result.output_dir),
            "combinations": len(result.decomposition),
        }
    )
    return 0


def add_audit_parser(subparsers: argparse._SubParsersAction) -> None:
    audit = subparsers.add_parser(
        "audit", help="run the public donor-aware confidence reliability audit"
    )
    protocol_help = "protocol YAML; the packaged default (2.0.0) when omitted"
    commands = audit.add_subparsers(dest="audit_command", required=True)

    initialize = commands.add_parser("init", help="write minimal input templates")
    initialize.add_argument("directory")
    initialize.set_defaults(func=_cmd_init)

    validate_input = commands.add_parser(
        "validate-input", help="validate a CSV/Parquet prediction table"
    )
    validate_input.add_argument("--predictions", required=True)
    validate_input.add_argument("--protocol", help=protocol_help)
    validate_input.set_defaults(func=_cmd_validate_input)

    freeze = commands.add_parser(
        "freeze-protocol", help="resolve and hash a versioned audit protocol"
    )
    freeze.add_argument("--protocol", help=protocol_help)
    freeze.add_argument("--out", required=True)
    freeze.set_defaults(func=_cmd_freeze)

    run = commands.add_parser("run", help="execute a complete reliability audit")
    run.add_argument("--predictions", required=True)
    run.add_argument("--protocol", help=protocol_help)
    run.add_argument("--protocol-sha256")
    run.add_argument("--out", required=True)
    run.set_defaults(func=_cmd_run)

    validate_run = commands.add_parser(
        "validate-run", help="validate output schemas and checksums"
    )
    validate_run.add_argument("run_directory")
    validate_run.set_defaults(func=_cmd_validate_run)

    example = commands.add_parser(
        "example", help="run the packaged synthetic example"
    )
    example.add_argument("--out", required=True)
    example.set_defaults(func=_cmd_example)


def build_parser() -> argparse.ArgumentParser:
    """Build the standalone public command-line parser."""
    parser = argparse.ArgumentParser(
        prog="embedding-bench",
        description="Donor-aware cross-domain confidence reliability audits.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"embedding-bench {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_audit_parser(subparsers)
    add_study_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the standalone public command line."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 2
