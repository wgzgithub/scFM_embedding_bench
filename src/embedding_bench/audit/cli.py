"""CLI commands for the public prediction-table audit."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

from embedding_bench import __version__

from .api import run_audit, validate_predictions
from .example import write_example_inputs
from .outputs import validate_run_directory, write_json
from .protocol import freeze_protocol, load_protocol
from embedding_bench.study.cli import add_study_parser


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
            "pairs": len(result.decomposition),
            "positive_pairs": int(
                result.gate.gate_status.eq("MATERIAL_HEADROOM_POSITIVE").sum()
            ),
        }
    )
    return 0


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
            "pairs": len(result.decomposition),
        }
    )
    return 0


def _cmd_compatibility(args: argparse.Namespace) -> int:
    project = Path(args.project_root).expanduser().resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        Path(args.out).expanduser().resolve()
        if args.out
        else project
        / "artifacts"
        / "runs"
        / f"{timestamp}_embedding_bench_v0_1_0_compatibility_check"
    )
    output.mkdir(parents=True, exist_ok=False)
    standardized = (
        project
        / "results"
        / "canonical"
        / "public_audit_compatibility_predictions.parquet"
    )
    if not standardized.is_file():
        payload = {
            "status": "SKIP",
            "reason": "standardized public compatibility prediction table is not exported",
            "model_inference_run": False,
            "canonical_results_modified": False,
        }
    else:
        protocol = project / "src/embedding_bench/audit/protocols/default_v1.yaml"
        result = run_audit(standardized, protocol, output / "audit")
        payload = {
            "status": "PASS",
            "audit_directory": str(result.output_dir),
            "pairs": len(result.decomposition),
            "model_inference_run": False,
            "canonical_results_modified": False,
        }
    write_json(output / "compatibility_validation.json", payload)
    _print({**payload, "output_dir": str(output)})
    return 0


def add_audit_parser(subparsers: argparse._SubParsersAction) -> None:
    audit = subparsers.add_parser(
        "audit", help="run the public donor-aware confidence reliability audit"
    )
    commands = audit.add_subparsers(dest="audit_command", required=True)

    initialize = commands.add_parser("init", help="write minimal input templates")
    initialize.add_argument("directory")
    initialize.set_defaults(func=_cmd_init)

    validate_input = commands.add_parser(
        "validate-input", help="validate a CSV/Parquet prediction table"
    )
    validate_input.add_argument("--predictions", required=True)
    validate_input.add_argument("--protocol", required=True)
    validate_input.set_defaults(func=_cmd_validate_input)

    freeze = commands.add_parser(
        "freeze-protocol", help="resolve and hash a versioned audit protocol"
    )
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--out", required=True)
    freeze.set_defaults(func=_cmd_freeze)

    run = commands.add_parser("run", help="execute a complete reliability audit")
    run.add_argument("--predictions", required=True)
    run.add_argument("--protocol", required=True)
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

    compatibility = commands.add_parser(
        "compatibility-check",
        help="optionally compare with a local standardized canonical export",
    )
    compatibility.add_argument("--project-root", required=True)
    compatibility.add_argument("--out")
    compatibility.set_defaults(func=_cmd_compatibility)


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
