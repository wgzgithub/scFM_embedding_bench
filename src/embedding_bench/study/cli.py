"""Command-line interface for reusable multi-method studies."""

from __future__ import annotations

import argparse
import json

from .runner import (
    add_method,
    initialize_study,
    list_methods,
    remove_method,
    render_run,
    run_study,
    validate_study,
    validate_study_run,
)


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _init(args: argparse.Namespace) -> int:
    root = initialize_study(
        args.directory, project_id=args.project_id, title=args.title
    )
    _print({"status": "PASS", "study": str(root)})
    return 0


def _add(args: argparse.Namespace) -> int:
    path = add_method(
        args.study,
        method_id=args.method_id,
        predictions=args.predictions,
        display_name=args.display_name,
        kind=args.kind,
        color=args.color,
    )
    _print({"status": "PASS", "method_id": args.method_id, "manifest": str(path)})
    return 0


def _remove(args: argparse.Namespace) -> int:
    manifest = remove_method(args.study, args.method_id)
    _print(
        {
            "status": "PASS",
            "method_id": args.method_id,
            "active": False,
            "manifest_retained": str(manifest),
        }
    )
    return 0


def _list(args: argparse.Namespace) -> int:
    methods = list_methods(args.study)
    _print({"status": "PASS", "method_count": len(methods), "methods": methods})
    return 0


def _validate(args: argparse.Namespace) -> int:
    _print(validate_study(args.study))
    return 0


def _run(args: argparse.Namespace) -> int:
    run = run_study(args.study, render_figures=not args.skip_figures)
    _print(
        {
            "status": "PASS",
            "run_directory": str(run),
            "figures_rendered": not args.skip_figures,
        }
    )
    return 0


def _render(args: argparse.Namespace) -> int:
    output = render_run(args.run_directory, args.out)
    _print({"status": "PASS", "figure_directory": str(output)})
    return 0


def _validate_run(args: argparse.Namespace) -> int:
    result = validate_study_run(args.run_directory)
    _print(result)
    return 0 if result["status"] == "PASS" else 1


def add_study_parser(subparsers: argparse._SubParsersAction) -> None:
    study = subparsers.add_parser(
        "study",
        help="register methods and run a reusable multi-method academic study",
    )
    commands = study.add_subparsers(dest="study_command", required=True)

    initialize = commands.add_parser("init", help="create a clean study directory")
    initialize.add_argument("directory")
    initialize.add_argument("--project-id", required=True)
    initialize.add_argument("--title")
    initialize.set_defaults(func=_init)

    add = commands.add_parser(
        "add-method", help="register one scFM or baseline prediction table"
    )
    add.add_argument("study")
    add.add_argument("--method-id", required=True)
    add.add_argument("--display-name")
    add.add_argument("--kind", choices=["scfm", "baseline", "other"], default="scfm")
    add.add_argument("--predictions", required=True)
    add.add_argument("--color")
    add.set_defaults(func=_add)

    remove = commands.add_parser(
        "remove-method",
        help="remove a method from the active registry without deleting its manifest",
    )
    remove.add_argument("study")
    remove.add_argument("--method-id", required=True)
    remove.set_defaults(func=_remove)

    listing = commands.add_parser("list-methods", help="show the ordered method registry")
    listing.add_argument("study")
    listing.set_defaults(func=_list)

    validate = commands.add_parser(
        "validate", help="validate manifests, inputs and the complete pair matrix"
    )
    validate.add_argument("study")
    validate.set_defaults(func=_validate)

    run = commands.add_parser(
        "run", help="validate, analyze, summarize and render one immutable run"
    )
    run.add_argument("study")
    run.add_argument(
        "--skip-figures",
        action="store_true",
        help="write scientific tables without rendering figures",
    )
    run.set_defaults(func=_run)

    render = commands.add_parser(
        "render", help="render a new figure directory from a frozen study run"
    )
    render.add_argument("run_directory")
    render.add_argument("--out", required=True)
    render.set_defaults(func=_render)

    validate_run = commands.add_parser(
        "validate-run", help="verify every checksum in a study run"
    )
    validate_run.add_argument("run_directory")
    validate_run.set_defaults(func=_validate_run)
