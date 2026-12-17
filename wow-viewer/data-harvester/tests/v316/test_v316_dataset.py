"""CLI parser/dispatch tests for ``scripts/v316_dataset.py``.

Closes the real gap named by the 2026-12-13 changeset audit: the CLI had no
unit test, only receipt-level smoke runs. These tests load the script by path
(scripts/ is not a package) and exercise the parser and ``main`` dispatch
without touching an archive or the filesystem.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v316_dataset.py"

EXPECTED_VERBS = {
    "build", "finalize", "verify", "fetch", "correlate", "correlate-query",
    "query", "embed", "replay", "coverage", "dbc", "names", "area-crosswalk",
    "area-resolve", "texture", "minimap", "minimap-real", "control",
    "completeness", "object-masks", "tileset-ids", "pastes", "pastes-merge",
    "minimap-atlas", "pm4-provenance",
}

APPLY_VERBS = (
    "build", "finalize", "correlate", "embed", "replay", "object-masks",
    "tileset-ids", "pastes", "minimap-atlas",
)


@pytest.fixture(scope="module")
def cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("v316_dataset_cli", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    return dict(action.choices)


def _argv_for(verb: str, subparser: argparse.ArgumentParser) -> list[str]:
    """Build a syntactically valid argv from a subparser's required options."""
    argv = [verb]
    for action in subparser._actions:
        if not action.required or not action.option_strings:
            continue
        argv.append(action.option_strings[0])
        if isinstance(action, argparse._StoreTrueAction) or action.nargs == 0:
            continue
        if action.choices:
            argv.append(sorted(action.choices)[0])
        elif action.type is int:
            argv.append("1")
        elif action.type is float:
            argv.append("0.5")
        else:
            argv.append("x")
    return argv


def test_all_verbs_registered_and_dispatched(cli: ModuleType) -> None:
    parser = cli.build_parser()
    choices = _subparsers(parser)
    assert set(choices) == EXPECTED_VERBS
    for verb, subparser in choices.items():
        args = parser.parse_args(_argv_for(verb, subparser))
        assert args.verb == verb
        assert callable(args.func), verb


def test_required_args_enforced(cli: ModuleType) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["build"])
    assert exc.value.code == 2


def test_write_verbs_default_to_dry_run(cli: ModuleType) -> None:
    parser = cli.build_parser()
    choices = _subparsers(parser)
    for verb in APPLY_VERBS:
        args = parser.parse_args(_argv_for(verb, choices[verb]))
        assert args.apply is False, verb


def test_choice_constraints(cli: ModuleType) -> None:
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["embed", "--archive", "a", "--unit", "bogus"])
    with pytest.raises(SystemExit):
        parser.parse_args([
            "texture", "--archive", "a", "--build-id", "b",
            "--png", "p", "--scope", "bogus",
        ])


def test_build_codec_defaults_to_zstd(cli: ModuleType) -> None:
    parser = cli.build_parser()
    base = ["build", "--archive", "a", "--build-id", "b", "--frames", "f"]
    assert parser.parse_args(base).codec == "zstd"
    for codec in ("zstd", "gzip", "none"):
        assert parser.parse_args([*base, "--codec", codec]).codec == codec
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--codec", "bogus"])


def test_minimap_real_required_args(cli: ModuleType) -> None:
    """The verb added in the A12 changeset carries its provenance inputs."""
    subparser = _subparsers(cli.build_parser())["minimap-real"]
    required = {
        option
        for action in subparser._actions
        if action.required
        for option in action.option_strings
    }
    assert {
        "--build-id", "--map", "--tile", "--rgb", "--source-blp",
        "--source-blp-sha", "--out-frames",
    } <= required


def test_main_dispatches_to_selected_handler(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake(args: argparse.Namespace) -> int:
        seen.update(verb=args.verb, archive=args.archive, rev_id=args.rev_id)
        return 7

    monkeypatch.setattr(cli, "_cmd_coverage", fake)
    assert cli.main(["coverage", "--archive", "a", "--rev-id", "r"]) == 7
    assert seen == {"verb": "coverage", "archive": "a", "rev_id": "r"}


def test_main_maps_value_error_to_usage(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(args: argparse.Namespace) -> int:
        raise ValueError("bad archive")

    monkeypatch.setattr(cli, "_cmd_coverage", boom)
    assert cli.main(["coverage", "--archive", "a", "--rev-id", "r"]) == cli.EXIT_USAGE
    assert "error: bad archive" in capsys.readouterr().err


def test_main_maps_not_found_to_failed(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from harvester.v316.addressing import AddressNotFoundError

    def boom(args: argparse.Namespace) -> int:
        raise AddressNotFoundError("no such address")

    monkeypatch.setattr(cli, "_cmd_fetch", boom)
    argv = [
        "fetch", "--archive", "a", "--build-id", "b", "--map", "M",
        "--tile", "0_0", "--kinds", "mcvt",
    ]
    assert cli.main(argv) == cli.EXIT_FAILED
    assert "not found: no such address" in capsys.readouterr().err


def test_main_maps_protocol_error(
    cli: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from harvester.v316.stream import StreamProtocolError

    def boom(args: argparse.Namespace) -> int:
        raise StreamProtocolError("bad frame")

    monkeypatch.setattr(cli, "_cmd_build", boom)
    argv = ["build", "--archive", "a", "--build-id", "b", "--frames", "f"]
    assert cli.main(argv) == cli.EXIT_PROTOCOL
    assert "protocol error: bad frame" in capsys.readouterr().err


def test_parse_chunk(cli: ModuleType) -> None:
    assert cli._parse_chunk(None) is None
    assert cli._parse_chunk("-") is None
    assert cli._parse_chunk("3,5") == 53
    assert cli._parse_chunk("53") == 53
    with pytest.raises(cli.AddressError):
        cli._parse_chunk("16,0")
    with pytest.raises(cli.AddressError):
        cli._parse_chunk("256")
