"""Command routing: ``season`` hands its arguments to ``season_run``; ``race`` accepts only a
race of the development database and never opens the holdout database; ``stint`` prints the
tool's JSON and exits with code 2 on a refusal."""

import json
from pathlib import Path

import pytest
from test_dev_data import _has_m3

from f1_strategy import cli, race_report, season_instint, season_run, stint_tool
from f1_strategy.data import access

needs_db = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


def test_season_calls_season_run_with_the_same_arguments(monkeypatch):
    seen = []
    monkeypatch.setattr(season_run, "main", seen.append)
    cli.main(["season", "--season", "2024"])
    cli.main(["season", "--season", "2024", "--out", "x"])
    assert seen == [["--season", "2024"], ["--season", "2024", "--out", "x"]]


def test_race_runs_and_writes_the_report(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(race_report, "run", lambda k: {"key": k})
    monkeypatch.setattr(race_report, "write", lambda rep, out: seen.append((rep, out)))
    cli.main(["race", "--session-key", "9617", "--out", str(tmp_path)])
    assert seen == [({"key": 9617}, Path(tmp_path))]


@needs_db
@pytest.mark.parametrize("key", [9850, 9471])  # a 2025 race key; not a 2024 race
def test_race_refuses_anything_but_a_development_race(monkeypatch, tmp_path, key):
    def sealed(*_):
        raise AssertionError("the holdout database must not be requested")

    monkeypatch.setattr(access, "verify_frozen", sealed)
    with pytest.raises(SystemExit):
        cli.main(["race", "--session-key", str(key), "--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("status, code", [("ok", None), ("refused", 2)])
def test_stint_prints_json_and_exits_2_on_refusal(monkeypatch, capsys, status, code):
    seen = []

    def fake(*args):
        seen.append(args)
        return {"status": status}

    monkeypatch.setattr(stint_tool, "forecast", fake)
    argv = ["stint", "--session-key", "9617", "--driver", "1", "--from-lap", "30",
            "--compound", "MEDIUM", "--laps", "20"]  # fmt: skip
    if code is None:
        cli.main(argv)
    else:
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == code
    assert seen == [(9617, 1, 30, "MEDIUM", 0, 20, None)]
    assert json.loads(capsys.readouterr().out) == {"status": status}


def test_instint_runs_and_writes_the_report(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(season_instint, "run", lambda season: {"season": season})
    monkeypatch.setattr(season_instint, "write", lambda res, out: seen.append((res, out)))
    cli.main(["instint", "--season", "2024", "--out", str(tmp_path)])
    assert seen == [({"season": 2024}, Path(tmp_path))]
