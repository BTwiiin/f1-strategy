"""Scoring side (M5: targets and stint outcomes; D17): targets, stint outcomes, coverage,
and L11 (forecast code cannot read scoring data)."""

import ast
import copy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from test_canonical import DEV, RACE, _build, load_references, rich_api
from test_dev_data import DB, DB_DIR, _has_m3

from f1_strategy.data import quality, sql
from f1_strategy.data.access import Access
from f1_strategy.forecast import origins, scoring
from f1_strategy.forecast.information import AsOf

FORECAST_DIR = Path(origins.__file__).parent
# Modules allowed to read retrospective data. Every other forecast module is checked.
SCORING_SIDE = {"scoring.py"}
FORBIDDEN_MODULES = (
    "f1_strategy.forecast.scoring",
    "f1_strategy.analysis",
    "f1_strategy.data.quality",
)
FORBIDDEN_NAMES = (
    "laps_final", "stint_ends", "origin_frame", "forecast_outcomes", "forecast_targets",
    "result_status", "session_result", "eda_",
)  # fmt: skip


@pytest.fixture
def references(tmp_path):
    csv = tmp_path / "events.csv"
    csv.write_text(
        "season,meeting_key,meeting_name,event_rules,race_laps,hard,medium,soft,source\n"
        "2024,1,Test Grand Prix,,20,C1,C2,C3,https://example.test/nomination\n"
    )
    return load_references(csv)


def _race(tmp_path, references, flags=None, name="full", dry=False):
    """The synthetic race; ``flags`` maps driver -> (dnf, dns, dsq) in the results. With
    ``dry``, driver 3's intermediates become HARD, so the race counts as dry."""
    api = copy.deepcopy(rich_api())
    if dry:
        for stint in api[("stints", (("session_key", RACE),))]:
            if stint["compound"] == "INTERMEDIATE":
                stint["compound"] = "HARD"
    if flags is not None:
        for row in api[("session_result", (("session_key", RACE),))]:
            row.update(dict(zip(("dnf", "dns", "dsq"), flags[row["driver_number"]], strict=True)))
    return Access("dev", _build(tmp_path, api, references, name), dev_seasons=DEV)


# --- synthetic race -------------------------------------------------------------------------


def test_targets_use_the_final_classification(tmp_path, references):
    """Driver 1's stint 2 starts on lap 7: laps 11-12 neutralised, lap 14 deleted at 1400 (after
    t0, so a target under the final classification only), lap 15 double yellow, 17-18 status
    unknown, 19-20 wet. Clean targets: laps 8, 9, 10, 13, 16."""
    acc = _race(tmp_path, references)
    try:
        t = scoring.targets(acc, 15)
        got = [
            (int(j), int(n))
            for d, j, n in zip(t["driver_number"], t["stint_lap"], t["lap_number"], strict=True)
            if d == 1
        ]
        assert got == [(2, 8), (3, 9), (4, 10), (7, 13), (10, 16)]
    finally:
        acc.close()


def test_end_types_come_from_the_results(tmp_path, references):
    flags = {1: (False, False, False), 2: (True, False, False), 3: (False, False, False)}
    acc = _race(tmp_path, references, flags)
    try:
        o = scoring.outcomes(acc)
        assert dict(zip(o["driver_number"], o["end_type"], strict=True)) == {
            1: "race_end",
            2: "retired",
        }
    finally:
        acc.close()


def test_missing_result_status_is_never_a_chequered_flag(tmp_path, references):
    """In a race that is not dry, missing dnf/dns/dsq flags never make a chequered flag."""
    acc = _race(tmp_path, references)
    try:
        assert set(scoring.outcomes(acc)["end_type"]) == {"retired"}
    finally:
        acc.close()


def test_dry_race_without_result_status_fails_loudly(tmp_path, references):
    """A dry race lacking DNF/DNS/DSQ flags fails data check 14 and scoring refuses it; with
    the flags the check passes and finishers end at the chequered flag."""
    acc = _race(tmp_path, references, dry=True, name="no_flags")
    try:
        assert acc.con.sql("SELECT dry FROM race_eligibility").fetchall() == [(True,)]
        db = Path(
            acc.con.sql("SELECT path FROM duckdb_databases() WHERE NOT internal").fetchall()[0][0]
        )
        assert (
            quality.checks(db)["dry-race driver without result status (DNF, DNS and DSQ flags)"]
            == 3
        )
        with pytest.raises(ValueError, match="lack DNF/DNS/DSQ"):
            scoring.outcomes(acc)
    finally:
        acc.close()
    flags = {d: (False, False, False) for d in (1, 2, 3)}
    acc = _race(tmp_path, references, flags, name="flags", dry=True)
    try:
        db = Path(
            acc.con.sql("SELECT path FROM duckdb_databases() WHERE NOT internal").fetchall()[0][0]
        )
        assert (
            quality.checks(db)["dry-race driver without result status (DNF, DNS and DSQ flags)"]
            == 0
        )
        assert set(scoring.outcomes(acc)["end_type"]) == {"race_end"}
    finally:
        acc.close()


def test_every_target_row_carries_its_stint_end_type(tmp_path, references):
    flags = {1: (False, False, False), 2: (True, False, False), 3: (False, False, False)}
    acc = _race(tmp_path, references, flags)
    try:
        o, t = scoring.outcomes(acc), scoring.targets(acc, 15)
        end = {
            tuple(k): e for *k, e in zip(*(o[c] for c in scoring.KEY), o["end_type"], strict=True)
        }
        assert all(
            end[tuple(k)] == e
            for *k, e in zip(*(t[c] for c in scoring.KEY), t["end_type"], strict=True)
        )
    finally:
        acc.close()


def test_coverage_definitions():
    key = {"session_key": [1, 1, 1], "driver_number": [1, 2, 3], "stint_number": [2, 2, 2]}
    outcome = {k: np.array(v) for k, v in key.items()} | {"stint_len": np.array([15, 4, 1])}
    target = {
        "session_key": np.array([1, 1, 1]),
        "driver_number": np.array([1, 1, 2]),
        "stint_number": np.array([2, 2, 2]),
        "stint_lap": np.array([5, 9, 3]),
    }
    c = scoring.coverage(outcome, target, [5, 10])
    assert c["reached_5"].tolist() == [True, False, False]
    assert c["target_at_5"].tolist() == [True, False, False]
    assert c["coverage_5"].tolist() == [True, True, False]
    assert c["coverage_10"].tolist() == [True, True, False]
    assert c["target_at_10"].tolist() == [False, False, False]


# --- L11: forecast code cannot import or query scoring data ----------------------------------


def _violations(source: str) -> list[str]:
    """Imports of scoring or analysis modules, any ``.con`` access, and string constants
    naming retrospective tables, in a module's source (docstrings ignored)."""
    tree = ast.parse(source)
    docstrings = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Module | ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef)
        and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)
    }  # fmt: skip
    found = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            found += [a.name for a in n.names if a.name.startswith(FORBIDDEN_MODULES)]
        elif isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            names = [f"{mod}.{a.name}" for a in n.names]
            found += [x for x in (mod, *names) if x.startswith(FORBIDDEN_MODULES)]
        elif isinstance(n, ast.Attribute) and n.attr == "con":
            found.append(".con")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings:
            found += [f for f in FORBIDDEN_NAMES if f in n.value]
    return found


def test_l11_checker_detects_violations():
    bad = (
        "from f1_strategy.forecast import scoring\n"
        "import f1_strategy.analysis.load\n"
        "def f(acc):\n    return acc.con.sql('SELECT * FROM laps_final')\n"
    )
    assert set(_violations(bad)) >= {
        "f1_strategy.forecast.scoring",
        "f1_strategy.analysis.load",
        ".con",
        "laps_final",
    }
    assert _violations('"""Docstrings may mention laps_final and scoring."""\nx = 1\n') == []


def test_l11_forecast_modules_cannot_import_or_query_scoring_data():
    modules = sorted(p for p in FORECAST_DIR.glob("*.py") if p.name not in SCORING_SIDE)
    assert {p.name for p in modules} >= {"information.py", "origins.py"}
    bad = {p.name: v for p in modules if (v := _violations(p.read_text()))}
    assert bad == {}


@pytest.mark.parametrize("table", ["laps_final", "stint_ends", "origin_frame", "result_status"])
def test_l11_asof_cannot_read_scoring_tables(tmp_path, references, table):
    acc = _race(tmp_path, references)
    try:
        scoring.prepare(acc)  # the tables exist on this connection, AsOf still refuses them
        with pytest.raises(ValueError, match="unknown table"):
            AsOf(acc).as_of(table, datetime.now(UTC))
    finally:
        acc.close()


# --- development database ---------------------------------------------------------------------

dev = pytest.mark.skipif(not _has_m3(), reason="development database with M3 tables not built")


@pytest.mark.data
@dev
def test_coverage_matches_m3_origin_by_origin():
    """Per eligible origin in dry races and horizon: reached_h, target_at_h and coverage_h
    equal the M3 coverage report's definitions on its own origins table."""
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        frame = scoring.origin_frame(acc)
        table = origins.origin_table(AsOf(acc), frame)
        o, t = scoring.outcomes(acc), scoring.targets(acc, 15)
    finally:
        acc.close()
    horizons = [5, 10, 15]
    cov = scoring.coverage(o, t, horizons)
    eligible = {
        tuple(k)
        for *k, e in zip(*(table[c] for c in scoring.KEY), table["eligible"], strict=True)
        if e
    }
    ours = {}
    for i, k in enumerate(zip(*(o[c] for c in scoring.KEY), strict=True)):
        if k in eligible and o["dry"][i]:
            ours[k] = tuple(
                bool(cov[f"{m}_{h}"][i])
                for h in horizons
                for m in ("reached", "target_at", "coverage")
            )
    con = quality._connect(DB)
    try:
        sql.run(con, "report_setup")
        m3 = {
            (sk, d, k): tuple(
                v
                for h in horizons
                for v in (n >= h, h in targets, bool(targets) and min(targets) <= h)
            )
            for sk, d, k, n, targets in con.sql(
                "SELECT session_key, driver_number, stint_number, coalesce(stint_len, 0), targets "
                "FROM origins WHERE eligible"
            ).fetchall()
        }
    finally:
        con.close()
    # Restart-lap erratum (data_quality.md): 9496/77 from lap 7 is no longer eligible;
    # tyre-passage erratum: 60 eligible dry origins were pit passages on the same set, and
    # 9496/77's later stints are numbered 2 (lap 7) and 3 (lap 23).
    assert len(ours) == 1243 and (9496, 77, 2) not in ours and (9496, 77, 3) in ours
    assert {k: m3[k] for k in ours} == ours


@pytest.mark.data
@dev
def test_outcomes_cover_every_origin_and_all_end_types():
    acc = Access("dev", DB_DIR, dev_seasons=DEV)
    try:
        frame, o, t = scoring.origin_frame(acc), scoring.outcomes(acc), scoring.targets(acc, 15)
    finally:
        acc.close()
    keys = lambda d: list(zip(*(d[c] for c in scoring.KEY), strict=True))  # noqa: E731
    assert keys(o) == keys(frame)
    assert set(o["end_type"]) == set(scoring.END_TYPES)
    end = dict(zip(keys(o), o["end_type"], strict=True))
    assert all(end[k] == e for k, e in zip(keys(t), t["end_type"], strict=True))
