"""The M5 runner's change guard (baseline_run._changed_since): the B2 + race additions and the
M6 specification may differ from stage a's commit; anything an M5 stage reads may not."""

import pytest

from f1_strategy import baseline_run

OLD = {
    "config/model.toml": "[b2]\nx = 1\n[gam]\nk = 1\n[race_update_check]\nn = 1\n",
    "config/evaluation.toml": "[metrics]\nh = [5, 10]\n[d9]\nfloor = 0.01\n",
}


def _changed(tmp_path, monkeypatch, new: dict[str, str], diff: list[str]) -> list[str]:
    (tmp_path / "config").mkdir()
    for path, text in {**OLD, **new}.items():
        (tmp_path / path).write_text(text)

    def git(*args):
        if args[0] == "diff":
            return "\n".join(diff)
        return OLD[args[1].split(":", 1)[1]]

    monkeypatch.setattr(baseline_run, "REPO", tmp_path)
    monkeypatch.setattr(baseline_run, "_git", git)
    return baseline_run._changed_since("base")


def test_m6_sections_and_lock_file_are_allowed(tmp_path, monkeypatch):
    new = {
        "config/model.toml": OLD["config/model.toml"] + "[gbm_check]\nseeds = 10\n",
        "config/evaluation.toml": OLD["config/evaluation.toml"].replace("0.01", "0.02")
        + "[conformal]\nscore = 'abs'\n",
    }
    diff = [*new, "config/m6_locks.toml"]
    assert _changed(tmp_path, monkeypatch, new, diff) == []


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        ("config/model.toml", "[b2]\nx = 1", "[b2]\nx = 2"),
        ("config/evaluation.toml", "h = [5, 10]", "h = [5]"),
    ],
)
def test_m5_sections_are_still_guarded(tmp_path, monkeypatch, path, old, new):
    text = {path: OLD[path].replace(old, new)}
    assert _changed(tmp_path, monkeypatch, text, [path]) == [path]


def test_m5_code_is_still_guarded(tmp_path, monkeypatch):
    diff = ["src/f1_strategy/data/sql/stints_clean.sql", "src/f1_strategy/forecast/b2race.py"]
    assert _changed(tmp_path, monkeypatch, {}, diff) == [diff[0]]
