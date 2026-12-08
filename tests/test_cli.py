"""Tests for the interactive helpers of the nescafe23 CLI."""

import os
import re

import pytest
from dotenv import dotenv_values

from nescafe23 import cli


class _Answer:
    def __init__(self, value):
        self.value = value

    def ask(self):
        return self.value


@pytest.fixture
def prompts(monkeypatch):
    """Answer the confirm/path prompts of `_set_data_dir` with the values in ``answers``."""
    answers = {}
    monkeypatch.setattr(
        cli.questionary, "confirm", lambda *a, **k: _Answer(answers["confirm"])
    )
    monkeypatch.setattr(
        cli.questionary, "path", lambda *a, **k: _Answer(answers["path"])
    )
    monkeypatch.delenv("NESCAFE23_DATADIR", raising=False)
    return answers


def test_set_data_dir_keeps_other_keys(tmp_path, prompts):
    env = tmp_path / ".env"
    env.write_text(
        'GLIDER_DATA="/glider"\nNESCAFE23_DATADIR="/old/"\nWOA2023_PATH="/woa"\n'
    )
    data = tmp_path / "data"
    data.mkdir()
    prompts.update(confirm=True, path=str(data))

    assert cli._set_data_dir(env) == f"{data}/"
    values = dotenv_values(env)
    assert values == {
        "GLIDER_DATA": "/glider",
        "NESCAFE23_DATADIR": f"{data}/",
        "WOA2023_PATH": "/woa",
    }
    assert os.environ["NESCAFE23_DATADIR"] == f"{data}/"


def test_set_data_dir_creates_env(tmp_path, prompts):
    env = tmp_path / ".env"
    prompts.update(path=str(tmp_path))
    assert cli._set_data_dir(env) == f"{tmp_path}/"
    assert dotenv_values(env) == {"NESCAFE23_DATADIR": f"{tmp_path}/"}


def test_set_data_dir_cancel(tmp_path, prompts):
    env = tmp_path / ".env"
    prompts.update(path=None)
    assert cli._set_data_dir(env) is None
    assert not env.exists()
    assert "NESCAFE23_DATADIR" not in os.environ


def test_set_data_dir_keep_existing(tmp_path, prompts):
    env = tmp_path / ".env"
    env.write_text('NESCAFE23_DATADIR="/old/"\n')
    prompts.update(confirm=False)
    assert cli._set_data_dir(env) is None
    assert dotenv_values(env) == {"NESCAFE23_DATADIR": "/old/"}


# ---------------------------------------------------------------- base products


def test_check_output_exists_skip_existing_reuses_without_asking(tmp_path, monkeypatch):
    out = tmp_path / "out.pkl"
    out.write_text("old")
    monkeypatch.setattr(
        cli.questionary, "confirm", lambda *a, **k: pytest.fail("must not prompt")
    )
    calls = []

    @cli.check_output_exists(out)
    def make():
        calls.append(1)

    assert make(skip_existing=True) is None
    assert calls == []
    make(force_overwrite=True)
    assert calls == [1]


def test_check_output_exists_resolves_the_path_from_the_arguments(tmp_path):
    seen = []

    @cli.check_output_exists(lambda out_dir=None: tmp_path / str(out_dir) / "x.pkl")
    def make(out_dir=None):
        seen.append(out_dir)

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.pkl").write_text("old")
    make(out_dir="a", skip_existing=True)  # exists: skipped
    make(out_dir="b", skip_existing=True)  # absent: runs
    assert seen == ["b"]


def test_products_default_to_the_shared_dataproducts_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("NESCAFE23_DATADIR", str(tmp_path))
    assert cli._products_dir() == tmp_path / "dataproducts"
    assert cli._products_dir(tmp_path / "mine") == tmp_path / "mine"


def test_estimate_peak_locations_reads_t_t_beside_its_output(tmp_path, monkeypatch):
    """With ``out_dir`` set, the shared ``dataproducts/`` copy is never consulted."""
    monkeypatch.setenv("NESCAFE23_DATADIR", str(tmp_path / "shared"))
    (tmp_path / "shared" / "dataproducts").mkdir(parents=True)
    (tmp_path / "shared" / "dataproducts" / "T_t_estimated.pkl").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path / "mine"))):
        cli.estimate_peak_locations(out_dir=tmp_path / "mine", force_overwrite=True)


def test_readers_take_an_explicit_path(tmp_path, monkeypatch):
    import pickle

    from nescafe23 import data

    monkeypatch.setenv("NESCAFE23_DATADIR", str(tmp_path / "unused"))
    peaks = tmp_path / "peaks.pkl"
    peaks.write_bytes(pickle.dumps({"times": {}}))
    t_t = tmp_path / "tt.pkl"
    t_t.write_bytes(pickle.dumps({"dT_t": [0.0]}))
    assert data.open_peak_locations(path=peaks) == {"times": {}}
    assert data.open_T_t(path=t_t) == {"dT_t": [0.0]}
    with pytest.raises(FileNotFoundError, match=r"missing\.pkl"):
        data.open_receptions(t_t_path=tmp_path / "missing.pkl")
