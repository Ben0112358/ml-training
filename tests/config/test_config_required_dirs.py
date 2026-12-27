import importlib
import sys

import pytest

DIR_VARS = {
    "CLEAN_DATA_DIR": "data/clean",
    "MODEL_DIR": "models",
    "LOGS_DIR": "logs/training",
}


def _purge_ml_training() -> None:
    for name in list(sys.modules):
        if name == "ml_training" or name.startswith("ml_training."):
            del sys.modules[name]


def _set_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ML_HOMELAB_ROOT", str(tmp_path))
    monkeypatch.setenv("OUTPUT_SUFFIX", "smoke_suffix")
    monkeypatch.delenv("CONFIG_PATH", raising=False)
    for name, value in DIR_VARS.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("var_name", sorted(DIR_VARS))
def test_unset_dir_variable_raises(monkeypatch, tmp_path, var_name):
    _set_env(monkeypatch, tmp_path)
    monkeypatch.delenv(var_name)
    _purge_ml_training()
    with pytest.raises(RuntimeError, match=var_name):
        importlib.import_module("ml_training.config")


def test_empty_dir_variable_raises(monkeypatch, tmp_path):
    _set_env(monkeypatch, tmp_path)
    monkeypatch.setenv("MODEL_DIR", "")
    _purge_ml_training()
    with pytest.raises(RuntimeError, match="MODEL_DIR"):
        importlib.import_module("ml_training.config")
