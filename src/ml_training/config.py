import pathlib as pl
import yaml
import os

ENV_VAR_ML_HOMELAB_ROOT = pl.Path(os.environ["ML_HOMELAB_ROOT"])
ENV_VAR_OUTPUT_SUFFIX = os.environ["OUTPUT_SUFFIX"]

ENV_VAR_CONFIG_PATH = os.environ.get("CONFIG_PATH")

CONFIG = {}
if ENV_VAR_CONFIG_PATH and pl.Path(ENV_VAR_CONFIG_PATH).exists():
    with open(ENV_VAR_CONFIG_PATH) as f:
        loaded = yaml.safe_load(f)
    # Empty / null documents mean no overrides (same as a missing file).
    CONFIG = {} if loaded is None else loaded

_paths = CONFIG.get("paths") or {}


def _resolve_dir(var_name: str, config_key: str) -> pl.Path:
    if not (_paths.get(config_key) or os.environ.get(var_name)):
        raise RuntimeError(
            f"{var_name} must be set in CONFIG_PATH or "
            f"as an environment variable."
        )
    return pl.Path(
        _paths.get(config_key)
        or (ENV_VAR_ML_HOMELAB_ROOT / os.environ.get(var_name, ""))
    )


CLEAN_DATA_DIR = _resolve_dir("CLEAN_DATA_DIR", "clean_data")
MODEL_DIR = _resolve_dir("MODEL_DIR", "models")
LOGS_DIR = _resolve_dir("LOGS_DIR", "data_logs")
