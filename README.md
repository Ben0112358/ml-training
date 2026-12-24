# ml-training

`ml-training` is the model training stage of the ML pipeline. Its purpose is to take cleaned datasets from `ml-data`, train project-specific ML models, and output ready-to-use model artifacts for serving.  

This submodule forms a self-contained step in the larger ML pipeline:

```
ml-infra → ml-data → ml-training → ml-serving → ml-ui
```

`ml-training` can be run **locally** for development or as part of the **full pipeline** orchestrated via `execute.sh` from https://github.com/Ben0112358/ml-pipeline.

To get an overview of how all sub-repos in the full pipeline are tied together, refer to https://github.com/Ben0112358/ml-meta. Links to all sub-repos can be found therein as well.

---

## Project Structure

```
ml-training/
├── docker-compose.<project_name>.yaml  # Docker Compose file per project (containerized run)
├── Dockerfile.<project_name>           # Dockerfile per project
├── LICENSE
├── poetry.lock
├── pyproject.toml
├── README.md
├── src/
│   └── ml_training/
│       ├── config.py                   # Global configuration (paths, suffixes)
│       ├── board_meeting_protocol/     # Prompt pack for writing and reviewing meeting protocols
│       ├── investing_allocation_optimizer/  # Bootstrap + Optuna portfolio allocation model
│       ├── dummy_project/
│       │   ├── training.py             # Core training logic
│       │   ├── utils/                  # Project-specific helpers (e.g. fake data)
│       │   ├── __main__.py             # Local dev CLI entrypoint
│       │   └── __init__.py
│       └── utils/                      # Shared utils (logging, etc.)
└── tests/                              # Unit tests, laid out like src/ml_training/
```

---

## Prerequisites

- **OS**: Linux or macOS  
- **Docker**: Installed and running  
- **Python**: 3.13 (`>=3.13,<3.14`); use `poetry sync`  
- **Poetry**: For dependency management  

Set the base directory where shared ML assets and configs are stored:

```bash
export ML_HOMELAB_ROOT=/absolute/path/to/ml-homelab
```

Optionally, `CONFIG_PATH` can point to a YAML file whose `paths` section overrides the directory environment variables:

```yaml
paths:
  clean_data: /path/to/clean   # overrides CLEAN_DATA_DIR
  models: /path/to/models      # overrides MODEL_DIR
  data_logs: /path/to/logs     # overrides LOGS_DIR
```

Each key is optional, and a key that is set takes precedence over its environment variable. Paths from the file are used as given, while the environment variables are resolved under `ML_HOMELAB_ROOT`. A missing or empty file means no overrides. The Docker Compose files do not forward `CONFIG_PATH`, so for a containerized run it has to reach the container another way, for example through the optional `${ML_HOMELAB_ROOT}/.terraform_envs` env file they load.

## Containerized run (more control)

`ml-training` can be run for example in the following way. You may add args as you see fit.

```bash
export ML_HOMELAB_ROOT=/path/to/ml_homelab_root
docker-compose -f docker-compose.<project_name>.yaml -p "<project_name>_<mode>" build --no-cache
docker-compose -f docker-compose.<project_name>.yaml -p "<project_name>_<mode>" up
```

For more control, the following can be exported (directory paths are relative to `ML_HOMELAB_ROOT`, which is the only directory mounted into the container):
```bash
export CLEAN_DATA_DIR=data/clean
export MODEL_DIR=models
export LOGS_DIR=logs/training
export OUTPUT_SUFFIX=some_suffix
```

---

## Python run (less control; simplified)

Run `ml-training` locally with sensible defaults:

```bash
export ML_HOMELAB_ROOT=/path/to/ml_homelab_root
poetry run python -m ml_training.<project_name>
```

Or with more control over directories and outputs:

```bash
export ML_HOMELAB_ROOT=/path/to/ml_homelab_root
export CLEAN_DATA_DIR=data/clean
export MODEL_DIR=models
export LOGS_DIR=logs/training
export OUTPUT_SUFFIX=some_suffix

poetry run python -m ml_training.<project_name>
```

**Notes**:
- This mode is a lightweight wrapper around docker-compose.<project_name>.yaml for convenience during development.

---

## Inputs and outputs

Each run reads one input file and writes one model artifact and one log file. All file names are keyed by `OUTPUT_SUFFIX`:

- **Input**: `CLEAN_DATA_DIR/data_<OUTPUT_SUFFIX>.csv` (`.json` for `board_meeting_protocol`)
- **Model artifact**: `MODEL_DIR/model_<OUTPUT_SUFFIX>.pkl`, written with `cloudpickle`
- **Log file**: `LOGS_DIR/log_<OUTPUT_SUFFIX>.log`

The directories must already exist; the training code does not create them. When these variables are not set, the Docker Compose files default to `CLEAN_DATA_DIR=data/clean`, `MODEL_DIR=models`, `LOGS_DIR=logs/training` (all under `ML_HOMELAB_ROOT`) and `OUTPUT_SUFFIX=<project_name>_local`.

Expected input per project:

- `dummy_project`: CSV whose first column is the feature and whose `target` column is the label.
- `investing_allocation_optimizer`: CSV with a `Date` column; every other column holds one asset's per-period returns.
- `board_meeting_protocol`: JSON marker file that must contain `"corpus": "none"`.

---

## Adding a New Project
1. Create a folder under `ml_training/` with your project name:

```
src/ml_training/<new_project>/
```

2. Implement the modules (mirroring `dummy_project`):

- `training.py` → core training logic  
- `utils/` → project-specific helpers (data generators, metrics, etc.)  
- `__main__.py` → optional CLI entrypoint for local dev  
- `__init__.py` → marks the package  

3. Add corresponding `docker-compose.<new_project>.yaml` and `Dockerfile.<new_project>`.

4. Set project-specific configuration in `ml_training/config.py` or via environment variables (`CLEAN_DATA_DIR`, `MODEL_DIR`, `LOGS_DIR`, `OUTPUT_SUFFIX`).  

`src/ml_training/dummy_project` is a very simple project which can be studied to learn how it all ties together.

---

## board_meeting_protocol

Training does not fit weights. `fit()` stores three markdown briefs: a row summary, a writing master, and a reviewing master. The pickled artifact is that prompt pack. `predict()` makes one model call per history row, then one master call. Each row call is one pass over the finished document's own headings, then one sweep for conclusions that apply across headings. Writing returns protocol text. Reviewing returns short copyable feedback text, as a nested list of edits, and does not send an email.

## Testing

Run unit tests with Poetry:

```bash
poetry run pytest tests/
```

## CI

Pull requests and pushes to `main` run lint (`black`, `flake8`), tests (`pytest`), and security checks (Gitleaks, Trivy, CodeQL, Bandit, pip-audit). Trivy, Bandit, and pip-audit **fail the workflow only on HIGH/CRITICAL** findings; fix versions are bumped in `pyproject.toml` when advisories require it. Dependabot opens weekly grouped updates for Python and GitHub Actions.
