# Agent Instructions

Mandatory rules for any agent reading, modifying, or documenting `fbmcp-ml`.

## Documentation Rules

1. **Code is the sole source of truth.** Every endpoint, schema field, default value, algorithm parameter, environment variable, and error status in documentation must match the current code in `src/fbmcp_ml/`, `pyproject.toml`, and `Dockerfile`. Never rely on assumptions or stale comments.
2. **Document only implemented behavior.** Never write unimplemented items, roadmaps, or placeholders. Do not include terms such as "TODO", "TBD", "FIXME", "planned", "coming soon", or speculative descriptions.
3. **Keep `README.md` flat and starter-friendly.** `README.md` covers what the service does, prerequisites, install/run/test/lint/Docker commands, and links to `index.md`. Put detailed technical content under `docs/`.
4. **Keep `index.md` up to date.** Whenever you add, rename, or remove a documentation file anywhere in the repository, update `index.md` in the same change so every markdown file has a relative link and a one-sentence purpose.
5. **One document per feature.** Each implemented ML capability lives in its own file under `docs/features/<feature>.md`.
6. **Writing style.** Write technical, simple, understandable, grounded prose. State exact file paths, endpoint paths, defaults, and behavior. Avoid marketing language and rhetorical padding (do not use phrases such as "not only ... but also ...", "seamlessly", "leverages", or "empowers").
7. **No documents in code comments.** Never name, link to, or cite a documentation file (`*.md`) in a code comment, docstring, or configuration-file comment. Write the reason in the comment itself. When you edit a comment that names one, remove the reference. Files the program reads or packages at run time are not documentation files.

## Repository Layout

```text
pyproject.toml                 # Package metadata, dependencies, pytest and ruff config
Dockerfile                     # python:3.12-slim runtime image running uvicorn on port 5250
.github/workflows/             # Release pipeline (release.yml) and its tests and package (ci.yml)
src/fbmcp_ml/
  __init__.py                  # Package version (__version__)
  main.py                      # FastAPI app factory (create_app), /healthz, /readyz, router wiring
  config.py                    # Pydantic BaseSettings (FBMCP_ML_* env vars)
  registry/
    store.py                   # Filesystem-backed versioned model registry (ModelRegistry)
  routers/                     # Thin HTTP route handlers enforcing payload limits and calling engines
    anomaly.py
    attribution.py
    forecast.py
    matching.py
    models.py
    patterns.py
    precursors.py
  schemas/                     # Pydantic v2 request/response models and validators
    common.py                  # Shared ResultStatus enum (ok, insufficient_data)
    anomaly.py
    attribution.py
    forecast.py
    matching.py
    models.py
    patterns.py
    precursors.py
  engines/                     # Pure Python/NumPy/SciPy/statsmodels/scikit-learn ML implementations
    anomaly.py
    attribution.py
    forecast.py
    matching.py
    patterns.py
    precursors.py
    risk.py
tests/                         # pytest + FastAPI TestClient suites covering health and all engines
```

## Format and Lint

- Run `scripts/lint.sh --fix` after every change; `scripts/lint.sh` must pass. The release pipeline runs it as the `lint` job, and `.githooks/pre-commit` runs it before a commit in clones where `git config core.hooksPath .githooks` is set.
- The same `scripts/lint.sh` is used in every repository of the suite, with fixed tool versions. It skips vendored and generated files.
- Run `scripts/scan.sh` before a release and after changing packages; it needs Docker and `uv`. It looks for secrets, packages with known weaknesses, and dangerous code. `.github/workflows/security.yml` runs it on pull requests, on `main`, every week and in the release pipeline. An exception (`.gitleaks.toml`, or a `nosemgrep` comment on the line) says why.

## Development Commands

Run from the repository root:

```bash
# Install or update dependencies from uv.lock
uv sync

# Run the test suite
uv run pytest

# Run the linter (line-length 100, target-version py312)
scripts/lint.sh

# Start the development server
uv run uvicorn fbmcp_ml.main:app --host 127.0.0.1 --port 5250
```

## Code Conventions

- Python `>= 3.11` with `ruff` targeting Python 3.12 and line length 100 (`[tool.ruff]` in `pyproject.toml`).
- Keep routers thin: validate payload size caps against `Settings` and delegate computation to `src/fbmcp_ml/engines/`.
- The service does not ask who calls. Keep it on `127.0.0.1`; the server in front of it checks the caller's certificate.
- Return `ResultStatus.INSUFFICIENT_DATA` (HTTP 200) for data-quality or sample-size guards rather than raising 4xx/5xx errors, matching existing engines.
