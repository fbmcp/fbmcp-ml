# Documentation Index

Map of all documentation files in `fbmcp-ml`.

## Top-Level

- [README.md](./README.md) — Starter overview of `fbmcp-ml`, prerequisites, and local install, run, test, lint, and Docker commands.
- [AGENTS.md](./AGENTS.md) — Mandatory rules for agents modifying code or documentation in this repository, including style rules, repository layout, and verification commands.

## Architecture

- [docs/architecture.md](./docs/architecture.md) — Internal FastAPI architecture, configuration, authentication dependency, request validation, filesystem model registry, concurrency model, error handling, and releases.
- [docs/system-architecture.md](./docs/system-architecture.md) — Role of `fbmcp-ml` within `fbmcp-suite`, network isolation on the internal `app` network, `fbmcp-c` gateway integration, and failure handling.

## Features

- [docs/features/anomaly-detection.md](./docs/features/anomaly-detection.md) — Univariate (STL+MAD, EWMA) and multivariate (Isolation Forest) seasonality-aware anomaly detection (`POST /v1/anomaly/detect`).
- [docs/features/dimension-attribution.md](./docs/features/dimension-attribution.md) — Single and multi-dimension delta-share and lift attribution between baseline and current periods (`POST /v1/attribution/explain`).
- [docs/features/risk-scoring-and-models.md](./docs/features/risk-scoring-and-models.md) — Supervised binary risk model training, versioned storage, entity scoring with marginal feature impacts, and feature drift checks (`/v1/models*`).
- [docs/features/precursor-mining.md](./docs/features/precursor-mining.md) — Historical 1-step and 2-step precursor sequence mining and live entity early-warning scoring (`POST /v1/precursors/mine`).
- [docs/features/forecasting-and-pace.md](./docs/features/forecasting-and-pace.md) — Univariate time-series forecasting (ETS, Theta, Linear) and historical completion-curve pace projection (`POST /v1/forecast/predict`, `POST /v1/forecast/pace`).
- [docs/features/record-matching.md](./docs/features/record-matching.md) — Fellegi-Sunter EM probabilistic record linkage with blocking, rare-value weighting, twin guards, and conflict-aware grouping (`POST /v1/matching/link`).
- [docs/features/log-pattern-clustering.md](./docs/features/log-pattern-clustering.md) — CPU-only Drain-style log template extraction, baseline lift comparison, and 12-bucket sparklines (`POST /v1/patterns/cluster`).
