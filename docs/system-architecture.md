# System Architecture (`fbmcp-suite` Integration)

`fbmcp-ml` is the optional Layer 3 classical machine learning service in the 17-repository `fbmcp-suite`. It has no direct database connection, no direct user authentication against Keycloak/`fbmcp-a`, and no public network exposure.

## Position in `fbmcp-suite`

```text
[daph (Angular SPA)]         [fbmcp-query / fbmcp-assist]
         |                                  |
         |  User JWT (via fbmcp-a)          |  Exchanged JWT (via fbmcp-a)
         v                                  v
  +----------------------------------------------------+
  |  fbmcp-c (Control Plane & Operator API, port 5080) |
  |   - Operator gateway: /api/v1/ml/* (MlEndpoints)   |
  |   - Internal consumer: HomeService (/v1/matching)  |
  |   - Client: MlClient (Ml__BaseUrl)                 |
  +----------------------------------------------------+
                         |
                         |  Internal `app` network
                         |  TLS with the certificate of fbmcp-c
                         v
  +----------------------------------------------------+
  |  fbmcp-ml-entry (Caddy, port 5250)                 |
  |   - Lets only the certificate of fbmcp-c pass      |
  +----------------------------------------------------+
                         |
                         |  Shared container network, 127.0.0.1:5251
                         v
  +----------------------------------------------------+
  |  fbmcp-ml (Classical ML Engine, port 5251)         |
  |   - Read-only rootfs, tmpfs /tmp (128m)            |
  |   - Volume: ml_data -> /app/data (/app/data/models)|
  +----------------------------------------------------+
```

## Network and Container Isolation

In `fbmcp-docker/docker-compose.yml`:

- **Network**: `fbmcp-ml` is attached exclusively to the internal `app` network (`networks: [app]`). It is not attached to `edge` (Caddy reverse proxy) and not attached to `data` (PostgreSQL databases). No host port is published. `fbmcp-ml-entry` answers on that network with TLS 1.3 and shares the network namespace of `fbmcp-ml`, which itself listens on `127.0.0.1` only.
- **Hardening**: Runs under the compose `*hardened` template with `read_only: true`, a `128m` `tmpfs` mount at `/tmp`, `mem_limit` defaulting to `1g` (`FBMCP_ML_MEMORY`), and `cpus` defaulting to `1.0` (`FBMCP_ML_CPUS`). Inside the container, the process runs as the non-root `fbmcp` user.
- **Persistent storage**: The named Docker volume `ml_data` is mounted at `/app/data`, with `FBMCP_ML_MODELS_DIR=/app/data/models`. Trained supervised risk models persist across container restarts in this volume.
- **Health check**: Compose polls `http://127.0.0.1:5251/healthz` every 10 seconds (5s timeout, 10 retries).

## Exclusive Caller: `fbmcp-c`

Only `fbmcp-c` communicates with `fbmcp-ml`. In `fbmcp-c`, `MlClient` (`Fbmcp.Api.Core/Ml/MlClient.cs`) reads `MlOptions`:

| `fbmcp-c` Setting | `fbmcp-docker` Variable | `fbmcp-ml` Counterpart | Purpose |
| --- | --- | --- | --- |
| `Ml__BaseUrl` | `FBMCP_ML_BASE_URL` (default `https://fbmcp-ml:5250`) | The port of `fbmcp-ml-entry` | Internal base URL; leaving it empty disables ML in `fbmcp-c` |
| `Ml__TimeoutSeconds` | (option default, minimum 5s) | — | Per-request HTTP timeout enforced by `MlClient` |

`fbmcp-c` calls `fbmcp-ml` in two ways:

1. **Operator API Gateway (`/api/v1/ml/*`)**: `Fbmcp.Api/Operator/MlEndpoints.cs` proxies requests from authenticated callers (`daph`, `fbmcp-query`, and `fbmcp-assist` via `fbmcp-query`) to `fbmcp-ml`, enforcing `fbmcp-a` JWT authentication and RBAC policies before forwarding:

   | `fbmcp-c` Route | `fbmcp-ml` Route | Required Policy | Audit Log |
   | --- | --- | --- | --- |
   | `GET /api/v1/ml/status` | `GET /healthz` | `Viewer` | No |
   | `POST /api/v1/ml/anomaly/detect` | `POST /v1/anomaly/detect` | `Viewer` | No |
   | `POST /api/v1/ml/attribution/explain` | `POST /v1/attribution/explain` | `Viewer` | No |
   | `POST /api/v1/ml/forecast/predict` | `POST /v1/forecast/predict` | `Viewer` | No |
   | `POST /api/v1/ml/forecast/pace` | `POST /v1/forecast/pace` | `Viewer` | No |
   | `POST /api/v1/ml/precursors/mine` | `POST /v1/precursors/mine` | `Viewer` | No |
   | `POST /api/v1/ml/patterns/cluster` | `POST /v1/patterns/cluster` | `Viewer` | No |
   | `GET /api/v1/ml/models` | `GET /v1/models` | `Viewer` | No |
   | `GET /api/v1/ml/models/{modelId}` | `GET /v1/models/{modelId}` | `Viewer` | No |
   | `POST /api/v1/ml/models` | `POST /v1/models` | `Operator` | `ml.model.trained` |
   | `POST /api/v1/ml/models/{modelId}/score` | `POST /v1/models/{modelId}/score` | `Viewer` | No |
   | `POST /api/v1/ml/models/{modelId}/drift` | `POST /v1/models/{modelId}/drift` | `Viewer` | No |
   | `DELETE /api/v1/ml/models/{modelId}` | `DELETE /v1/models/{modelId}` | `Operator` | `ml.model.deleted` |

2. **Internal Control-Plane Consumers**:
   - **Record matching (`HomeService`)**: `fbmcp-c` (`Fbmcp.Api.Core/Homes/HomeService.cs` and `HomeMatch.cs`) calls `POST /v1/matching/link` directly to match real-estate listings into canonical homes and persists the learned `MatchModel` JSON in PostgreSQL (`jsonb`) so subsequent runs can reuse the same weights.
   - **Log pattern clustering fallback**: When `fbmcp-ml` is not configured, `fbmcp-c` falls back to its in-process `DrainClusterer` (`Fbmcp.Api.Core/Search/DrainClusterer.cs`) for search log clustering.

## Downstream Surfaces

Users and AI agents do not reach `fbmcp-ml` directly:

- **`daph`** (Angular portal) calls `fbmcp-c`'s `/api/v1/ml/*` endpoints with the user's Keycloak token.
- **`fbmcp-query`** (read-only MCP server) and **`fbmcp-assist`** (AI assistant calling `fbmcp-query`) access ML-backed analytics through `fbmcp-c`'s operator API using tokens exchanged through `fbmcp-a`.

Routing all traffic through `fbmcp-c` keeps `fbmcp-a` authentication, role-based access control, portal audit logging, and aggregates-only data boundaries centralized in the control plane while `fbmcp-ml` remains domain-agnostic.

## Optionality and Failure Behavior

`fbmcp-ml` is optional in `fbmcp-suite`. `MlClient` catches network and timeout errors and translates them into structured HTTP results without throwing:

- **Unconfigured (`Ml__BaseUrl` empty)**: `GET /api/v1/ml/status` returns `{ configured: false, reachable: false, version: null }`, and ML proxy calls return HTTP `503 Service Unavailable`.
- **Unreachable / DNS / connection error**: `MlClient` returns HTTP `502 Bad Gateway` (`"The ML engine could not be reached."`).
- **Request timeout**: `MlClient` returns HTTP `504 Gateway Timeout` (`"The ML engine timed out."`).
- **Upstream HTTP error**: `MlClient` forwards the status code and `detail` message returned by `fbmcp-ml` (such as `401`, `404`, `413`, or `422`).
- **Health check timeout**: `GetStatusAsync` uses a 5-second timeout against `GET /healthz` and reports `reachable: false` if `fbmcp-ml` does not respond with HTTP 2xx.
