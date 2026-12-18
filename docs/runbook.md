# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Notes from running Milestone 1 (Windows + Docker Desktop)

- **`make` is not available in PowerShell** — use `.\scripts\run.ps1 -Task <name>` (`up`, `seed-data`, `build-features`, ...).
- **Changing `.env` requires recreating the containers.** Compose reads `.env` only when a container is created; after editing it run `.\scripts\run.ps1 -Task up` (or `docker compose up -d`). Symptom of forgetting: `seed_data.py` reports "no Cloudflare R2 credentials configured" although `.env` is filled in.
- **`R2_PREFIX` must be `course-2026`** (not `course-2026/archive`). The manifest lives under `course-2026/archives/`; the downloader finds it by listing the prefix. A wrong prefix gives `No SHA-256 manifest found`.
- **Low memory on the Docker VM makes everything flaky.** The Docker VM here has ~3.8 GB shared by MLflow (~1.5 GB), MinIO, Grafana, Spark, ... When a Spark JVM is alive next to Feast's multi-threaded S3/Redis I/O, symptoms were `Temporary failure in name resolution` for `minio`/`redis`, `docker exec` sessions dropping silently (exit code 0 but no output) and `500 Internal Server Error` from the Docker API. `src/01_build_features.py` therefore runs the Spark stage in a child process and starts Feast only after the JVM has exited. If you still see this, give Docker more memory (`%UserProfile%\.wslconfig` -> `[wsl2] memory=6GB`, then `wsl --shutdown`) or stop services you do not need yet (e.g. `grafana prometheus pushgateway` until Milestone 4).
- **Re-materialize without recomputing Spark:** `docker compose exec -T spark-jupyter python src/01_build_features.py --feast-only` (apply + materialize + verification only); `--spark-only` writes just the offline table.
- **Feast S3 registry** (`s3://feast-offline/registry/registry.db`) needs `FEAST_S3_ENDPOINT_URL` / `AWS_*` in the container; both are set by `docker-compose.yml`. Inspect it with `feast -c feature_repo entities list` and `feature-views list`.
- `run.ps1` does not propagate the exit code of `docker compose exec`, and long Spark runs print progress bars. For a reliable result run detached and read a log:
  `docker compose exec -T -d spark-jupyter sh -c 'python -u src/01_build_features.py > /tmp/build.log 2>&1; echo EXIT_CODE=$? >> /tmp/build.log'`.

<!-- TODO (Student): Add notes on Grafana alert reload steps once Milestone 4 is done. -->
