# 0006 · Scalable multi-page localhost dashboard (`frontend/` + `sendit ui`)

- **Status:** Built (2026-12-27). Scaled read-only backend ops (`overview`, `runs`, `job_detail`, `machines`, min/max downsampled `metrics`, paginated `logs`), 7-route Vite+React+TS+Tailwind dashboard (`frontend/`), `scripts/build_ui.sh`, strictly read-only localhost server (`sendit ui`), CI `frontend` job, and full frontend + Python verification drills implemented.
- **Scope:** A fast, read-only, multi-page localhost web application in `frontend/` served by `sendit ui` — scaling cleanly from 1 smoke test to 500+ experiments, 1,000+ jobs per sweep, and multi-million-point metric/log streams — with manual refresh first and strict `confirm`-mode anti-peeking.
- **Builds on:** [0001](0001_initial_spec.md) (HTTP JSON coordinator & read-only grants), [0002](0002_scientific_rigor.md) (`scores_hidden` & versioned catalog), [0004](0004_fast_environments_and_caching.md) (startup telemetry), and [0005](0005_live_metrics_and_observability.md) (`[metrics]`, live snapshots, and `metrics.jsonl`).

---

## 1. The promise

**Open `http://127.0.0.1:8484`, hit Refresh whenever you want to look, see every running and finished job at a glance, and click straight into any experiment, run, or individual job — whether you have 10 jobs or 10,000.**

Single-page "everything in one table + tiny sidebar" dashboards feel fine on a 6-job toy demo and fall apart once a real research project accumulates 200 experiments, 60-arm hyperparameter sweeps, 50 MB training logs, and 20 custom metrics per job.

Five rules keep the dashboard fast, scalable, and trustworthy:

1. **Dedicated pages with real URLs, not cramped drawers.** Every level of the hierarchy — Workspace Overview & Global Jobs Queue, Experiments Catalog, Experiment Lineage, Run Overview, Arm Comparison, Dedicated Job Page, and Machines/Cost — has its own bookmarkable URL route where browser Back/Forward, deep links, and `Cmd+R` preserve your exact filters and tab.
2. **Manual refresh by default.** Every page loads a clean snapshot on navigation and updates when you click **Refresh** (or press `R`), showing `"Updated 14s ago"`. An optional `Auto: Off · 5s · 15s · 30s` toggle defaults to **Off** so tables, logs, and charts never jump while you're inspecting them.
3. **Summary lists vs. on-demand detail (built to scale).** List pages fetch lightweight paginated summaries (`< 50 KB`), charts render server-downsampled curves (`<= 600` points/series preserving min/max spikes, with raw CSV download on demand), and job logs stream in tail/page chunks rather than dumping 50 MB into the DOM.
4. **Strictly read-only (`Power.READ`).** The UI server enforces a hard read-only operation whitelist and strips `peek=True`. A browser tab can never launch GPUs, spend money, cancel runs, delete data, or unseal `--confirm` scores.
5. **Zero runtime Node.js dependency.** Contributors develop inside `frontend/` (Vite + React + TypeScript); users simply run `uv run sendit ui`, which serves the prebuilt static bundle from Python's stdlib HTTP server.

---

## 2. Multi-page information architecture & routing

```mermaid
flowchart TD
    Home["/ · Main Dashboard<br/>Active runs · Fleet load · Global jobs feed · Alerts"]
    Exps["/experiments · Catalog<br/>Search, tag & status filters (paginated)"]
    Exp["/experiments/:study · Experiment & Versions<br/>@v1 → @v2 timeline · lineage · runs of this study"]
    Run["/runs/:runId · Run Overview<br/>Progress, spend, machines, filtered jobs table"]
    Compare["/runs/:runId/compare · Arm & Metric Comparison<br/>Arm × Seed spread table + multi-series curves"]
    Job["/runs/:runId/jobs/:jobKey · Dedicated Job Page<br/>Metrics · Upstream/Downstream DAG · Artifacts · Logs · Hardware"]
    Fleet["/machines · Fleet & Cost<br/>Active/released nodes · boot/install vs compute · spend breakdown"]

    Home --> Run
    Home --> Job
    Home --> Exps
    Home --> Fleet
    Exps --> Exp --> Run
    Run --> Compare
    Run --> Job
    Compare --> Job
    Job -->|"parent / child stage link"| Job
```

### Route map & scaling contract

| Route | Purpose | Scaling strategy at high volume |
|---|---|---|
| `/` | **Main Dashboard (All Active Work & Global Jobs)** — live fleet utilization, active runs strip, health alerts (`NaN`, `stalled?`, timeouts), and filterable cross-run **All Jobs** table | Fetches active runs + paginated recent jobs (`limit=50`, server-filtered by `status`, `stage`, `study`, `q`). |
| `/experiments` | **Experiments Catalog** — all numbered experiments (`00001_...` to `00500_...`), tags, latest `@vN`, kind (`pilot`/`frozen`), test touches, best result | Server-paginated (`50`/page) with instant debounced search, tag pills, and URL-persisted sort/filter params. |
| `/experiments/:study` | **Experiment Detail & Version Lineage** — `@v1`, `@v2`, ... immutable history, what changed (`code`, `params`, `lock`), hardware provenance warnings, `--from` lineage links, and run history | Paginated runs list; lazy-loads version diff details on expand. |
| `/runs/:runId` | **Run Board** — segmented progress bar, spend/burn/ETA, startup breakdown (`boot · install`), machine cards, and the run's **Jobs Table** | Supports 1,000+ jobs via fast client/server filtering (`?stage=train&status=running&arm=...&q=...`) and pagination (`100`/page). |
| `/runs/:runId/compare` | **Arm × Seed Comparison & Curves** — per-arm summary + every individual seed's score (never hiding spread!), `[metrics]` group tabs, multi-arm overlay charts, and confirm lock banner | Requests only selected metric group; server downsamples curves to `<= 600` min/max-preserving points per series. |
| `/runs/:runId/jobs/:jobKey` | **Dedicated Full-Page Job Inspector** — everything about one job in 4 clean sub-tabs: `Overview & Curves`, `Artifacts`, `Logs & Events`, `Hardware & DAG` | Fetches full detail for *this one job only*; logs load in 500-line pages (`Tail` / `Load older`); large JSON/CSV files preview up to 2 MiB with streaming download for larger blobs. |
| `/machines` | **Fleet & Cost Efficiency** — active & recent cloud/local machines, live GPU/VRAM/CPU bars, startup waste vs compute ratio, spend by run | Paginated historical node ledger; instant filter by active/no-stock/provider. |

---

## 3. Page-by-page UX details

### 3.1 Persistent shell & Manual Refresh bar
- **Left navigation rail (collapsible):** `Dashboard` (with live running-job count badge), `Experiments`, `Runs`, `Machines`.
- **Top header bar:**
  - Breadcrumb trail linking every parent entity (`Experiments / 00001_differentiable-slot-killswitch / r17-b5a5dd / seed-2380001-arm-swa_slot_sg-train`).
  - **Primary `Refresh` button** (`R` keyboard shortcut when focus is outside inputs) with fetch spinner, `"Updated 8s ago"` indicator, and **`Auto: Off ▾`** (`Off` default, `5s`, `15s`, `30s`; auto-pauses when browser tab is hidden).
  - **`Read-only` badge** + connection health dot.
- **URL-synced state:** Every filter (`status`, `stage`, `arm`, `seed`, `tag`, `q`), active sub-tab, chart scale (`linear`/`log`), and page number is stored in URL query parameters so hitting Refresh or copying the URL preserves the exact view.

### 3.2 `/` · Main Dashboard (All Jobs & Live Operations)
Built for answering *"What is running or broken right now across my whole workspace?"* in 1 second:
1. **Top KPI & Fleet strip:** Active runs, running/waiting/failed job counts, live total burn rate (`$8.76/h`), active GPUs (`4 × A100 · avg 97% GPU`), and active health alerts (1-click filter to jobs with `NaN`, `warn_above`, `stalled?`, or failures).
2. **Active Runs cards:** One card per currently active run with segmented progress bar, spend vs budget cap, ETA, and 1-click links to `Run Board` and `Compare Arms`.
3. **Global Jobs Table ("All Jobs"):** Filterable across active/recent runs by status (`running`, `failed`, `waiting`, `done`), stage (`phase1`, `train`, `verify`), experiment, or text search. Clicking **any row** navigates straight to `/runs/:runId/jobs/:jobKey`.

### 3.3 `/runs/:runId/jobs/:jobKey` · Dedicated Full-Page Job Inspector
Clicking a job takes you to a full-width, deep-linkable page dedicated to that single job:
- **Header:** Job key, `Status` badge, `Attempt`, elapsed time / ETA, machine link, and **Stage Lineage pills** (e.g. `← Parent: seed-2380001-phase1_kind-slot_stable-phase1` and `Child: seed-2380001-arm-swa_slot_sg-verify →` so you can hop upstream/downstream in one click!).
- **Sub-tab 1 · `Overview & Curves`:**
  - Live progress bar (`t2 · step 600 / 1,000 · 60% · 4.2 steps/s · ETA 1m 35s`).
  - Failure banner + full formatted traceback right at the top whenever `status == "failed"`.
  - Complete scalar metrics table (formatted using `[metrics]` labels/formats/goals, showing `last`, `min`, `max`, `trend`, and warning badges).
  - Full-width interactive time-series charts for every metric logged by this job (`metrics.jsonl`), with hover crosshair, zoom/reset, and `Linear / Log Y` toggle.
- **Sub-tab 2 · `Artifacts & Checkpoints`:**
  - Table of all saved files (`predictions.json`, `audit_report.json`, `audit_bundle.npz`, `metrics.jsonl`, `record.json`, plus any saved checkpoints with `step`/`phase`), size, and SHA-256.
  - Clicking any JSON/text artifact renders a formatted, searchable preview pane right below (up to 2 MiB) with `Copy` and `Download` buttons; binary `.npz` artifacts get a direct streaming `Download` button.
- **Sub-tab 3 · `Logs & Events`:**
  - Structured milestone events timeline (`ctx["event"]`, checkpoint saves, retries) at the top.
  - Paginated/chunked monospace stdout/stderr log viewer (`Last 500 lines` by default, `Load older 500 lines`, search filter, line numbers, `Download full log`), honoring `visible_text()` redaction during active `--confirm` runs.
- **Sub-tab 4 · `Hardware & Config`:**
  - Exact hardware fingerprint (`NVIDIA A100-SXM4-80GB`, driver, CUDA, OS/arch), resource request vs measured peak usage (`4.95 GB / 8.0 GB reserved`, `GPU 93%`, `compile_wait`), resolved `params` for this job, dataset SHA-256s, and checkpoint resume provenance (`resumed_from`).

### 3.4 `/runs/:runId/compare` · Arm Comparison & Scientific Rigor View
- **Confirm anti-peeking lock:** When `scores_hidden == true`, claim/sealed metrics render a clear lock banner and `sealed` chips (no peek button exists in the UI).
- **Arm × Seed Table:** Groups jobs by `arm`, showing **mean** beside **every individual seed's value** (never hiding seed spread behind a bare average!), highlighting the best arm according to `goal = "higher" | "lower"`.
- **Multi-Arm Overlay Charts:** Select 1–4 metrics, toggle arms or individual seeds on/off, toggle `Mean + per-seed lines` vs `Individual seeds`, and export visible data as CSV.

---

## 4. Folder layout & tech stack

```text
sendit/
├── frontend/                         # Vite + React 19 + TypeScript (strict)
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── api/                      # Typed client, AbortController cancellation, schemas
│       ├── router/                   # Lightweight History/Hash URL router + query-param sync
│       ├── components/               # Shell, RefreshBar, TimeSeriesChart, JobsTable, ArtifactViewer
│       ├── pages/                    # DashboardPage, ExperimentsPage, ExperimentDetailPage,
│       │                             # RunPage, RunComparePage, JobDetailPage, MachinesPage
│       └── test/                     # Vitest unit & page-level tests
├── scripts/
│   └── build_ui.sh                   # Builds frontend/ into src/sendit/adapters/ui/dist/
└── src/sendit/adapters/ui/
    ├── __init__.py
    ├── server.py                     # Thin 127.0.0.1 read-only HTTP server + SPA fallback
    └── dist/                         # Prebuilt static assets shipped with sendit
```

| Layer | Choice | Why |
|---|---|---|
| Build & UI | **Vite + React 19 + TypeScript (strict) + Tailwind CSS** | `< 2s` build, crisp tabular numerals (`tabular-nums`), zero runtime Node dependency once built. |
| Routing | **Clean URL routing (`/` + `/experiments/...` + `/runs/.../jobs/...`)** with SPA `index.html` fallback in `ui/server.py` | Real deep links, browser Back/Forward, and bookmarkable job pages. |
| Charts | **Fast dependency-light SVG/Canvas chart component** (LTTB/min-max downsampling + hover crosshair + log scale) | Instant rendering even across 16+ overlaid seed curves; tiny bundle size. |

---

## 5. Backend scaling & security (`src/sendit/adapters/ui/server.py` + operations)

### 5.1 Scaled read-only API endpoints
Extend/expose read-only coordinator operations cleanly so the UI never over-fetches:
1. **`overview` (`Power.READ`):** Lightweight workspace summary for `/` — active runs, paginated cross-run jobs (`status`, `stage`, `study`, `q`, `limit`, `offset`), active machine load, and recent alerts.
2. **`runs` (`Power.READ`):** Paginated run list (`study`, `status`, `mode`, `limit`, `offset`) so `/runs` and `/experiments/:study` scale to thousands of historical runs.
3. **`job_detail` (`Power.READ`):** Full single-job inspector payload (params, upstream/downstream job links, usage, hardware, checkpoints, artifact list, downsampled metric series for *this* job) — honoring `scores_hidden(run)`.
4. **`logs` pagination:** Support `tail` / `offset` / `max_bytes` on `logs` so viewing a job's logs never transfers more than ~256 KB per page unless downloading the full file.
5. **Downsampled `metrics`:** Support `max_points` (default `500`, min/max-preserving buckets) on full time-series queries so multi-arm charts stay `< 100 KB` over the wire even for 100,000-step runs.

### 5.2 Localhost security model
- **Bind `127.0.0.1` by default** (`sendit ui [--port 8484] [--no-open]`, auto-selecting the next free port if `8484` is taken unless `--port` was explicitly passed).
- **One-time bootstrap → `HttpOnly; SameSite=Strict` cookie:** Opening `/auth?code=<one_time_nonce>` sets the session cookie and `303`-redirects to `/`, keeping tokens out of URLs, browser history, and `Referer` headers.
- **Hard read-only enforcement:** `ui/server.py` only dispatches whitelisted `Power.READ` operations (`overview`, `list`, `versions`, `runs`, `status`, `job_detail`, `metrics`, `logs`, `files`, `report`), hard-sets `peek=False`, validates `Origin` / `Sec-Fetch-Site: same-origin` on POSTs, and sends strict `Content-Security-Policy` headers.
- **Decoupled lifecycle:** Pressing `Ctrl+C` on `sendit ui` stops *only* the UI web server — active background experiments on the coordinator keep running undisturbed.

---

## 6. Failure modes & edge cases

| Situation | Required behavior |
|---|---|
| Empty workspace (0 experiments / 0 runs) | Friendly onboarding card showing `uv run sendit new my-experiment` and `uv run sendit run --practice`. |
| 1,500-job sweep on `/runs/:runId` | Server/client pagination (`100`/page) + instant status/arm/stage filter keeps DOM node count bounded and interactions `< 16ms`. |
| 50 MB stdout log on `/runs/:runId/jobs/:jobKey` | Loads latest 500 lines (`~64 KB`) with `"Showing last 500 lines · Load older · Download full log"`. |
| Rapid route clicks while slow fetch is in flight | `AbortController` cancels prior page request; stale responses never overwrite the new route. |
| Active `--confirm` run | Claim & score-stage metrics show a `sealed` lock badge across Run Board, Compare, and Job Detail; logs redact lines naming claim metrics; no peek action exists. |
| Coordinator temporarily unreachable | Non-destructive top banner (`"Coordinator unreachable — click Refresh to retry"`) preserving last rendered data on screen. |

---

## 7. Implementation & verification plan

1. **Scaled read-only operations (`operations.py`, `views.py`):** Add `overview`, `runs`, and `job_detail` (with parent/child DAG links), plus `max_points` min/max-preserving curve downsampling and `tail`/`offset` log slicing — all strictly enforcing `scores_hidden(run)`.
2. **Frontend multi-page app (`frontend/`):** Build Vite + React + TypeScript + Tailwind app implementing all 7 routes (`/`, `/experiments`, `/experiments/:study`, `/runs/:runId`, `/runs/:runId/compare`, `/runs/:runId/jobs/:jobKey`, `/machines`), URL-synced filters, Manual Refresh (`R` hotkey, `Auto: Off` default), interactive multi-series charts, artifact previewer, and chunked log viewer.
3. **Build & Python UI server (`scripts/build_ui.sh`, `src/sendit/adapters/ui/server.py`, `sendit ui`):** Compile static assets into `src/sendit/adapters/ui/dist/`, serve SPA routes + `/auth` cookie bootstrap + `/ui/op` + `/ui/file/...` downloads on `127.0.0.1`.
4. **CI workflow (`.github/workflows/ci.yml`):** Add `frontend` job (`npm ci`, `npm run typecheck`, `npm test`, `npm run build`) uploading `dist/` into the `python` job.
5. **Verification drills:**
   - **Frontend Vitest suite:** Route navigation (`/` → `/runs/:id` → `/runs/:id/jobs/:key`), Manual Refresh & URL filter persistence, per-seed spread table rendering, confirm-mode `sealed` lock rendering, and chunked log / artifact preview states.
   - **Python unit + CLI drills (`tests/unit/test_ui_operations.py`, `tests/drills/test_ui_server.py`):** Pagination & curve-downsampling bounds on 1,000+ points/jobs, parent/child job DAG links, cookie auth & CSRF/`Origin` rejection, hard blocking of mutating ops & `peek=True`, SPA deep-link fallback (`GET /runs/r1/jobs/j1` returns `index.html`), and end-to-end confirm anti-peeking.
