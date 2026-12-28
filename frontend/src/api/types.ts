export interface MetricSpec {
  label?: string | null;
  goal?: "higher" | "lower" | "info";
  format?: string | null;
  headline?: boolean;
  group?: string | null;
  warn_above?: number | null;
  warn_below?: number | null;
  abort_above?: number | null;
  abort_below?: number | null;
}

export interface ProgressInfo {
  phase?: string;
  step?: number | null;
  total?: number | null;
  updated_at?: number;
  steps_per_sec?: number | null;
  eta_seconds?: number | null;
}

export interface MetricSummaryStat {
  min: number;
  max: number;
  count: number;
  first?: number;
  prev?: number | null;
  trend: "up" | "down" | "flat";
}

export interface MetricWarning {
  kind: "above" | "below";
  limit: number;
  value: number;
  step?: number | null;
}

export interface JobLive {
  progress?: ProgressInfo;
  latest?: Record<string, number>;
  summary?: Record<string, MetricSummaryStat>;
  spark?: Record<string, number[]>;
  warnings?: Record<string, MetricWarning>;
  events?: Array<{ time: number; name: string; data: Record<string, unknown> }>;
  stalled_seconds?: number;
  updated_at?: number;
}

export interface JobFailure {
  kind?: string;
  message?: string;
  traceback?: string;
  reason?: string;
}

export interface JobItem {
  key: string;
  id: string;
  stage: string;
  arm: string | null;
  seed: number;
  status: "waiting" | "running" | "done" | "failed" | "cancelled" | "missing";
  reused: boolean;
  attempt: number;
  nodes: string[];
  started_at: number | null;
  ended_at: number | null;
  checkpoint_step: number | null;
  checkpoint_phase: string | null;
  resumed_from: number | null;
  failure: JobFailure | null;
  values: Record<string, number>;
  usage?: {
    seconds?: number;
    peak_gpu_gb?: number;
    gpu_percent?: number;
    gpus?: number;
    compile_wait?: number;
  } | null;
  resources?: {
    gpus: number;
    vram_gb?: number | null;
    max_jobs_per_gpu?: number | null;
    cpus: number;
    memory_gb?: number | null;
    nodes: number;
  };
  live?: JobLive;
  non_finite?: Record<string, string>;
  non_finite_logged?: Record<string, number>;
  from_run?: string;
  from_study?: string;
  hardware?: {
    kind?: string;
    gpu_model?: string | null;
    driver?: string;
    cuda?: string;
    os?: string;
    arch?: string;
    label?: string;
    fingerprint?: string;
  };
}

export interface GlobalJobItem extends JobItem {
  run: string;
  study: string;
  mode: string;
  run_active: boolean;
  scores_hidden: boolean;
  has_alert: boolean;
  alert_kinds: string[];
}

export interface NodeLive {
  gpu_percent?: number;
  vram_gb?: number;
  vram_total_gb?: number;
  cpu_percent?: number;
  ram_gb?: number;
  running?: number;
  updated_at?: number;
}

export interface MachineItem {
  run?: string;
  study?: string;
  backend?: string;
  name: string;
  status: string;
  gpus: number;
  gpu_model: string | null;
  vram_gb: number | null;
  cpus: number | null;
  memory_gb: number | null;
  cuda: string | null;
  local: boolean;
  hourly_usd: number;
  requested_at: number;
  ready_at: number | null;
  released_at: number | null;
  boot_seconds: number | null;
  prepare_seconds: number | null;
  reason: string;
  no_stock: boolean;
  live?: NodeLive;
  duration_seconds?: number;
  spent_usd?: number;
  startup_usd?: number;
}

export interface RunSummary {
  run: string;
  study: string;
  mode: string;
  purpose: string;
  active: boolean;
  outcome: string;
  reason: string;
  note: string;
  jobs: Record<string, number>;
  reused: number;
  spent_usd: number;
  budget_usd: number | null;
  burn_rate_usd_hr: number;
  est_remaining_seconds: number | null;
  est_remaining_usd: number | null;
  submitted_at: number;
  finished_at: number | null;
  scores_hidden: boolean;
  peeked: boolean;
}

export interface RunDetail extends RunSummary {
  job_list: JobItem[];
  machines: MachineItem[];
  target: Record<string, unknown>;
  metrics?: Record<string, MetricSpec>;
  missing_secrets?: string[];
}

export interface AlertItem {
  run: string;
  study: string;
  job: string;
  stage: string;
  status: string;
  kind: "failed" | "nan" | "stalled" | "warning";
  message: string;
}

export interface OverviewResponse {
  now: number;
  kpis: {
    active_runs: number;
    total_runs: number;
    running_jobs: number;
    waiting_jobs: number;
    failed_jobs: number;
    done_jobs: number;
    burn_rate_usd_hr: number;
    active_gpus: number;
    avg_gpu_percent: number | null;
    alerts_count: number;
  };
  active_runs: RunSummary[];
  recent_runs: RunSummary[];
  machines: MachineItem[];
  alerts: AlertItem[];
  jobs: {
    total: number;
    limit: number;
    offset: number;
    items: GlobalJobItem[];
  };
}

export interface CatalogItem {
  number: string;
  study: string;
  name: string;
  version: string;
  kind: string;
  status: string;
  test_touches: { total: number; own: number; inherited: number };
  result: string;
  runs: number;
  total_runs: number;
  tags: string[];
  follows: string;
  hardware_mixed: boolean;
}

export interface CatalogResponse {
  items: CatalogItem[];
  total: number;
  limit: number;
  offset: number;
  all_tags: string[];
}

export interface VersionEntry {
  version: string;
  kind: string;
  status: string;
  changed: string[];
  hardware: { labels: string[]; mixed: boolean; warning: string };
  reused_jobs: number;
  reused_from: string[];
  touched_test: boolean;
  result: string;
  runs: string[];
}

export interface VersionsResponse {
  study: string;
  follows: string | null;
  tags: string[];
  test_touches: { total: number; own: number; inherited: number };
  versions: VersionEntry[];
}

export interface PagedRunsResponse {
  runs: RunSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface MetricPoint {
  step: number | null;
  time: number | null;
  value: number;
}

export interface MetricSeries {
  job: string;
  job_id: string;
  stage: string;
  arm: string | null;
  seed: number;
  status: string;
  metric: string;
  group: string | null;
  last: number;
  min: number;
  max: number;
  count: number;
  trend: string;
  spark: number[];
  warning: MetricWarning | null;
  points?: MetricPoint[];
}

export interface MetricsResponse {
  run: string;
  study: string;
  mode: string;
  active: boolean;
  scores_hidden: boolean;
  specs: Record<string, MetricSpec>;
  series: MetricSeries[];
  by_arm: Array<{
    arm: string;
    metric: string;
    group: string | null;
    n: number;
    mean: number;
    min: number;
    max: number;
  }>;
}

export interface JobFileEntry {
  job: string;
  output: string;
  path: string;
  kind: string;
  sha256: string;
  size: number;
  stored: boolean;
}

export interface JobDetailResponse {
  run: RunSummary;
  job: JobItem & {
    task: string;
    kind: string;
    timeout: number | null;
    params: Record<string, unknown>;
    axes: Record<string, unknown>;
    datasets: Array<{ name: string; part: string; sha256: string; sealed: boolean }>;
    checkpoints: Array<{ step: number | null; phase: string; attempt: number | null }>;
    has_metrics_log: boolean;
    events: Array<{ time: number; name: string; data: Record<string, unknown> }>;
  };
  parents: Array<{ key: string; id: string; stage: string; arm: string | null; status: string; output: string }>;
  children: Array<{ key: string; id: string; stage: string; arm: string | null; status: string }>;
  node: MachineItem | null;
  specs: Record<string, MetricSpec>;
  series: MetricSeries[];
  files: JobFileEntry[];
  files_hidden: boolean;
}

export interface LogsResponse {
  run: string;
  after: number;
  active: boolean;
  scores_hidden?: boolean;
  total_lines?: number;
  start_line?: number;
  end_line?: number;
  has_older?: boolean;
  has_newer?: boolean;
  truncated_bytes?: boolean;
  log_lines?: Array<{ line: number; job: string; attempt: number; text: string }>;
  events: Array<{ job: string; time: number; name: string; data: Record<string, unknown> }>;
}

export interface MachinesResponse {
  summary: {
    active_count: number;
    total_count: number;
    total_spent_usd: number;
    burn_rate_usd_hr: number;
    startup_waste_usd: number;
    active_gpus: number;
    avg_gpu_percent: number | null;
  };
  total: number;
  limit: number;
  offset: number;
  items: MachineItem[];
}

export interface FilePreviewResponse {
  path: string;
  size: number;
  sha256: string;
  content: string;
}
