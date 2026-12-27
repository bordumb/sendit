import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { matchPath } from "../router/router";

function mockJsonResponse(value: unknown, ok = true, status = 200) {
  return Promise.resolve({
    ok,
    status,
    json: () => Promise.resolve(ok ? { ok: true, value } : value),
  } as Response);
}

const SAMPLE_OVERVIEW = {
  now: 2000,
  kpis: {
    active_runs: 1,
    total_runs: 2,
    running_jobs: 1,
    waiting_jobs: 0,
    failed_jobs: 0,
    done_jobs: 2,
    burn_rate_usd_hr: 2.19,
    active_gpus: 1,
    avg_gpu_percent: 84.0,
    alerts_count: 0,
  },
  active_runs: [
    {
      run: "r17-b5a5dd",
      study: "00001_slot-killswitch",
      mode: "explore",
      purpose: "run",
      active: true,
      outcome: "",
      reason: "",
      note: "",
      jobs: { total: 3, done: 2, running: 1 },
      reused: 0,
      spent_usd: 0.42,
      budget_usd: 20.0,
      burn_rate_usd_hr: 2.19,
      est_remaining_seconds: 180,
      est_remaining_usd: 0.11,
      submitted_at: 1700,
      finished_at: null,
      scores_hidden: false,
      peeked: false,
    },
  ],
  recent_runs: [],
  machines: [],
  alerts: [],
  jobs: {
    total: 1,
    limit: 50,
    offset: 0,
    items: [
      {
        run: "r17-b5a5dd",
        study: "00001_slot-killswitch",
        mode: "explore",
        run_active: true,
        scores_hidden: false,
        has_alert: false,
        alert_kinds: [],
        key: "seed-1-arm-stepdiff-train",
        id: "abc123",
        stage: "train",
        arm: "stepdiff",
        seed: 1,
        status: "running",
        reused: false,
        attempt: 1,
        nodes: ["pod-1"],
        started_at: 1800,
        ended_at: null,
        checkpoint_step: null,
        checkpoint_phase: null,
        resumed_from: null,
        failure: null,
        values: {},
        live: {
          progress: { phase: "t2", step: 600, total: 1000, eta_seconds: 120 },
          latest: { loss: 1.42 },
          summary: { loss: { min: 1.42, max: 4.5, count: 10, trend: "down" } },
        },
      },
    ],
  },
};

const SAMPLE_JOB_DETAIL = {
  run: SAMPLE_OVERVIEW.active_runs[0],
  job: {
    ...SAMPLE_OVERVIEW.jobs.items[0],
    task: "train",
    kind: "work",
    timeout: 3600,
    params: { lr: 0.002 },
    axes: { arm: "stepdiff" },
    datasets: [],
    checkpoints: [{ step: 500, phase: "t2", attempt: 1 }],
    has_metrics_log: true,
    events: [{ time: 1850, name: "phase_done", data: { phase: "t1" } }],
  },
  parents: [
    {
      key: "seed-1-phase1",
      id: "p1",
      stage: "phase1",
      arm: null,
      status: "done",
      output: "theta",
    },
  ],
  children: [
    {
      key: "seed-1-arm-stepdiff-verify",
      id: "c1",
      stage: "verify",
      arm: "stepdiff",
      status: "waiting",
    },
  ],
  node: null,
  specs: { loss: { label: "Train loss", goal: "lower", format: ".3f", headline: true } },
  series: [
    {
      job: "seed-1-arm-stepdiff-train",
      job_id: "abc123",
      stage: "train",
      arm: "stepdiff",
      seed: 1,
      status: "running",
      metric: "loss",
      group: "train",
      last: 1.42,
      min: 1.42,
      max: 4.5,
      count: 3,
      trend: "down",
      spark: [4.5, 2.3, 1.42],
      warning: null,
      points: [
        { step: 1, time: 1810, value: 4.5 },
        { step: 2, time: 1820, value: 2.3 },
        { step: 3, time: 1830, value: 1.42 },
      ],
    },
  ],
  files: [
    {
      job: "seed-1-arm-stepdiff-train",
      output: "predictions",
      path: "predictions.json",
      kind: "file",
      sha256: "a".repeat(64),
      size: 64,
      stored: true,
    },
  ],
  files_hidden: false,
};

describe("sendit multi-page localhost dashboard", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("matches all 7 deep-linkable URL routes cleanly", () => {
    expect(matchPath("/")).toEqual({ name: "dashboard" });
    expect(matchPath("/experiments")).toEqual({ name: "experiments" });
    expect(matchPath("/experiments/00001_demo")).toEqual({ name: "experiment", study: "00001_demo" });
    expect(matchPath("/runs/r17-b5a5dd")).toEqual({ name: "run", runId: "r17-b5a5dd" });
    expect(matchPath("/runs/r17-b5a5dd/compare")).toEqual({ name: "compare", runId: "r17-b5a5dd" });
    expect(matchPath("/runs/r17-b5a5dd/jobs/seed-1-train")).toEqual({
      name: "job",
      runId: "r17-b5a5dd",
      jobKey: "seed-1-train",
    });
    expect(matchPath("/machines")).toEqual({ name: "machines" });
  });

  it("defaults Auto refresh to Off, triggers manual Refresh via R hotkey, and navigates from / to dedicated Job page", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.startsWith("/ui/file/")) {
        return Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            Promise.resolve({
              path: "predictions.json",
              size: 24,
              sha256: "a".repeat(64),
              content: '{"acc": 0.91}',
            }),
        } as Response);
      }
      const body = JSON.parse(String(init?.body || "{}"));
      if (body.op === "overview") return mockJsonResponse(SAMPLE_OVERVIEW);
      if (body.op === "job_detail") return mockJsonResponse(SAMPLE_JOB_DETAIL);
      if (body.op === "logs") {
        return mockJsonResponse({
          run: "r17-b5a5dd",
          after: 2,
          active: true,
          total_lines: 600,
          start_line: 100,
          end_line: 600,
          has_older: true,
          has_newer: false,
          truncated_bytes: false,
          log_lines: [{ line: 600, job: "seed-1-arm-stepdiff-train", attempt: 1, text: "step 600 ok" }],
          events: [{ job: "seed-1-arm-stepdiff-train", time: 1850, name: "phase_done", data: { phase: "t1" } }],
        });
      }
      return mockJsonResponse({});
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    // Auto refresh defaults to Off (0)
    const autoSelect = screen.getByLabelText("Auto refresh interval") as HTMLSelectElement;
    expect(autoSelect.value).toBe("0");

    // Dashboard renders active run & global job row
    await screen.findByText("seed-1-arm-stepdiff-train");
    expect(screen.getByText("$2.19/h")).toBeInTheDocument();

    // Pressing R triggers manual refresh without auto-polling
    const callsBefore = fetchMock.mock.calls.length;
    fireEvent.keyDown(window, { key: "r" });
    await waitFor(() => expect(fetchMock.mock.calls.length).toBeGreaterThan(callsBefore));

    // Clicking the job row navigates straight to /runs/r17-b5a5dd/jobs/seed-1-arm-stepdiff-train
    fireEvent.click(screen.getByText("seed-1-arm-stepdiff-train"));
    await screen.findByText(/Parent \(phase1\):/);
    expect(window.location.pathname).toBe("/runs/r17-b5a5dd/jobs/seed-1-arm-stepdiff-train");
    expect(screen.getByText(/Child \(verify\):/)).toBeInTheDocument();

    // Switch to Artifacts tab and preview JSON artifact
    fireEvent.click(screen.getByRole("button", { name: /Artifacts & Checkpoints/ }));
    await screen.findByText("predictions.json");
    fireEvent.click(screen.getByRole("button", { name: /Preview/ }));
    await screen.findByText(/"acc": 0.91/);

    // Switch to Logs tab and verify chunked pagination & milestone events
    fireEvent.click(screen.getByRole("button", { name: /Logs & Events/ }));
    await screen.findByText("step 600 ok");
    expect(screen.getByText("phase_done")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Load older 500/ })).toBeInTheDocument();
  });

  it("renders Arm × Seed individual spread and confirm anti-peeking lock banner on /runs/:id/compare", async () => {
    window.history.replaceState(null, "", "/runs/r-confirm/compare");
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        mockJsonResponse({
          run: "r-confirm",
          study: "00001_rigor",
          mode: "confirm",
          active: true,
          scores_hidden: true,
          specs: { grad_norm: { label: "Grad norm", goal: "lower", format: ".2f" } },
          series: [
            {
              job: "seed-1-arm-base-train",
              job_id: "j1",
              stage: "train",
              arm: "base",
              seed: 1,
              status: "running",
              metric: "grad_norm",
              group: "health",
              last: 2.5,
              min: 2.0,
              max: 3.0,
              count: 2,
              trend: "down",
              spark: [3.0, 2.5],
              warning: null,
              points: [
                { step: 1, time: 10, value: 3.0 },
                { step: 2, time: 20, value: 2.5 },
              ],
            },
            {
              job: "seed-2-arm-base-train",
              job_id: "j2",
              stage: "train",
              arm: "base",
              seed: 2,
              status: "running",
              metric: "grad_norm",
              group: "health",
              last: 3.5,
              min: 3.0,
              max: 4.0,
              count: 2,
              trend: "down",
              spark: [4.0, 3.5],
              warning: null,
              points: [
                { step: 1, time: 10, value: 4.0 },
                { step: 2, time: 20, value: 3.5 },
              ],
            },
          ],
          by_arm: [{ arm: "base", metric: "grad_norm", group: "health", n: 2, mean: 3.0, min: 2.5, max: 3.5 }],
        })
      )
    );

    render(<App />);
    await screen.findByText(/Confirm run active — claim scores are sealed/);
    expect(screen.getByText("seed 1")).toBeInTheDocument();
    expect(screen.getByText("seed 2")).toBeInTheDocument();
    expect(screen.getByText("2.50")).toBeInTheDocument();
    expect(screen.getByText("3.50")).toBeInTheDocument();
    expect(screen.getByText("3.00")).toBeInTheDocument();
  });
});
