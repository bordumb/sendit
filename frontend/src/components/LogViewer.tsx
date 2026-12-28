import { useState } from "react";
import { Download, Milestone } from "lucide-react";
import { logDownloadUrl, postOp } from "../api/client";
import type { LogsResponse } from "../api/types";
import { useSnapshot } from "../hooks/useSnapshot";

const PAGE_LINES = 500;

export function LogViewer({
  runId,
  jobKey,
  refreshSignal,
}: {
  runId: string;
  jobKey: string;
  refreshSignal: number;
}) {
  const [offset, setOffset] = useState<number | null>(null);
  const [search, setSearch] = useState("");

  const { data, loading, error } = useSnapshot<LogsResponse>(
    (signal) =>
      postOp<LogsResponse>(
        "logs",
        {
          run: runId,
          job: jobKey,
          tail: PAGE_LINES,
          ...(offset !== null ? { offset } : {}),
        },
        signal
      ),
    [runId, jobKey, offset],
    { refreshSignal }
  );

  const lines = data?.log_lines ?? [];
  const filtered = search.trim()
    ? lines.filter((l) => l.text.toLowerCase().includes(search.toLowerCase()))
    : lines;
  const events = data?.events ?? [];

  return (
    <div className="space-y-4">
      {events.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Milestone className="h-3.5 w-3.5 text-sky-400" />
            Milestone Events ({events.length})
          </div>
          <div className="space-y-1.5">
            {events.map((ev, idx) => (
              <div
                key={`${ev.name}-${idx}`}
                className="flex flex-wrap items-baseline gap-2 rounded-md border border-slate-800/80 bg-slate-950/60 px-3 py-1.5 font-mono text-xs"
              >
                <span className="font-semibold text-sky-300">{ev.name}</span>
                <span className="text-slate-400">
                  {Object.entries(ev.data || {})
                    .map(([k, v]) => `${k}=${String(v)}`)
                    .join("  ")}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs text-slate-400 tabular-nums">
            {data?.total_lines ? (
              <>
                Showing lines {(data.start_line ?? 0) + 1}–{data.end_line ?? 0} of{" "}
                {data.total_lines}
                {data.scores_hidden ? " · confirm redaction active" : ""}
              </>
            ) : loading ? (
              "Loading logs…"
            ) : (
              "No log output recorded yet."
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search visible lines..."
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
            />
            {data?.has_older && (
              <button
                type="button"
                onClick={() => setOffset(Math.max(0, (data.start_line ?? 0) - PAGE_LINES))}
                className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-sky-500"
              >
                Load older {PAGE_LINES}
              </button>
            )}
            {offset !== null && (
              <button
                type="button"
                onClick={() => setOffset(null)}
                className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-sky-300 hover:border-sky-500"
              >
                Jump to tail
              </button>
            )}
            <a
              href={logDownloadUrl(runId, jobKey)}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-slate-500"
            >
              <Download className="h-3.5 w-3.5" />
              Download full log
            </a>
          </div>
        </div>

        {error && (
          <div className="mb-3 rounded border border-rose-500/40 bg-rose-950/30 p-2.5 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="max-h-[540px] overflow-auto rounded-lg border border-slate-800 bg-slate-900/70 font-mono text-xs leading-5">
          {filtered.length === 0 ? (
            <div className="p-6 text-center text-slate-500">
              {loading ? "Loading…" : "No matching log lines."}
            </div>
          ) : (
            <table className="w-full border-collapse">
              <tbody>
                {filtered.map((item) => (
                  <tr key={item.line} className="hover:bg-slate-800/40">
                    <td className="w-14 select-none border-r border-slate-800/70 px-2.5 py-0.5 text-right text-slate-600 tabular-nums">
                      {item.line}
                    </td>
                    <td className="whitespace-pre-wrap break-all px-3 py-0.5 text-slate-200">
                      {item.text}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
