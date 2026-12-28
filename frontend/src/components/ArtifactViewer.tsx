import { useEffect, useRef, useState } from "react";
import { Check, Copy, Download, Eye, FileText, Lock } from "lucide-react";
import { fetchFilePreview, fileDownloadUrl } from "../api/client";
import type { FilePreviewResponse, JobFileEntry } from "../api/types";
import { formatBytes } from "../utils/format";

function isLikelyText(path: string): boolean {
  return /\.(json|jsonl|txt|log|csv|tsv|md|toml|yaml|yml|py)$/i.test(path);
}

export function ArtifactViewer({
  runId,
  files,
  hidden,
}: {
  runId: string;
  files: JobFileEntry[];
  hidden: boolean;
}) {
  const [selected, setSelected] = useState<JobFileEntry | null>(null);
  const [preview, setPreview] = useState<FilePreviewResponse | null>(null);
  const [previewErr, setPreviewErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [filter, setFilter] = useState("");
  const [copied, setCopied] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const openPreview = (file: JobFileEntry) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setSelected(file);
    setPreview(null);
    setPreviewErr(null);
    setLoading(true);
    fetchFilePreview(runId, file.sha256, ctrl.signal)
      .then((res) => {
        if (ctrl.signal.aborted) return;
        setPreview(res);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setPreviewErr(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });
  };

  if (hidden) {
    return (
      <div className="flex items-center gap-3 rounded-xl border border-violet-500/35 bg-violet-950/30 p-6 text-sm text-violet-200">
        <Lock className="h-5 w-5 text-violet-400" />
        Artifacts stay sealed while this confirm run is active.
      </div>
    );
  }

  const formattedContent = (() => {
    if (!preview) return "";
    let text = preview.content;
    if (preview.path.endsWith(".json")) {
      try {
        text = JSON.stringify(JSON.parse(text), null, 2);
      } catch {
        // leave raw
      }
    }
    if (!filter.trim()) return text;
    const needle = filter.toLowerCase();
    return text
      .split("\n")
      .filter((line) => line.toLowerCase().includes(needle))
      .join("\n");
  })();

  const handleCopy = () => {
    if (!formattedContent) return;
    navigator.clipboard?.writeText(formattedContent).then(() => {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    });
  };

  return (
    <div className="space-y-4">
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-slate-800 bg-slate-950/60 text-xs uppercase tracking-wider text-slate-400">
              <th className="px-4 py-2.5">Path</th>
              <th className="px-3 py-2.5">Kind</th>
              <th className="px-3 py-2.5">Size</th>
              <th className="px-3 py-2.5">SHA-256</th>
              <th className="px-4 py-2.5 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {files.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-4 py-6 text-center text-slate-500">
                  No saved artifacts for this job yet.
                </td>
              </tr>
            ) : (
              files.map((file) => (
                <tr key={`${file.path}:${file.sha256}`} className="hover:bg-slate-800/40">
                  <td className="px-4 py-2.5 font-mono text-xs text-slate-100">
                    <span className="inline-flex items-center gap-1.5">
                      <FileText className="h-3.5 w-3.5 text-slate-400" />
                      {file.path}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-xs text-slate-400">{file.kind}</td>
                  <td className="px-3 py-2.5 text-xs text-slate-300 tabular-nums">
                    {formatBytes(file.size)}
                  </td>
                  <td className="px-3 py-2.5 font-mono text-xs text-slate-500">
                    {file.sha256.slice(0, 12)}
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    <div className="inline-flex items-center gap-2">
                      {file.stored && isLikelyText(file.path) && file.size <= 2 * 1024 * 1024 && (
                        <button
                          type="button"
                          onClick={() => openPreview(file)}
                          className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 hover:border-sky-500 hover:text-sky-300"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          Preview
                        </button>
                      )}
                      {file.stored ? (
                        <a
                          href={fileDownloadUrl(runId, file.sha256)}
                          className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 hover:border-slate-500"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Download
                        </a>
                      ) : (
                        <span className="text-xs text-slate-500">pruned</span>
                      )}
                    </div>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {selected && (
        <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="font-mono text-xs font-semibold text-sky-300">
              {selected.path}{" "}
              <span className="font-normal text-slate-500">({formatBytes(selected.size)})</span>
            </div>
            <div className="flex items-center gap-2">
              <input
                type="text"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Filter lines..."
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-sky-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 hover:border-slate-500"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy"}
              </button>
              <a
                href={fileDownloadUrl(runId, selected.sha256)}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200 hover:border-slate-500"
              >
                <Download className="h-3.5 w-3.5" />
                Download
              </a>
            </div>
          </div>
          {loading && <div className="py-6 text-center text-xs text-slate-400">Loading preview…</div>}
          {previewErr && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
              {previewErr}
            </div>
          )}
          {preview && (
            <pre className="max-h-[480px] overflow-auto rounded-lg border border-slate-800 bg-slate-900/80 p-3 font-mono text-xs leading-relaxed text-slate-200">
              {formattedContent || "(no lines match filter)"}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
