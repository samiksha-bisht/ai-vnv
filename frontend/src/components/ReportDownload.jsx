import { useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { Download04Icon, File01Icon } from '@hugeicons/core-free-icons';
import { toast } from 'sonner';

const FORMATS = [
  { fmt: 'pdf', label: 'PDF' },
  { fmt: 'md', label: 'Markdown' },
  { fmt: 'txt', label: 'Text' },
];

/**
 * Downloads a detailed, precise remediation report describing every problem the
 * V&V pipeline found in the model. The report is written so an AI agent (or
 * engineer) can fix the model and pass every module on re-submission.
 *
 * When `data` is provided (history item), it POSTs the data to the server so the
 * report is generated from the correct run, not the latest file on disk.
 */
export default function ReportDownload({ apiBase = '', data = null }) {
  const [busy, setBusy] = useState(null);

  const download = async (fmt) => {
    setBusy(fmt);
    const tid = toast.loading(`Preparing ${fmt.toUpperCase()} report…`);
    try {
      let res;

      if (data) {
        // POST the specific run's data so the server generates from it
        res = await fetch(`${apiBase}/api/report/generate?format=${fmt}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(data),
        });
      } else {
        // Fallback: use the latest file on disk (legacy behaviour)
        res = await fetch(`${apiBase}/api/report/download?format=${fmt}`);
      }

      if (!res.ok) {
        let msg = 'Failed to generate report.';
        try { msg = (await res.json()).error || msg; } catch { /* non-json */ }
        toast.error(msg, { id: tid });
        return;
      }
      const blob = await res.blob();
      const cd = res.headers.get('Content-Disposition') || '';
      const match = cd.match(/filename=([^;]+)/);
      const name = match ? match[1].trim() : `vnv_remediation_report.${fmt}`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast.success(`Downloaded ${name}`, { id: tid });
    } catch {
      toast.error('Cannot reach the server to generate the report.', { id: tid });
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="report-download acrylic">
      <div className="report-download-info">
        <div className="report-download-icon">
          <HugeiconsIcon icon={File01Icon} size={20} />
        </div>
        <div>
          <div className="report-download-title">Detailed Model Report</div>
          <div className="report-download-sub">
            Every detected problem with precise, verifiable fixes — hand it to an AI agent
            to repair the model so it passes all modules.
          </div>
        </div>
      </div>
      <div className="report-download-actions">
        {FORMATS.map(({ fmt, label }) => (
          <button
            key={fmt}
            className="btn btn-ghost btn-sm"
            id={`download-report-${fmt}`}
            disabled={busy !== null}
            onClick={() => download(fmt)}
          >
            <HugeiconsIcon icon={Download04Icon} size={14} />
            {busy === fmt ? 'Preparing…' : label}
          </button>
        ))}
      </div>
    </div>
  );
}
