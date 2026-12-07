import React, { useState } from 'react';
import { Copy, Check, FileCode } from 'lucide-react';

export function CodeViewer({ filename, code, maxHeight = '420px' }) {
  const [copied, setCopied] = useState(false);

  if (!code) {
    return (
      <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-4 text-sm text-slate-500">
        Source file <code className="font-mono text-slate-700">{filename}</code> is not yet implemented or synced.
      </div>
    );
  }

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-950 text-slate-100 overflow-hidden">
      <div className="flex items-center justify-between px-4 py-2 bg-slate-900 border-b border-slate-800 text-xs">
        <span className="flex items-center gap-2 font-mono text-slate-300">
          <FileCode className="w-4 h-4 text-indigo-400" />
          {filename}
        </span>
        <button
          onClick={handleCopy}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 transition cursor-pointer"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre
        style={{ maxHeight }}
        className="p-4 text-xs font-mono leading-relaxed overflow-auto text-slate-200"
      >
        <code>{code}</code>
      </pre>
    </div>
  );
}
