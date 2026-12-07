import React, { useState } from 'react';
import { Lock } from 'lucide-react';

export const COLLAB_STORAGE_KEY = 'faster_rpw_collab_unlocked';
export const COLLAB_PASSCODE = 'Dijkstra';

export function ContentCover({
  isCovered,
  isUnlocked,
  label = 'Unpublished / Ongoing Research',
  onUnlockClick,
  children,
}) {
  const [localReveal, setLocalReveal] = useState(false);

  if (!isCovered || isUnlocked || localReveal) {
    return <>{children}</>;
  }

  return (
    <div className="relative rounded-xl overflow-hidden">
      <div
        className="select-none pointer-events-none blur-md opacity-35 transition duration-300"
        aria-hidden="true"
      >
        {children}
      </div>
      <div className="absolute inset-0 z-10 flex flex-col items-center justify-center bg-slate-900/65 backdrop-blur-xs p-6 text-center text-white">
        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/20 border border-amber-400/40 text-amber-200 text-xs font-semibold uppercase tracking-wider mb-2">
          <Lock className="w-3.5 h-3.5" />
          {label}
        </span>
        <p className="text-sm font-medium max-w-md text-slate-100 mb-4">
          This section contains preliminary results or unreleased algorithms under active preparation.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            onClick={onUnlockClick}
            className="px-4 py-1.5 rounded-lg bg-indigo-500 hover:bg-indigo-400 text-xs font-semibold text-white transition cursor-pointer"
          >
            Enter Coauthor Passcode (Unlock All)
          </button>
          <button
            type="button"
            onClick={() => setLocalReveal(true)}
            className="px-3.5 py-1.5 rounded-lg bg-white/10 hover:bg-white/20 border border-white/20 text-xs font-medium text-slate-200 transition cursor-pointer"
          >
            Preview This Card
          </button>
        </div>
      </div>
    </div>
  );
}
