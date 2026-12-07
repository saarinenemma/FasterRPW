import React, { useState, useMemo } from 'react';
import { Search } from 'lucide-react';

export function CsvTable({ dataset }) {
  const [query, setQuery] = useState('');
  const [limit, setLimit] = useState(25);

  const filtered = useMemo(() => {
    if (!dataset) return [];
    if (!query.trim()) return dataset.rows;
    const q = query.toLowerCase();
    return dataset.rows.filter((row) =>
      Object.values(row).some((v) => String(v).toLowerCase().includes(q))
    );
  }, [dataset, query]);

  if (!dataset) {
    return <p className="text-sm text-slate-500">No CSV results synced for this experiment yet.</p>;
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="relative flex-1 min-w-[200px] max-w-sm">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter rows..."
            className="w-full pl-9 pr-3 py-1.5 text-sm rounded-lg border border-slate-200 bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </div>
        <span className="text-xs text-slate-500 font-mono">
          {dataset.filename} ({filtered.length} / {dataset.row_count} rows)
        </span>
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
        <table className="min-w-full text-xs text-left">
          <thead className="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
            <tr>
              {dataset.columns.map((col) => (
                <th key={col} className="px-3 py-2 whitespace-nowrap font-mono">
                  {col}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {filtered.slice(0, limit).map((row, idx) => (
              <tr key={idx} className="hover:bg-slate-50">
                {dataset.columns.map((col) => (
                  <td key={col} className="px-3 py-1.5 whitespace-nowrap font-mono text-slate-700">
                    {row[col]}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {filtered.length > limit && (
        <button
          onClick={() => setLimit((n) => n + 50)}
          className="text-xs font-medium text-indigo-600 hover:text-indigo-800 cursor-pointer"
        >
          Show more rows ({filtered.length - limit} remaining)
        </button>
      )}
    </div>
  );
}
