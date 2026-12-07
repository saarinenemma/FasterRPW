import React, { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

function renderKatexSafe(tex, displayMode) {
  try {
    return katex.renderToString(tex, {
      displayMode,
      throwOnError: false,
    });
  } catch {
    return tex;
  }
}

export function MathBlock({ tex, display = true, className = '' }) {
  const html = useMemo(() => renderKatexSafe(tex || '', display), [tex, display]);

  if (display) {
    return (
      <div
        className={`my-3 overflow-x-auto ${className}`}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

/**
 * Renders arbitrary prose containing inline $...$ and display $$...$$ LaTeX
 * segments via KaTeX so every text block on the portal supports math notation.
 */
export function RichMathText({ text, className = '' }) {
  const segments = useMemo(() => {
    const raw = String(text ?? '');
    if (!raw) return [];
    const pattern = /(\$\$[\s\S]+?\$\$|\$(?!\s)(?:\\.|[^$\\])+?(?<!\s)\$)/g;
    const parts = [];
    let lastIdx = 0;
    let match;
    while ((match = pattern.exec(raw)) !== null) {
      if (match.index > lastIdx) {
        parts.push({ type: 'text', value: raw.slice(lastIdx, match.index) });
      }
      const token = match[0];
      if (token.startsWith('$$') && token.endsWith('$$')) {
        parts.push({
          type: 'display',
          html: renderKatexSafe(token.slice(2, -2).trim(), true),
        });
      } else {
        parts.push({
          type: 'inline',
          html: renderKatexSafe(token.slice(1, -1).trim(), false),
        });
      }
      lastIdx = pattern.lastIndex;
    }
    if (lastIdx < raw.length) {
      parts.push({ type: 'text', value: raw.slice(lastIdx) });
    }
    return parts;
  }, [text]);

  return (
    <span className={className}>
      {segments.map((seg, idx) => {
        if (seg.type === 'display') {
          return (
            <span
              key={idx}
              className="block my-2 overflow-x-auto"
              dangerouslySetInnerHTML={{ __html: seg.html }}
            />
          );
        }
        if (seg.type === 'inline') {
          return (
            <span
              key={idx}
              dangerouslySetInnerHTML={{ __html: seg.html }}
            />
          );
        }
        return <React.Fragment key={idx}>{seg.value}</React.Fragment>;
      })}
    </span>
  );
}
