import React, { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';

export function MathBlock({ tex, display = true, className = '' }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
      });
    } catch {
      return tex;
    }
  }, [tex, display]);

  if (display) {
    return <div className={`my-3 overflow-x-auto ${className}`} dangerouslySetInnerHTML={{ __html: html }} />;
  }
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
