'use client';

import Link from 'next/link';
import { useId, useState } from 'react';

export interface SearchGroup {
  title: string;
  docs: { slug: string; title: string; summary: string; headings: string[] }[];
}

function IconSearch() {
  return (
    <svg
      viewBox="0 0 24 24"
      width="16"
      height="16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4 4" />
    </svg>
  );
}

/** The docs home: a search box over the cards of every document, grouped by section. */
export function DocSearch({ groups }: { groups: SearchGroup[] }) {
  const [query, setQuery] = useState('');
  const inputId = useId();
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);

  const matches = (doc: SearchGroup['docs'][number]) => {
    const text = [doc.title, doc.summary, ...doc.headings].join(' ').toLowerCase();
    return words.every((word) => text.includes(word));
  };

  const shown = groups
    .map((group) => ({ ...group, docs: group.docs.filter(matches) }))
    .filter((group) => group.docs.length > 0);

  return (
    <>
      <label className="doc-search-label" htmlFor={inputId}>
        Search the docs
      </label>
      <div className="doc-search">
        <IconSearch />
        <input
          id={inputId}
          type="search"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          autoComplete="off"
          spellCheck={false}
        />
      </div>
      {shown.length === 0 ? (
        <p className="doc-empty" role="status">
          No document matches &ldquo;{query}&rdquo;.
        </p>
      ) : null}
      {shown.map((group) => (
        <section key={group.title} className="doc-group">
          <h2>{group.title}</h2>
          <ul className="doc-cards">
            {group.docs.map((doc) => (
              <li key={doc.slug}>
                <Link href={`/docs/${doc.slug}/`} className="doc-card">
                  <strong>{doc.title}</strong>
                  <span>{doc.summary}</span>
                  <em>
                    Read <span aria-hidden="true">→</span>
                  </em>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </>
  );
}
