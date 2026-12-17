import type { Metadata } from 'next';
import Link from 'next/link';
import { allDocs } from '@/lib/docs';

export const metadata: Metadata = { title: 'Docs' };

export default async function DocsIndex() {
  const docs = await allDocs();
  return (
    <div className="wrap narrow page">
      <h1>Docs</h1>
      <ul className="doc-list">
        {docs.map((doc) => (
          <li key={doc.slug}>
            <Link href={`/docs/${doc.slug}/`}>
              <strong>{doc.title}</strong>
              <span>{doc.summary}</span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
