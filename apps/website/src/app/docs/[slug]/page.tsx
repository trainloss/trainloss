import type { Metadata } from 'next';
import Link from 'next/link';
import { DocsSidebar } from '@/components/DocsSidebar';
import { docSlugs, getDoc, groupedDocs } from '@/lib/docs';

interface Props {
  params: Promise<{ slug: string }>;
}

export const dynamicParams = false;

export async function generateStaticParams() {
  return (await docSlugs()).map((slug) => ({ slug }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const doc = await getDoc((await params).slug);
  return { title: doc.title, description: doc.summary };
}

export default async function DocPage({ params }: Props) {
  const { slug } = await params;
  const [doc, groups] = await Promise.all([getDoc(slug), groupedDocs()]);
  const order = groups.flatMap((group) => group.docs);
  const index = order.findIndex((item) => item.slug === slug);
  const previous = index > 0 ? order[index - 1] : undefined;
  const next = index >= 0 && index < order.length - 1 ? order[index + 1] : undefined;
  const group = groups.find((item) => item.docs.some((d) => d.slug === slug));

  return (
    <div className="wrap docs-layout with-outline">
      <DocsSidebar groups={groups} current={slug} />
      <article className="docs-main">
        {group ? <p className="docs-eyebrow">{group.title}</p> : null}
        <h1 className="docs-title">{doc.title}</h1>
        {/* Rendered at build time from the repository's own Markdown files. */}
        <div className="prose" dangerouslySetInnerHTML={{ __html: doc.html }} />
        <nav className="doc-pager" aria-label="Previous and next">
          {previous ? (
            <Link href={`/docs/${previous.slug}/`} className="doc-pager-link">
              <span>Previous</span>
              {previous.title}
            </Link>
          ) : (
            <span />
          )}
          {next ? (
            <Link href={`/docs/${next.slug}/`} className="doc-pager-link next">
              <span>Next</span>
              {next.title}
            </Link>
          ) : null}
        </nav>
      </article>
      {doc.headings.length > 1 ? (
        <nav className="docs-outline" aria-label="On this page">
          <h2>On this page</h2>
          <ul>
            {doc.headings.map((heading) => (
              <li key={heading.id}>
                <a href={`#${heading.id}`}>{heading.text}</a>
              </li>
            ))}
          </ul>
        </nav>
      ) : null}
    </div>
  );
}
