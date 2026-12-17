import type { Metadata } from 'next';
import { docSlugs, getDoc } from '@/lib/docs';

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
  const doc = await getDoc((await params).slug);
  return (
    <article className="wrap narrow page">
      <h1>{doc.title}</h1>
      {/* Rendered at build time from the repository's own Markdown files. */}
      <div className="prose" dangerouslySetInnerHTML={{ __html: doc.html }} />
    </article>
  );
}
