import type { Metadata } from 'next';
import { MoreLinks, PageHead } from '@/components/PageHead';
import { getSecurityPolicy } from '@/lib/docs';

export const metadata: Metadata = {
  title: 'Security',
  description: 'How to report a vulnerability in TrainLoss, and what is in scope.',
};

export default async function SecurityPage() {
  const policy = await getSecurityPolicy();
  return (
    <div className="wrap narrow page">
      <PageHead title="Security">How to report a vulnerability in TrainLoss.</PageHead>
      {policy.headings.length > 1 ? (
        <nav className="toc" aria-label="Contents">
          <h2>Contents</h2>
          <ul>
            {policy.headings.map((heading) => (
              <li key={heading.id}>
                <a href={`#${heading.id}`}>{heading.text}</a>
              </li>
            ))}
          </ul>
        </nav>
      ) : null}
      {/* The repository's SECURITY.md, rendered at build time. */}
      <div className="prose" dangerouslySetInnerHTML={{ __html: policy.html }} />
      <MoreLinks current="/security/" />
    </div>
  );
}
