import Link from 'next/link';
import type { ReactNode } from 'react';

/** The centered title and introduction at the top of a page. */
export function PageHead({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <h1>{title}</h1>
      {children ? <p className="page-lede">{children}</p> : null}
    </header>
  );
}

const MORE = [
  { href: '/docs/', label: 'Docs' },
  { href: '/changelog/', label: 'Changelog' },
  { href: '/security/', label: 'Security' },
  { href: '/privacy/', label: 'Privacy' },
  { href: '/license/', label: 'License' },
];

/** Links to the other information pages, at the end of one of them. */
export function MoreLinks({ current }: { current?: string }) {
  return (
    <nav className="more-links" aria-label="More about TrainLoss">
      {MORE.filter((item) => item.href !== current).map((item) => (
        <Link key={item.href} href={item.href}>
          {item.label} <span aria-hidden="true">→</span>
        </Link>
      ))}
    </nav>
  );
}
