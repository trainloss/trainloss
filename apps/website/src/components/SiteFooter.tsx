import Link from 'next/link';
import { SITE } from '@/lib/site';
import { Wordmark } from './Logo';
import { ThemeToggle } from './ThemeToggle';

const COLUMNS: { title: string; links: { href: string; label: string }[] }[] = [
  {
    title: 'Product',
    links: [
      { href: '/#features', label: 'Features' },
      { href: '/download/', label: 'Download' },
      { href: '/changelog/', label: 'Changelog' },
    ],
  },
  {
    title: 'Resources',
    links: [
      { href: '/docs/', label: 'Docs' },
      { href: '/docs/getting-started/', label: 'Getting started' },
      { href: '/docs/run-targets/', label: 'Run targets' },
      { href: '/docs/extending/', label: 'Extending' },
    ],
  },
  {
    title: 'Project',
    links: [
      { href: '/about/', label: 'About' },
      { href: '/security/', label: 'Security' },
      ...(SITE.repository ? [{ href: SITE.repository, label: 'Source code' }] : []),
    ],
  },
  {
    title: 'Legal',
    links: [
      { href: '/privacy/', label: 'Privacy' },
      { href: '/license/', label: 'License' },
    ],
  },
];

export function SiteFooter() {
  return (
    <footer className="site-foot">
      <div className="wrap">
        <div className="foot-grid">
          <div className="foot-brand">
            <Wordmark />
            <p>A desktop IDE for building, training and studying small language models.</p>
          </div>
          {COLUMNS.map((column) => (
            <div key={column.title}>
              <h4>{column.title}</h4>
              <ul>
                {column.links.map((link) => (
                  <li key={link.href}>
                    {link.href.startsWith('http') ? (
                      <a href={link.href}>{link.label}</a>
                    ) : (
                      <Link href={link.href}>{link.label}</Link>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="foot-base">
          <p>
            {SITE.copyright}. Open source under the <Link href="/license/">Apache License 2.0</Link>
            .
          </p>
          <ThemeToggle />
        </div>
      </div>
    </footer>
  );
}
