import Link from 'next/link';
import { Wordmark } from './Logo';
import { NavLinks } from './NavLinks';

export function SiteHeader() {
  return (
    <header className="site-head">
      <div className="wrap">
        <Wordmark />
        <NavLinks />
        <div className="head-actions">
          <Link href="/docs/getting-started/" className="btn btn-ghost head-secondary">
            Get started
          </Link>
          <Link href="/download/" className="btn">
            Download
          </Link>
        </div>
      </div>
    </header>
  );
}
