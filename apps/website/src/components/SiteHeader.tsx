import Link from 'next/link';
import { SITE } from '@/lib/site';
import { Logo } from './Logo';
import { NavLinks } from './NavLinks';

export function SiteHeader() {
  return (
    <header className="site-head">
      <div className="wrap">
        <Link href="/" className="brand">
          <Logo />
          {SITE.name}
        </Link>
        <NavLinks />
        <div className="head-actions">
          <Link href="/download/" className="btn">
            Download
          </Link>
        </div>
      </div>
    </header>
  );
}
