import Link from 'next/link';
import { SITE } from '@/lib/site';
import { Logo } from './Logo';

export function SiteFooter() {
  return (
    <footer className="site-foot">
      <div className="wrap">
        <div className="foot-grid">
          <div>
            <Link href="/" className="brand">
              <Logo />
              {SITE.name}
            </Link>
          </div>
          <div>
            <h4>Product</h4>
            <ul>
              <li>
                <Link href="/#features">Features</Link>
              </li>
              <li>
                <Link href="/download/">Download</Link>
              </li>
            </ul>
          </div>
          <div>
            <h4>Resources</h4>
            <ul>
              <li>
                <Link href="/docs/">Docs</Link>
              </li>
              <li>
                <Link href="/docs/extending/">Extending</Link>
              </li>
              {SITE.repository ? (
                <li>
                  <a href={SITE.repository}>Source code</a>
                </li>
              ) : null}
            </ul>
          </div>
          <div>
            <h4>Legal</h4>
            <ul>
              <li>
                <Link href="/privacy/">Privacy</Link>
              </li>
              <li>
                <Link href="/license/">License</Link>
              </li>
            </ul>
          </div>
        </div>
        <p className="foot-base">{SITE.copyright}</p>
      </div>
    </footer>
  );
}
