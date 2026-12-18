import Link from 'next/link';
import { SITE } from '@/lib/site';
import { Wordmark } from './Logo';
import { ThemeToggle } from './ThemeToggle';

export function SiteFooter() {
  return (
    <footer className="site-foot">
      <div className="wrap">
        <div className="foot-grid">
          <div className="foot-brand">
            <Wordmark />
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
                <Link href="/docs/getting-started/">Getting started</Link>
              </li>
              <li>
                <Link href="/docs/run-targets/">Run targets</Link>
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
        <div className="foot-base">
          <p>{SITE.copyright}</p>
          <ThemeToggle />
        </div>
      </div>
    </footer>
  );
}
