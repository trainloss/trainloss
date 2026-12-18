import Link from 'next/link';
import { SITE } from '@/lib/site';

/** The TrainLoss mark: a loss curve falling toward its floor on a pair of axes. */
export function Logo() {
  return (
    <svg
      className="mark"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d="M3.5 3v17.5H21" />
      <path className="mark-curve" d="M7 5.5c1 5.6 3 8.9 6.3 10.3 2 .9 4.4 1.1 7.2 1.1" />
    </svg>
  );
}

/** The mark with the name set in spaced capitals, linking home. */
export function Wordmark() {
  return (
    <Link href="/" className="brand" aria-label={`${SITE.name} home`}>
      <Logo />
      <span className="wordmark">{SITE.name}</span>
    </Link>
  );
}
