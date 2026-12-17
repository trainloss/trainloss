import Link from 'next/link';

export default function NotFound() {
  return (
    <div className="wrap narrow page">
      <h1>Page not found</h1>
      <p className="lede">The address does not match a page on this site.</p>
      <Link href="/" className="btn">
        Home
      </Link>
    </div>
  );
}
