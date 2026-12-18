import Link from 'next/link';
import { PageHead } from '@/components/PageHead';

export default function NotFound() {
  return (
    <div className="wrap narrow page">
      <PageHead title="Page not found">The address does not match a page on this site.</PageHead>
      <p className="center">
        <Link href="/" className="btn btn-big">
          Back to TrainLoss
        </Link>
      </p>
    </div>
  );
}
