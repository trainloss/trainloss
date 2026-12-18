import Link from 'next/link';

export interface SidebarGroup {
  title: string;
  docs: { slug: string; title: string }[];
}

/** The list of documents beside every docs page. `current` is a slug, or 'home'. */
export function DocsSidebar({ groups, current }: { groups: SidebarGroup[]; current: string }) {
  return (
    <nav className="docs-side" aria-label="Docs">
      <Link
        href="/docs/"
        className="docs-side-home"
        aria-current={current === 'home' ? 'page' : undefined}
      >
        Docs home
      </Link>
      {groups.map((group) => (
        <div key={group.title}>
          <h2>{group.title}</h2>
          <ul>
            {group.docs.map((doc) => (
              <li key={doc.slug}>
                <Link
                  href={`/docs/${doc.slug}/`}
                  aria-current={current === doc.slug ? 'page' : undefined}
                >
                  {doc.title}
                </Link>
              </li>
            ))}
          </ul>
        </div>
      ))}
      <div>
        <h2>Project</h2>
        <ul>
          <li>
            <Link href="/security/">Security policy</Link>
          </li>
          <li>
            <Link href="/changelog/">Changelog</Link>
          </li>
        </ul>
      </div>
    </nav>
  );
}
