import type { Metadata } from 'next';
import { DocSearch } from '@/components/DocSearch';
import { DocsSidebar } from '@/components/DocsSidebar';
import { groupedDocs } from '@/lib/docs';

export const metadata: Metadata = {
  title: 'Docs',
  description:
    'Guides to TrainLoss: opening a project, setting up Python, the model views, training runs, the agent, run targets and extending the app.',
};

export default async function DocsIndex() {
  const groups = await groupedDocs();
  return (
    <div className="wrap docs-layout">
      <DocsSidebar groups={groups} current="home" />
      <div className="docs-main">
        <h1 className="docs-title">TrainLoss docs</h1>
        <p className="docs-lede">
          Guides to TrainLoss: opening a project, setting up Python, the model views, training runs,
          the agent, run targets on other computers and extending the app.
        </p>
        <DocSearch
          groups={groups.map((group) => ({
            title: group.title,
            docs: group.docs.map((doc) => ({
              slug: doc.slug,
              title: doc.title,
              summary: doc.summary,
              headings: doc.headings.map((heading) => heading.text),
            })),
          }))}
        />
      </div>
    </div>
  );
}
