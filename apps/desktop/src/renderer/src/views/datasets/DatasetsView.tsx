import { DOCUMENTED_DATASETS, formatDatasetSize } from '@trainloss/models';
import { useEditors } from '../../state/editors';
import { Item, Section } from '../../ui/SideList';
import { catalogSource } from '../dataset/composition';

export function DatasetsView() {
  return (
    <div>
      <Section title="Catalog">
        {DOCUMENTED_DATASETS.map((dataset) => (
          <Item
            key={dataset.id}
            name={dataset.name}
            detail={`${formatDatasetSize(dataset.total, dataset.unit)} · ${dataset.year}`}
            title={dataset.id}
            onOpen={() =>
              useEditors.getState().open({ kind: 'dataset', source: catalogSource(dataset.id) })
            }
          />
        ))}
      </Section>
    </div>
  );
}
