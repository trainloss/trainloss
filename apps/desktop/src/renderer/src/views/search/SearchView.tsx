import { ArrowLeft, Search, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type RefObject } from 'react';
import { HUB_KINDS, type HubKind, type HubSort } from '@shared/hub';
import { useCustomModels } from '../../state/custom-models';
import { useHubAccess } from '../../state/hub-access';
import { useLayout } from '../../state/layout';
import { followLibrary, useLibrary } from '../../state/library';
import { Button } from '../../ui/Button';
import { IconButton } from '../../ui/IconButton';
import { Select } from '../../ui/Select';
import { Splitter } from '../../workbench/Splitter';
import { HubDatasetView } from './DatasetDetails';
import {
  DATASET_TASKS,
  filterCount,
  LANGUAGES,
  LICENSES,
  MODALITIES,
  MODEL_TASKS,
  ROWS,
  SHOWS,
  SIZES,
  sizeValue,
  SORTS,
  type Show,
} from './filters';
import { placeOf, placesOf, resultsOf, rowId, sameDetail } from './found';
import { HubModelView } from './ModelDetails';
import { openResult } from './open';
import type { OwnEntry } from './own';
import { OwnView } from './OwnDetails';
import { HubPaperView } from './PaperDetails';
import { ResultList } from './ResultList';
import styles from './Search.module.css';
import {
  choose,
  clearFilters,
  goBack,
  listed,
  searchNow,
  setFilters,
  setText,
  showKind,
  useSearch,
  type Detail,
} from './store';
import { relatedLabel } from './words';

/** Below this width the details take the place of the results. */
const NARROW = 760;
/** How many results Page Up and Page Down go past. */
const PAGE = 8;

const KIND_NAMES: Record<HubKind, string> = {
  models: 'Models',
  datasets: 'Datasets',
  papers: 'Papers',
};

const PLACEHOLDERS: Record<HubKind, string> = {
  models: 'Search models by name, or paste a Hugging Face address',
  datasets: 'Search datasets by name, or paste a Hugging Face address',
  papers: 'Search papers by title or topic, or paste an arXiv address',
};

function useNarrow(target: RefObject<HTMLElement | null>): boolean {
  const [narrow, setNarrow] = useState(false);
  useEffect(() => {
    const element = target.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setNarrow(entry.contentRect.width < NARROW);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [target]);
  return narrow;
}

function Filters({ kind }: { kind: HubKind }) {
  const filters = useSearch((state) => state.filters[kind]);
  if (kind === 'papers') return null;
  const orNull = (value: string) => value || null;
  return (
    <div className={styles.filters} role="group" aria-label="Filters">
      {kind === 'models' ? (
        <>
          <Select
            label="Which models"
            value={filters.show}
            options={SHOWS}
            onChange={(show) => setFilters({ show: show as Show })}
          />
          <Select
            label="Size"
            any="Any size"
            value={sizeValue(filters.parameters)}
            options={SIZES}
            onChange={(value) =>
              setFilters({ parameters: SIZES.find((size) => size.value === value)?.range ?? null })
            }
          />
          <Select
            label="Task"
            any="Any task"
            value={filters.task ?? ''}
            options={MODEL_TASKS}
            onChange={(task) => setFilters({ task: orNull(task) })}
          />
        </>
      ) : (
        <>
          <Select
            label="Rows"
            any="Any size"
            value={filters.rows ?? ''}
            options={ROWS.map(({ value, label }) => ({ value, label: `${label} rows` }))}
            onChange={(rows) => setFilters({ rows: orNull(rows) })}
          />
          <Select
            label="Contents"
            any="Any contents"
            value={filters.modality ?? ''}
            options={MODALITIES}
            onChange={(modality) => setFilters({ modality: orNull(modality) })}
          />
          <Select
            label="Task"
            any="Any task"
            value={filters.task ?? ''}
            options={DATASET_TASKS}
            onChange={(task) => setFilters({ task: orNull(task) })}
          />
          <Select
            label="Language"
            any="Any language"
            value={filters.language ?? ''}
            options={LANGUAGES}
            onChange={(language) => setFilters({ language: orNull(language) })}
          />
        </>
      )}
      <Select
        label="License"
        any="Any license"
        value={filters.license ?? ''}
        options={LICENSES}
        onChange={(license) => setFilters({ license: orNull(license) })}
      />
      {filters.related ? (
        <span className={styles.chip}>
          {relatedLabel(filters.related)}
          <IconButton label="Remove filter" size="sm" onClick={() => setFilters({ related: null })}>
            <X size={12} strokeWidth={2} />
          </IconButton>
        </span>
      ) : null}
      {filterCount(filters) > 0 ? (
        <button type="button" className={styles.clear} onClick={clearFilters}>
          Clear filters
        </button>
      ) : null}
    </div>
  );
}

function DetailView({ detail, entries }: { detail: Detail; entries: readonly OwnEntry[] }) {
  const lists = useSearch((state) => state.lists);
  const own = detail.from === 'own' ? entries.find(({ id }) => id === detail.id) : undefined;
  const id = own ? own.hub : detail.from === 'hub' ? detail.id : null;
  if (!id) return own ? <OwnView entry={own} /> : null;
  switch (detail.kind) {
    case 'models':
      return <HubModelView id={id} own={own ?? null} listed={listed(lists.models, id)} />;
    case 'datasets':
      return <HubDatasetView id={id} own={own ?? null} listed={listed(lists.datasets, id)} />;
    case 'papers':
      return <HubPaperView id={id} own={own ?? null} listed={listed(lists.papers, id)} />;
  }
}

/** Finds models, datasets and papers, on this computer and on the Hugging Face Hub. */
export function SearchView() {
  const kind = useSearch((state) => state.kind);
  const text = useSearch((state) => state.text);
  const filters = useSearch((state) => state.filters);
  const lists = useSearch((state) => state.lists);
  const detail = useSearch((state) => state.detail);
  const trail = useSearch((state) => state.trail);
  const reading = useSearch((state) => state.reading);
  const focus = useSearch((state) => state.focus);
  const access = useHubAccess((state) => state.changes);
  const models = useLibrary((state) => state.models);
  const datasets = useLibrary((state) => state.datasets);
  const customs = useCustomModels((state) => state.models);
  const listWidth = useLayout((state) => state.searchListWidth);
  const setListWidth = useLayout((state) => state.setSearchListWidth);
  const [expanded, setExpanded] = useState<string | null>(null);
  const page = useRef<HTMLDivElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const details = useRef<HTMLDivElement>(null);
  const narrow = useNarrow(page);

  useEffect(followLibrary, []);
  // The first visit has nothing to show yet, and another token shows other repositories.
  useEffect(searchNow, [access]);
  useEffect(() => {
    if (useSearch.getState().quiet) return;
    field.current?.focus();
    field.current?.select();
  }, [focus]);

  // "Show all" counts for the search it was pressed in.
  const place = `${kind} ${text}`;
  const found = useMemo(
    () =>
      resultsOf({ kind, text, filters, lists }, { models, datasets, customs }, expanded === place),
    [kind, text, filters, lists, models, datasets, customs, expanded, place],
  );
  const places = useMemo(() => placesOf(found), [found]);

  // Until something is chosen the first result is shown. While a search runs, that is still
  // the first one of the last search, so the page does not blink with every letter.
  const list = lists[kind];
  const settled = list.state !== 'loading' && list.state !== 'idle';
  const [first, setFirst] = useState<Detail | null>(null);
  const next = found.own.length || settled ? (places[0] ?? null) : first;
  if (!sameDetail(first, next) && (next === null || next.kind === kind)) setFirst(next);
  const shown = detail ?? (first?.kind === kind ? first : null);
  // Links were followed from a result, which stays the one the list is at.
  const at = placeOf(trail[0] ?? shown, found);
  const selected = places[at] ?? null;

  useEffect(() => {
    details.current?.scrollTo({ top: 0 });
  }, [shown?.kind, shown?.from, shown?.id]);

  const move = (step: number) => {
    // Without a choice yet, the first press goes to the result that is shown.
    const from = detail === null && narrow ? -1 : at;
    const to = places[Math.max(0, Math.min(places.length - 1, from + step))];
    if (!to) return;
    choose(to, false);
    document.getElementById(rowId(to))?.scrollIntoView({ block: 'nearest' });
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return;
    const steps: Record<string, number> = {
      ArrowDown: 1,
      ArrowUp: -1,
      PageDown: PAGE,
      PageUp: -PAGE,
    };
    const step = steps[event.key];
    if (step !== undefined) {
      event.preventDefault();
      move(step);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      if (narrow && !reading && shown) choose(shown);
      else if (shown) openResult(shown);
    } else if (event.key === 'Escape') {
      if (narrow && reading) goBack();
      else if (text) setText('');
    }
  };

  const showDetails = !narrow || reading;
  return (
    <div ref={page} className={styles.page} data-narrow={narrow || undefined}>
      <header className={styles.top}>
        <div className={styles.field}>
          <Search size={16} strokeWidth={1.8} aria-hidden />
          <input
            ref={field}
            type="text"
            role="combobox"
            aria-label={`Search ${kind}`}
            aria-expanded
            aria-controls="search-results"
            aria-autocomplete="list"
            aria-activedescendant={selected && detail ? rowId(selected) : undefined}
            autoComplete="off"
            spellCheck={false}
            placeholder={PLACEHOLDERS[kind]}
            value={text}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={onKeyDown}
          />
          {text ? (
            <IconButton
              label="Clear"
              keys="Esc"
              size="sm"
              onClick={() => {
                setText('');
                field.current?.focus();
              }}
            >
              <X size={14} strokeWidth={1.8} />
            </IconButton>
          ) : null}
        </div>
        <div className={styles.bar}>
          <div className={styles.tabs} role="tablist" aria-label="What to search">
            {HUB_KINDS.map((option) => (
              <button
                key={option}
                type="button"
                role="tab"
                aria-selected={kind === option}
                onClick={() => {
                  showKind(option);
                  field.current?.focus();
                }}
              >
                {KIND_NAMES[option]}
              </button>
            ))}
          </div>
          {kind === 'papers' ? null : (
            <Select
              label="Order"
              value={filters[kind].sort}
              options={SORTS}
              onChange={(sort) => setFilters({ sort: sort as HubSort })}
            />
          )}
        </div>
        <Filters kind={kind} />
      </header>
      <div className={styles.body}>
        <div
          className={styles.list}
          style={narrow ? undefined : { width: listWidth }}
          hidden={narrow && reading}
        >
          <ResultList
            key={kind}
            found={found}
            selected={selected}
            hidden={narrow && reading}
            onExpand={() => setExpanded(place)}
          />
        </div>
        {narrow ? null : (
          <Splitter
            orientation="vertical"
            size={listWidth}
            direction={1}
            onResize={setListWidth}
            label="Resize results"
          />
        )}
        {showDetails ? (
          <div ref={details} className={styles.details}>
            {trail.length || narrow ? (
              <div className={styles.back}>
                <Button onClick={goBack}>
                  <ArrowLeft size={13} strokeWidth={1.8} />
                  Back
                </Button>
              </div>
            ) : null}
            {shown ? (
              <DetailView
                key={`${shown.kind} ${shown.from} ${shown.id}`}
                detail={shown}
                entries={found.entries}
              />
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
