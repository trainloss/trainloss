import { paperPdf } from '@trainloss/models';
import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';
import { paperKey, parsePaperKey, type PdfSource } from '@shared/papers';
import { basename } from '../../lib/paths';
import { papersOfSource, paperRef, useCustomModels } from '../../state/custom-models';
import { useEditors } from '../../state/editors';

/** A paper or PDF the user can attach to a message, from what is open. */
export interface PaperChoice {
  id: string;
  label: string;
  source: PdfSource;
  title: string;
  readable: boolean;
}

function short(text: string, length = 70): string {
  return text.length > length ? `${text.slice(0, length - 1)}…` : text;
}

/**
 * What the attach menu offers: the PDFs open in tabs, then the papers behind the model in
 * the active tab (or the last model tab), introduced first.
 */
export function paperChoices(): {
  pdfs: PaperChoice[];
  model: string | null;
  papers: PaperChoice[];
} {
  const { tabs, activeId } = useEditors.getState();
  const pdfs: PaperChoice[] = [];
  for (const tab of tabs) {
    if (tab.input.kind === 'file' && tab.input.path.toLowerCase().endsWith('.pdf')) {
      const title = basename(tab.input.path);
      pdfs.push({
        id: `file:${tab.input.path}`,
        label: title,
        source: { kind: 'file', path: tab.input.path },
        title,
        readable: true,
      });
    } else if (tab.input.kind === 'paper') {
      const ref = parsePaperKey(tab.input.key);
      if (ref) {
        pdfs.push({
          id: `paper:${tab.input.key}`,
          label: short(tab.input.title),
          source: { kind: 'paper', ref },
          title: tab.input.title,
          readable: true,
        });
      }
    }
  }

  const active = tabs.find((tab) => tab.id === activeId);
  const modelTab =
    active?.input.kind === 'model'
      ? active
      : [...tabs].reverse().find((tab) => tab.input.kind === 'model');
  const found = modelTab?.input.kind === 'model' ? papersOfSource(modelTab.input.source) : null;
  const papers: PaperChoice[] = [];
  if (found) {
    const customs = useCustomModels.getState().models;
    const owner = customs.find((model) => model.id === found.owner) ?? null;
    for (const paper of [...found.papers.introduced, ...found.papers.foundations]) {
      const ref = paperRef(paper.id, found.owner);
      const kept = owner?.kept.includes(paper.id) ?? false;
      papers.push({
        id: `paper:${paperKey(ref)}`,
        label: short(`${paper.title} (${paper.year})`),
        source: { kind: 'paper', ref },
        title: paper.title,
        // A model entry's paper may be a copy kept from the user's PDF.
        readable: kept || Boolean(paperPdf(paper)),
      });
    }
  }
  return { pdfs, model: modelTab?.title ?? null, papers };
}

/** The attach menu, from the choices. */
export function paperMenu(
  choices: ReturnType<typeof paperChoices>,
): (MenuItemSpec | typeof MENU_SEPARATOR)[] {
  const items: (MenuItemSpec | typeof MENU_SEPARATOR)[] = [];
  if (choices.pdfs.length) {
    items.push({ id: 'pdfs', label: 'Open PDFs', enabled: false });
    items.push(...choices.pdfs.map((choice) => ({ id: choice.id, label: choice.label })));
  }
  if (choices.papers.length) {
    if (items.length) items.push(MENU_SEPARATOR);
    items.push({ id: 'papers', label: `Papers behind ${choices.model}`, enabled: false });
    items.push(
      ...choices.papers.map((choice) => ({
        id: choice.id,
        label: choice.readable ? choice.label : `${choice.label}, no open copy`,
        enabled: choice.readable,
      })),
    );
  }
  if (!items.length) {
    items.push({ id: 'none', label: 'Open a model or a PDF to attach its papers', enabled: false });
  }
  return items;
}
