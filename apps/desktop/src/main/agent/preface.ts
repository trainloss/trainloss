import type { AgentContext, AgentReference } from '@shared/agent';
import { isPaperRef, paperKey } from '@shared/papers';

const MAX_REFERENCES = 20;

function title(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim().slice(0, 300) : null;
}

/** The context the window sent with a message, keeping only what is well formed. */
export function readContext(raw: unknown): AgentContext {
  const context = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const active = context['activeFile'];
  const references: AgentReference[] = [];
  for (const entry of Array.isArray(context['references']) ? context['references'] : []) {
    if (!entry || typeof entry !== 'object' || references.length >= MAX_REFERENCES) continue;
    const reference = entry as Record<string, unknown>;
    const name = title(reference['title']);
    if (!name) continue;
    if (reference['kind'] === 'paper' && isPaperRef(reference['ref'])) {
      references.push({ kind: 'paper', ref: reference['ref'], title: name });
    } else if (
      reference['kind'] === 'pdf' &&
      typeof reference['path'] === 'string' &&
      /\.pdf$/i.test(reference['path'])
    ) {
      references.push({ kind: 'pdf', path: reference['path'], title: name });
    }
  }
  return { activeFile: typeof active === 'string' ? active : null, references };
}

/** What goes ahead of the user's message: the open file and the papers they refer to. */
export function messagePreface(context: AgentContext): string {
  const lines: string[] = [];
  if (context.activeFile) lines.push(`Open file: ${context.activeFile}`);
  const references = context.references ?? [];
  if (references.length) {
    lines.push('Papers the user refers to (read them with read_paper):');
    for (const reference of references) {
      lines.push(
        reference.kind === 'paper'
          ? `- ${reference.title} (paper: ${paperKey(reference.ref)})`
          : `- ${reference.title} (PDF: ${reference.path})`,
      );
    }
  }
  return lines.length ? `${lines.join('\n')}\n\n` : '';
}
