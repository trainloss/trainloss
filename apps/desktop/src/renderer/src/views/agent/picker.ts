import {
  AUTO_PERCENT,
  contextLine,
  type AgentChoice,
  type ContextSize,
  type ConversationMode,
} from '@shared/agent';
import {
  connectionModel,
  connectionTitle,
  SERVICES,
  type Connection,
  type ModelChoice,
} from '@shared/connections';
import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';

type Models = ModelChoice[] | 'loading' | { error: string } | undefined;

/** How a model shows in the composer: its listed name, or the id the service takes. */
export function modelName(connection: Connection, model: string, models: Models): string {
  const id = model || connectionModel(connection);
  // Claude Code's own choice, which it names "Default (recommended)".
  if (!id || id === 'default') return 'Default model';
  if (Array.isArray(models)) {
    const listed = models.find((entry) => entry.id === id);
    if (listed) return listed.name;
  }
  return id === 'default' ? 'Default model' : id;
}

/** Why a connection cannot run yet, or null when it can. */
export function notReady(connection: Connection): string | null {
  switch (connection.status) {
    case 'ready':
      return null;
    case 'signing-in':
      return 'Signing in';
    case 'missing-cli':
      return `${SERVICES[connection.service].cli?.name ?? 'Its program'} is not installed`;
    case 'error':
      return 'Could not check it';
    default:
      return SERVICES[connection.service].kind === 'subscription'
        ? 'Signed out'
        : SERVICES[connection.service].kind === 'api-key'
          ? 'No API key'
          : 'No base URL';
  }
}

/** The picker as a native menu: each connection with its models in a submenu. */
export function pickerMenu(
  connections: Connection[],
  current: Connection | null,
  choice: AgentChoice,
  models: Record<string, Models>,
): (MenuItemSpec | typeof MENU_SEPARATOR)[] {
  const items: (MenuItemSpec | typeof MENU_SEPARATOR)[] = connections.map((connection) => {
    const title = connectionTitle(connection);
    const why = notReady(connection);
    if (why) return { id: `none:${connection.id}`, label: `${title} (${why})`, enabled: false };
    const isCurrent = current?.id === connection.id;
    const list = models[connection.id];
    const own = connectionModel(connection);
    const submenu: (MenuItemSpec | typeof MENU_SEPARATOR)[] = [
      {
        id: pickId(connection.id, ''),
        label:
          own && own !== 'default' ? `Default (${modelName(connection, '', list)})` : 'Default',
        checked: isCurrent && !choice.model,
      },
    ];
    if (Array.isArray(list) && list.length) {
      submenu.push(MENU_SEPARATOR);
      for (const model of list) {
        submenu.push({
          id: pickId(connection.id, model.id),
          label: model.name === model.id ? model.id : `${model.name}`,
          checked: isCurrent && choice.model === model.id,
        });
      }
    } else if (list === 'loading' || list === undefined) {
      submenu.push(MENU_SEPARATOR, { id: 'loading', label: 'Loading models…', enabled: false });
    } else if (!Array.isArray(list)) {
      submenu.push(MENU_SEPARATOR, { id: 'error', label: 'Could not list models', enabled: false });
    }
    if (
      isCurrent &&
      choice.model &&
      Array.isArray(list) &&
      !list.some((model) => model.id === choice.model)
    ) {
      submenu.push(MENU_SEPARATOR, {
        id: pickId(connection.id, choice.model),
        label: choice.model,
        checked: true,
      });
    }
    return { id: `menu:${connection.id}`, label: isCurrent ? `${title}  ✓` : title, submenu };
  });
  if (items.length) items.push(MENU_SEPARATOR);
  items.push({ id: 'manage', label: 'Manage connections…' });
  return items;
}

export function pickId(connectionId: string, model: string): string {
  return `pick:${JSON.stringify([connectionId, model])}`;
}

export function readPick(id: string): AgentChoice | null {
  if (!id.startsWith('pick:')) return null;
  try {
    const [connectionId, model] = JSON.parse(id.slice(5)) as [string, string];
    return { connectionId, model };
  } catch {
    return null;
  }
}

/** The share of the window, 0 to 100, or null when the window is unknown. */
export function percentOf(size: ContextSize | null): number | null {
  if (!size?.window) return null;
  return Math.min(100, Math.round((size.tokens / size.window) * 100));
}

/** The percent at which the conversation's limit applies in this mode. */
export function limitFor(mode: ConversationMode, askPercent: number): number | null {
  if (mode === 'auto') return AUTO_PERCENT;
  if (mode === 'ask') return askPercent;
  return null;
}

/** The meter's tooltip. */
export function meterTitle(
  size: ContextSize | null,
  limit: number | null,
  mode: ConversationMode,
): string {
  if (!size) return 'The context size shows after the first reply';
  const line = contextLine(size);
  if (limit === null) return `${line}. Auto conversations is off.`;
  return mode === 'auto'
    ? `${line}. A new conversation starts with a handoff at ${limit}%.`
    : `${line}. You choose what happens at ${limit}%.`;
}
