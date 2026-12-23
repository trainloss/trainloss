export { formatBytes } from '@shared/format';

/** A count with thousands separators: 60,688,528. */
export const count = (value: number) => value.toLocaleString('en-US');
