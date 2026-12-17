import {
  Braces,
  File,
  FileCode,
  FileImage,
  FileText,
  Folder,
  FolderOpen,
  NotebookText,
  Package,
  Settings2,
  Table,
} from 'lucide-react';
import { extension } from '../../lib/paths';

const CODE = new Set([
  'py',
  'pyi',
  'ts',
  'tsx',
  'js',
  'mjs',
  'cjs',
  'rs',
  'go',
  'c',
  'cc',
  'cpp',
  'h',
  'cu',
  'sh',
  'ps1',
]);
const DATA = new Set(['csv', 'tsv', 'parquet', 'arrow', 'jsonl']);
const WEIGHTS = new Set(['safetensors', 'bin', 'pt', 'pth', 'ckpt', 'gguf', 'npy', 'npz']);
const CONFIG = new Set(['toml', 'yaml', 'yml', 'ini', 'cfg', 'lock']);
const TEXT = new Set(['md', 'txt', 'rst']);
const IMAGE = new Set(['png', 'jpg', 'jpeg', 'gif', 'svg', 'webp']);

const SIZE = 16;
const STROKE = 1.6;

export function FileIcon({
  name,
  kind,
  open,
}: {
  name: string;
  kind: 'file' | 'directory';
  open?: boolean;
}) {
  if (kind === 'directory') {
    return open ? (
      <FolderOpen size={SIZE} strokeWidth={STROKE} />
    ) : (
      <Folder size={SIZE} strokeWidth={STROKE} />
    );
  }
  const ext = extension(name);
  if (ext === 'ipynb') return <NotebookText size={SIZE} strokeWidth={STROKE} />;
  if (ext === 'json') return <Braces size={SIZE} strokeWidth={STROKE} />;
  if (CODE.has(ext)) return <FileCode size={SIZE} strokeWidth={STROKE} />;
  if (DATA.has(ext)) return <Table size={SIZE} strokeWidth={STROKE} />;
  if (WEIGHTS.has(ext)) return <Package size={SIZE} strokeWidth={STROKE} />;
  if (CONFIG.has(ext)) return <Settings2 size={SIZE} strokeWidth={STROKE} />;
  if (TEXT.has(ext)) return <FileText size={SIZE} strokeWidth={STROKE} />;
  if (IMAGE.has(ext)) return <FileImage size={SIZE} strokeWidth={STROKE} />;
  return <File size={SIZE} strokeWidth={STROKE} />;
}
