import { safeStorage } from 'electron';
import { isSecretKey, SECRET_KEYS, type NamedSecret, type SecretKey } from '@shared/settings';
import { JsonStore } from './json-store';

/**
 * API keys and tokens, encrypted with the operating system's credential store through
 * Electron's safeStorage. Values never leave the main process.
 */
const store = new JsonStore<Partial<Record<string, string>>>('secrets', {});

function encryptionAvailable(): boolean {
  if (!safeStorage.isEncryptionAvailable()) return false;
  // On Linux without a keyring, safeStorage falls back to a fixed key, which is not
  // real protection.
  if (process.platform === 'linux' && safeStorage.getSelectedStorageBackend() === 'basic_text') {
    return false;
  }
  return true;
}

export async function secretStatus(): Promise<Record<NamedSecret, boolean>> {
  const stored = await store.read();
  const status = {} as Record<NamedSecret, boolean>;
  for (const key of SECRET_KEYS) status[key] = typeof stored[key] === 'string';
  return status;
}

export async function hasSecret(key: SecretKey): Promise<boolean> {
  return typeof (await store.read())[key] === 'string';
}

export async function setSecret(key: string, value: string | null): Promise<void> {
  if (!isSecretKey(key)) throw new Error(`Unknown secret: ${key}`);
  if (value === null || value.trim() === '') {
    await store.update((secrets) => {
      const next = { ...secrets };
      delete next[key];
      return next;
    });
    return;
  }
  if (!encryptionAvailable()) {
    throw new Error('Encrypted storage is not available on this system');
  }
  const encrypted = safeStorage.encryptString(value.trim()).toString('base64');
  await store.update((secrets) => ({ ...secrets, [key]: encrypted }));
}

/** For use inside the main process only. */
export async function readSecret(key: SecretKey): Promise<string | null> {
  const encrypted = (await store.read())[key];
  if (!encrypted || !encryptionAvailable()) return null;
  try {
    return safeStorage.decryptString(Buffer.from(encrypted, 'base64'));
  } catch {
    return null;
  }
}
