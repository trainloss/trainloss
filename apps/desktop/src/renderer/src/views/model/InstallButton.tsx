import { useState } from 'react';
import { invoke } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';

/**
 * Installs packages a feature reported missing into the engine's interpreter. The message
 * above it names the packages.
 */
export function InstallButton({
  packages,
  onInstalled,
}: {
  packages: string[];
  onInstalled?: () => void;
}) {
  const [installing, setInstalling] = useState(false);
  if (!packages.length) return null;

  const install = async () => {
    setInstalling(true);
    try {
      if (await invoke('engine:install', packages)) onInstalled?.();
    } catch (error) {
      notifyError(error);
    } finally {
      setInstalling(false);
    }
  };

  return (
    <Button disabled={installing} onClick={() => void install()}>
      {installing ? 'Installing' : 'Install'}
    </Button>
  );
}
