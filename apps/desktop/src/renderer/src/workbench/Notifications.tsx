import { X } from 'lucide-react';
import { useNotifications } from '../state/notifications';
import { IconButton } from '../ui/IconButton';
import styles from './Notifications.module.css';

export function Notifications() {
  const items = useNotifications((state) => state.items);
  const dismiss = useNotifications((state) => state.dismiss);

  return (
    <div className={styles.stack} aria-live="polite">
      {items.map((item) => (
        <div
          key={item.id}
          role={item.kind === 'error' ? 'alert' : 'status'}
          className={styles.toast}
          data-kind={item.kind}
        >
          <span className={styles.message}>{item.message}</span>
          {item.action ? (
            <button
              type="button"
              className={styles.action}
              onClick={() => {
                dismiss(item.id);
                item.action?.run();
              }}
            >
              {item.action.label}
            </button>
          ) : null}
          <IconButton label="Dismiss" size="sm" onClick={() => dismiss(item.id)}>
            <X size={14} strokeWidth={1.8} />
          </IconButton>
        </div>
      ))}
    </div>
  );
}
