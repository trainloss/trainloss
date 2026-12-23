import type { ReactNode } from 'react';
import styles from './SideList.module.css';
import { tip } from './Tooltip';

/** A side view's body, with icon actions placed in the view's header. */
export function SideView({ actions, children }: { actions?: ReactNode; children: ReactNode }) {
  return (
    <div className={styles.view}>
      {actions ? <div className={styles.actions}>{actions}</div> : null}
      {children}
    </div>
  );
}

/** A list in a side view without a title of its own. */
export function List({ children }: { children: ReactNode }) {
  return <ul className={styles.list}>{children}</ul>;
}

/** A titled list in a side view. */
export function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className={styles.section}>
      <h3 className={styles.sectionTitle}>{title}</h3>
      <ul className={styles.list}>{children}</ul>
    </section>
  );
}

/** A row that opens something, with an optional detail on the right. */
export function Item({
  name,
  detail,
  title,
  onOpen,
  onContextMenu,
}: {
  name: string;
  detail?: string;
  title?: string;
  onOpen(): void;
  /** Offers what else can be done with the item. */
  onContextMenu?(): void;
}) {
  return (
    <li>
      <button
        type="button"
        className={styles.item}
        {...tip(title ?? name, { overflow: !title || title === name })}
        onClick={onOpen}
        onContextMenu={
          onContextMenu
            ? (event) => {
                event.preventDefault();
                onContextMenu();
              }
            : undefined
        }
      >
        <span className={styles.name}>{name}</span>
        {detail ? <span className={styles.detail}>{detail}</span> : null}
      </button>
    </li>
  );
}
