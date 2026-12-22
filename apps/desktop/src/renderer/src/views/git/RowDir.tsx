import styles from './Git.module.css';

/**
 * The folder beside a file's name. The box runs right to left so that a long path is cut at
 * its start; the text inside keeps its own direction, or .github would end in its dot.
 */
export function RowDir({ dir }: { dir: string }) {
  return (
    <span className={styles.rowDir}>
      <bdi>{dir}</bdi>
    </span>
  );
}
