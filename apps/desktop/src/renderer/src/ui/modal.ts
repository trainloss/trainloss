/** Whether a window such as Settings is open over the workbench, which then waits for it. */
export function modalOpen(): boolean {
  return document.querySelector('[aria-modal="true"]') !== null;
}
