import type { ReactNode, SVGProps } from 'react';

/** Small line icons drawn on a 24-unit grid, in the same stroke style as the mark. */
function Icon({ children, ...props }: SVGProps<SVGSVGElement> & { children: ReactNode }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="16"
      height="16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      {...props}
    >
      {children}
    </svg>
  );
}

export function IconDownload() {
  return (
    <Icon>
      <path d="M12 4v11m-4.5-4.5L12 15l4.5-4.5M5 19.5h14" />
    </Icon>
  );
}

export function IconArrowRight() {
  return (
    <Icon>
      <path d="M5 12h14m-5.5-5.5L19 12l-5.5 5.5" />
    </Icon>
  );
}

export function IconChevronRight() {
  return (
    <Icon width="12" height="12">
      <path d="m9 5 7 7-7 7" />
    </Icon>
  );
}

export function IconFolderPlus() {
  return (
    <Icon>
      <path d="M3.5 7.5v10a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-8a2 2 0 0 0-2-2h-6.2l-2-2.5H5.5a2 2 0 0 0-2 2.5Z" />
      <path d="M12 11v5.5M9.25 13.75h5.5" />
    </Icon>
  );
}

export function IconLossChart() {
  return (
    <Icon>
      <path d="M3.5 3.5v17h17" />
      <path d="M7.5 6.5c1 5 2.8 8 5.6 9.2 1.8.8 3.8 1 6.4 1" />
    </Icon>
  );
}

export function IconLayers() {
  return (
    <Icon>
      <path d="m12 3.5 8.5 4.5-8.5 4.5L3.5 8Z" />
      <path d="m3.5 12 8.5 4.5 8.5-4.5M3.5 16l8.5 4.5 8.5-4.5" />
    </Icon>
  );
}

export function IconMonitor() {
  return (
    <Icon width="14" height="14">
      <rect x="3" y="4.5" width="18" height="12" rx="2" />
      <path d="M8.5 20h7M12 16.5V20" />
    </Icon>
  );
}

export function IconSun() {
  return (
    <Icon width="14" height="14">
      <circle cx="12" cy="12" r="3.75" />
      <path d="M12 2.75v2m0 14.5v2M2.75 12h2m14.5 0h2M5.45 5.45l1.4 1.4m10.3 10.3 1.4 1.4m0-13.1-1.4 1.4M6.85 17.15l-1.4 1.4" />
    </Icon>
  );
}

export function IconMoon() {
  return (
    <Icon width="14" height="14">
      <path d="M19.5 14.5A7.75 7.75 0 0 1 9.5 4.5a7.75 7.75 0 1 0 10 10Z" />
    </Icon>
  );
}
