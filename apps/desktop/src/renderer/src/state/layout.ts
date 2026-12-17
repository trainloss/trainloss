import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type SideView = 'explorer' | 'models' | 'datasets' | 'runs';
export type PanelView = 'terminal' | 'output';

interface LayoutState {
  sideView: SideView;
  sideVisible: boolean;
  sideWidth: number;
  panelView: PanelView;
  panelVisible: boolean;
  panelHeight: number;
  agentVisible: boolean;
  agentWidth: number;
  showSideView(view: SideView): void;
  toggleSide(): void;
  setSideWidth(width: number): void;
  showPanel(view: PanelView): void;
  togglePanel(): void;
  setPanelHeight(height: number): void;
  toggleAgent(): void;
  setAgentWidth(width: number): void;
}

export const SIDE_LIMITS = { min: 180, max: 520 } as const;
export const PANEL_LIMITS = { min: 120, max: 640 } as const;
export const AGENT_LIMITS = { min: 280, max: 640 } as const;

const clamp = (value: number, limits: { min: number; max: number }) =>
  Math.min(limits.max, Math.max(limits.min, Math.round(value)));

export const useLayout = create<LayoutState>()(
  persist(
    (set, get) => ({
      sideView: 'explorer',
      sideVisible: true,
      sideWidth: 260,
      panelView: 'terminal',
      panelVisible: false,
      panelHeight: 240,
      agentVisible: false,
      agentWidth: 380,

      showSideView(view) {
        const { sideView, sideVisible } = get();
        if (view === sideView && sideVisible) set({ sideVisible: false });
        else set({ sideView: view, sideVisible: true });
      },
      toggleSide: () => set((state) => ({ sideVisible: !state.sideVisible })),
      setSideWidth: (width) => set({ sideWidth: clamp(width, SIDE_LIMITS) }),
      showPanel: (view) => set({ panelView: view, panelVisible: true }),
      togglePanel: () => set((state) => ({ panelVisible: !state.panelVisible })),
      setPanelHeight: (height) => set({ panelHeight: clamp(height, PANEL_LIMITS) }),
      toggleAgent: () => set((state) => ({ agentVisible: !state.agentVisible })),
      setAgentWidth: (width) => set({ agentWidth: clamp(width, AGENT_LIMITS) }),
    }),
    { name: 'trainloss.layout', version: 1 },
  ),
);
