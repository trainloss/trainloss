import { create } from 'zustand';
import { persist } from 'zustand/middleware';

export type SideView = 'explorer' | 'git' | 'models' | 'datasets' | 'runs';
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
  /**
   * Views showing their own Agent tab, such as an open model. While one is on screen the
   * agent opens there instead of in a column of its own. Not saved.
   */
  agentDocks: number;
  /** Width of the side panel beside an open model. */
  modelPanelWidth: number;
  /** Width of the results beside the details on the Search page. */
  searchListWidth: number;
  showSideView(view: SideView): void;
  /** Shows a view, or hides the side bar when that view is already open. */
  toggleSideView(view: SideView): void;
  toggleSide(): void;
  setSideWidth(width: number): void;
  showPanel(view: PanelView): void;
  togglePanel(): void;
  setPanelHeight(height: number): void;
  toggleAgent(): void;
  showAgent(visible: boolean): void;
  setAgentWidth(width: number): void;
  /** Registers a view with an Agent tab; call the returned function when it closes. */
  dockAgent(): () => void;
  setModelPanelWidth(width: number): void;
  setSearchListWidth(width: number): void;
}

export const SIDE_LIMITS = { min: 180, max: 520 } as const;
export const PANEL_LIMITS = { min: 120, max: 640 } as const;
export const AGENT_LIMITS = { min: 280, max: 640 } as const;
export const MODEL_PANEL_LIMITS = { min: 280, max: 640 } as const;
export const SEARCH_LIST_LIMITS = { min: 260, max: 720 } as const;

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
      agentDocks: 0,
      modelPanelWidth: 340,
      searchListWidth: 400,

      showSideView: (view) => set({ sideView: view, sideVisible: true }),
      toggleSideView(view) {
        const { sideView, sideVisible, showSideView } = get();
        if (view === sideView && sideVisible) set({ sideVisible: false });
        else showSideView(view);
      },
      toggleSide: () => set((state) => ({ sideVisible: !state.sideVisible })),
      setSideWidth: (width) => set({ sideWidth: clamp(width, SIDE_LIMITS) }),
      showPanel: (view) => set({ panelView: view, panelVisible: true }),
      togglePanel: () => set((state) => ({ panelVisible: !state.panelVisible })),
      setPanelHeight: (height) => set({ panelHeight: clamp(height, PANEL_LIMITS) }),
      toggleAgent: () => set((state) => ({ agentVisible: !state.agentVisible })),
      showAgent: (visible) => set({ agentVisible: visible }),
      setAgentWidth: (width) => set({ agentWidth: clamp(width, AGENT_LIMITS) }),
      setModelPanelWidth: (width) => set({ modelPanelWidth: clamp(width, MODEL_PANEL_LIMITS) }),
      setSearchListWidth: (width) => set({ searchListWidth: clamp(width, SEARCH_LIST_LIMITS) }),
      dockAgent() {
        set((state) => ({ agentDocks: state.agentDocks + 1 }));
        let docked = true;
        return () => {
          if (!docked) return;
          docked = false;
          set((state) => ({ agentDocks: Math.max(0, state.agentDocks - 1) }));
        };
      },
    }),
    {
      name: 'trainloss.layout',
      version: 1,
      partialize: ({ agentDocks: _docks, ...saved }) => saved,
    },
  ),
);
