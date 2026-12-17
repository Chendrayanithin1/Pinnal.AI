// Authored line icons: 16px grid, 1.6 stroke, round caps. One family across the workspace.
const base = { width: 16, height: 16, viewBox: "0 0 16 16", fill: "none", stroke: "currentColor",
  strokeWidth: 1.6, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true };

export const Chevron = ({ open }) => (
  <svg {...base} style={{ transform: open ? "rotate(90deg)" : "none", transition: "transform 160ms cubic-bezier(0.16,1,0.3,1)" }}>
    <path d="M6 3.5 10.5 8 6 12.5" />
  </svg>
);

// Cusick drape: a disc with cloth falling in folds
export const DrapeIcon = () => (
  <svg {...base}><path d="M5 5.5h6M8 5.5 3 13M8 5.5l5 7.5M5.5 13l1-2.5 1.5 2.5 1.5-2.5 1 2.5" /></svg>
);
// strip pulled from both ends
export const StretchIcon = () => (
  <svg {...base}><path d="M5.5 5.5h5v5h-5zM1.5 8h2.5M12 8h2.5M2.8 6.6 1.5 8l1.3 1.4M13.2 6.6 14.5 8l-1.3 1.4" /></svg>
);
// a drop spreading into rings
export const WickIcon = () => (
  <svg {...base}><path d="M8 2.5c1.8 2.3 2.7 3.9 2.7 5.1a2.7 2.7 0 0 1-5.4 0c0-1.2.9-2.8 2.7-5.1Z" /><path d="M2.5 12.5c1.5 1 3.4 1.5 5.5 1.5s4-.5 5.5-1.5" /></svg>
);
// parameter table
export const SourcesIcon = () => (
  <svg {...base}><path d="M2.5 3.5h11v9h-11zM2.5 6.5h11M2.5 9.5h11M6.5 6.5v6" /></svg>
);
export const SendIcon = () => (
  <svg {...base}><path d="M2.5 8h9M8 4l4 4-4 4" /></svg>
);
export const PanelIcon = () => (
  <svg {...base}><path d="M2.5 3h11v10h-11zM2.5 9.5h11" /></svg>
);

export const TEST_ICON = { drape: DrapeIcon, stretch: StretchIcon, wicking: WickIcon, sources: SourcesIcon };
