// The field colour scale, shared by every physics field Pinnal paints (drape drop, wicking
// saturation). Perceptually uniform (viridis), so equal steps in value look like equal steps
// in colour on a projector, and it stays readable in greyscale.
export const FIELD_STOPS = [
  "#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725",
];

const RGB = FIELD_STOPS.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255));

// t in [0, 1] -> [r, g, b] in [0, 1]
export function fieldColor(t) {
  const x = Math.min(1, Math.max(0, t)) * (RGB.length - 1);
  const i = Math.min(RGB.length - 2, Math.floor(x));
  const f = x - i;
  return RGB[i].map((c, k) => c + (RGB[i + 1][k] - c) * f);
}

export const FIELD_GRADIENT = `linear-gradient(to top, ${FIELD_STOPS.join(", ")})`;

// Shared drape-drop scale (mm), the same for every fabric so the colours compare directly.
export const DROP_MAX_MM = 80;
