// API client and shared fabric identity. The app only talks to the local Pinnal API.

async function call(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = body?.detail?.errors?.join("; ") || body?.detail || `${r.status} ${r.statusText}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return body;
}

export const api = {
  health: () => call("/api/health"),
  query: (query) => call("/api/query", { method: "POST", body: JSON.stringify({ query }) }),
  match: (spec) => call("/api/match", { method: "POST", body: JSON.stringify({ spec }) }),
  fabrics: () => call("/api/fabrics"),
  fabric: (id) => call(`/api/fabrics/${encodeURIComponent(id)}`),
};

// Each fabric: a dye chip colour (never the only identifier: names and line styles carry it too),
// a short quality code like a mill header card, and its knit for the swatch drawing.
// `tag` is the one-word label for chart line ends, where space is tight.
export const FABRIC_LOOK = {
  polyester_interlock_170: { dye: "#243c8f", code: "PES-IL-170", knit: "interlock", short: "Polyester interlock", tag: "Polyester" },
  cotton_jersey_180: { dye: "#e3a21a", code: "CO-SJ-180", knit: "jersey", short: "Cotton jersey", tag: "Cotton" },
  cotton_elastane_200: { dye: "#c2362b", code: "CO/EL-SJ-200", knit: "jersey", short: "Cotton-elastane", tag: "Elastane" },
  cotton_elastane_rib_220: { dye: "#2e7d4f", code: "CO/EL-RIB-220", knit: "rib", short: "1x1 rib", tag: "Rib" },
  cotton_pique_200: { dye: "#6d4c9f", code: "CO-PQ-200", knit: "pique", short: "Cotton pique", tag: "Pique" },
  cotton_poly_fleece_300: { dye: "#8d5a2b", code: "CO/PES-FL-300", knit: "fleece", short: "Fleece", tag: "Fleece" },
  cotton_elastane_french_terry_340: { dye: "#c2577a", code: "CO/EL-FT-340", knit: "terry", short: "French terry", tag: "Terry" },
  cotton_modal_jersey_160: { dye: "#2a9d8f", code: "CO/CMD-SJ-160", knit: "jersey", short: "Cotton-modal", tag: "Modal" },
  polyester_elastane_jersey_180: { dye: "#5c7a1f", code: "PES/EL-SJ-180", knit: "jersey", short: "Poly-elastane", tag: "Poly-EL" },
};

// Identity for any fabric, including one added to the catalogue without a FABRIC_LOOK entry:
// a stable dye picked from the id, a code built from GSM, and the display name.
const SPARE_DYES = ["#4a6fa5", "#a5634a", "#4aa57a", "#a54a8c", "#8ca54a", "#4a9aa5"];
export function look(id, fabric) {
  if (FABRIC_LOOK[id]) return FABRIC_LOOK[id];
  const h = [...id].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
  const name = fabric?.display_name ?? id.replaceAll("_", " ");
  return { dye: SPARE_DYES[h % SPARE_DYES.length], code: fabric?.gsm ? `${fabric.gsm} GSM` : id, knit: "jersey",
           short: name, tag: name.split(/[\s-]/)[0] };
}

export const PROPERTY_LABEL = {
  moisture_wicking: "moisture wicking",
  quick_dry: "quick dry",
  absorbency: "absorbency",
  stretch: "stretch",
  softness: "softness",
  breathability: "breathability",
  warmth: "warmth",
  durability: "durability",
};

export const END_USE_LABEL = {
  sportswear: "Sportswear",
  everyday: "Everyday wear",
  fitted_stretch: "Fitted / stretch",
  loungewear: "Loungewear",
  base_layer: "Base layer",
  uniform: "Uniform / workwear",
  unspecified: "Not stated",
};

export const SAMPLE_QUERIES = [
  "I need a sweat-resistant fabric for sportswear",
  "Soft, stretchy fabric for fitted everyday tees",
  "Basic breathable cotton tee, no polyester",
  "What fabric should I use?",
];

export function fibreText(fibre) {
  return Object.entries(fibre).map(([k, v]) => `${v}% ${k}`).join(", ");
}
