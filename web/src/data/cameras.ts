import * as THREE from 'three';

export type Vec3 = readonly [number, number, number];

export type CameraPresetId =
  | 'hero_wide'
  | 'triptych_maxres'
  | 'argon_closeup'
  | 'carbon_closeup'
  | 'hydrogen_closeup'
  | 'neon_closeup'
  | 'overhead'
  | 'S01'
  | 'S02'
  | 'S03'
  | 'S04'
  | 'S05'
  | 'S06'
  | 'S07'
  | 'S08'
  | 'S09'
  | 'S10'
  | 'S11'
  | 'S12'
  | 'S13'
  | 'S14'
  | 'S15'
  | 'S16'
  | 'S17'
  | 'S18'
  | 'S19';

export interface CameraPresetConfig {
  id: CameraPresetId;
  label: string;
  shortLabel: string;
  group: 'bench' | 'shot';
  location: Vec3; // Blender metric Z-up [X, Y, Z] — synced 1:1 with scene_builder/animation.py
  target: Vec3; // Blender metric Z-up [X, Y, Z]
  lensMm: number;
  notes: string;
}

/**
 * Convert Blender metric Z-up (+X right, +Y back, +Z up)
 * to Three.js Y-up (+X right, +Y up, +Z front), matching glTF 2.0 export_yup=True.
 */
export function blToThree(v: Vec3): THREE.Vector3 {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

/**
 * Convert full-frame 36mm horizontal lens focal length into Three.js vertical FOV degrees,
 * matching Blender's exact 36mm horizontal sensor fit on 16:9 while safely guarding narrow panes.
 */
export function lensMmToVerticalFov(lensMm: number, aspect: number): number {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 16 / 9;
  const effectiveAspect = Math.max(safeAspect, 1.25);
  const sensorHeightMm = 36.0 / effectiveAspect;
  const fovRad = 2 * Math.atan(sensorHeightMm / (2 * Math.max(lensMm, 12)));
  return THREE.MathUtils.clamp(THREE.MathUtils.radToDeg(fovRad), 12, 65);
}

/**
 * Canonical 26 camera presets synchronized 1:1 with `scene_builder/animation.py`
 * (`NAMED_CAMERA_PRESETS` + `SHOT_SPECS` hero-frame poses) for pixel-accurate Split Compare.
 */
export const CAMERA_PRESETS: readonly CameraPresetConfig[] = [
  {
    id: 'hero_wide',
    label: 'Hero Wide (4-Station)',
    shortLabel: 'Hero Wide',
    group: 'bench',
    location: [0.0, -2.22, 0.385],
    target: [0.0, 0.02, 0.235],
    lensMm: 42,
    notes: 'Default symmetrical wide framing showing all 4 elements & both G-5000 HV PSUs',
  },
  {
    id: 'triptych_maxres',
    label: 'Triptych (C · H₂ · Ne)',
    shortLabel: 'Triptych',
    group: 'bench',
    location: [0.18, -1.46, 0.305],
    target: [0.18, 0.0, 0.215],
    lensMm: 50,
    notes: 'Matches S14 triptych framing across Carbon, Hydrogen, and Neon',
  },
  {
    id: 'argon_closeup',
    label: 'Argon Closeup',
    shortLabel: 'Argon',
    group: 'bench',
    location: [-0.72, -0.94, 0.255],
    target: [-0.5, 0.0, 0.215],
    lensMm: 65,
    notes: 'Argon Plücker tube + brass HV socket',
  },
  {
    id: 'carbon_closeup',
    label: 'Carbon Closeup',
    shortLabel: 'Carbon',
    group: 'bench',
    location: [-0.18, -1.06, 0.315],
    target: [-0.18, 0.0, 0.315],
    lensMm: 65,
    notes: 'Carbon Tirrill burner + C₂ cone & soot flame',
  },
  {
    id: 'hydrogen_closeup',
    label: 'Hydrogen Closeup',
    shortLabel: 'Hydrogen',
    group: 'bench',
    location: [0.18, -0.92, 0.335],
    target: [0.18, 0.0, 0.335],
    lensMm: 65,
    notes: 'Hydrogen Tirrill burner + slender sapphire flame',
  },
  {
    id: 'neon_closeup',
    label: 'Neon Closeup',
    shortLabel: 'Neon',
    group: 'bench',
    location: [0.72, -0.94, 0.255],
    target: [0.5, 0.0, 0.215],
    lensMm: 65,
    notes: 'Neon Plücker tube + brass HV socket',
  },
  {
    id: 'overhead',
    label: 'Overhead Blueprint',
    shortLabel: 'Overhead',
    group: 'bench',
    location: [0.0, -0.26, 2.55],
    target: [0.0, 0.12, 0.05],
    lensMm: 35,
    notes: '4-row grid inspection (tape / stands / PSUs / rear brass valves)',
  },
  // 19 3D Storyboard Shot Cameras (S01–S19) — exact Blender animation.py poses
  {
    id: 'S01',
    label: 'S01 · Argon Tape',
    shortLabel: 'S01',
    group: 'shot',
    location: [-0.55, -0.362, 0.077],
    target: [-0.54, -0.152, 0.0045],
    lensMm: 62,
    notes: 'Macro low angle on Argon masking tape',
  },
  {
    id: 'S02',
    label: 'S02 · Left G-5000 PSU',
    shortLabel: 'S02',
    group: 'shot',
    location: [-0.583, -0.362, 0.135],
    target: [-0.826, -0.014, 0.112],
    lensMm: 48,
    notes: '23° 3/4 macro on CH.1 plaque, bat-handle toggle & diamond-cut amethyst jewel (f072)',
  },
  {
    id: 'S03',
    label: 'S03 · Argon HV Socket',
    shortLabel: 'S03',
    group: 'shot',
    location: [-0.516, -0.385, 0.246],
    target: [-0.54, 0.0, 0.239],
    lensMm: 50,
    notes: 'Macro on Argon HV socket & fractal forked breakdown arcs (f080)',
  },
  {
    id: 'S04',
    label: 'S04 · Argon Reveal',
    shortLabel: 'S04',
    group: 'shot',
    location: [-0.528, -1.208, 0.27],
    target: [-0.544, 0.02, 0.222],
    lensMm: 38,
    notes: 'Full Argon striated plasma tube + Left PSU + bokeh glassware (f132)',
  },
  {
    id: 'S05',
    label: 'S05 · Carbon Tape',
    shortLabel: 'S05',
    group: 'shot',
    location: [-0.188, -0.38, 0.083],
    target: [-0.18, -0.17, 0.0045],
    lensMm: 62,
    notes: 'Macro on stacked hand-torn Carbon + (CH₄) tape strips',
  },
  {
    id: 'S06',
    label: 'S06 · Carbon GAS Valve',
    shortLabel: 'S06',
    group: 'shot',
    location: [-0.107, 0.139, 0.198],
    target: [-0.188, 0.327, 0.063],
    lensMm: 65,
    notes: 'High 3/4 macro on rear brass GAS turret',
  },
  {
    id: 'S07',
    label: 'S07 · Carbon Base & Knob',
    shortLabel: 'S07',
    group: 'shot',
    location: [-0.005, -0.262, 0.127],
    target: [-0.145, -0.016, 0.047],
    lensMm: 52,
    notes: 'Macro on H-4000 / TIRRILL USA emboss & needle wheel',
  },
  {
    id: 'S08',
    label: 'S08 · Carbon Nozzle Flame',
    shortLabel: 'S08',
    group: 'shot',
    location: [-0.165, -0.682, 0.318],
    target: [-0.18, 0.0, 0.323],
    lensMm: 40,
    notes: 'Macro on crown, volumetric C₂ cyan cone & golden-orange soot flame (f262)',
  },
  {
    id: 'S09',
    label: 'S09 · 3-Station (Ar · C · H₂)',
    shortLabel: 'S09',
    group: 'shot',
    location: [-0.18, -1.18, 0.281],
    target: [-0.18, 0.0, 0.215],
    lensMm: 38,
    notes: 'Medium-wide Argon + Carbon + unlit Hydrogen',
  },
  {
    id: 'S10',
    label: 'S10 · Hydrogen Tape',
    shortLabel: 'S10',
    group: 'shot',
    location: [0.17, -0.388, 0.083],
    target: [0.18, -0.152, 0.0045],
    lensMm: 56,
    notes: 'Macro on Hydrogen hand-torn tape strip',
  },
  {
    id: 'S11',
    label: 'S11 · Hydrogen GAS Valve',
    shortLabel: 'S11',
    group: 'shot',
    location: [0.232, 0.139, 0.207],
    target: [0.172, 0.327, 0.063],
    lensMm: 65,
    notes: 'Macro on Hydrogen rear brass GAS turret',
  },
  {
    id: 'S12',
    label: 'S12 · Hydrogen Burner',
    shortLabel: 'S12',
    group: 'shot',
    location: [0.201, -0.538, 0.139],
    target: [0.185, 0.0, 0.121],
    lensMm: 38,
    notes: 'Portrait showing open air collar, brass spud jet & heat-tempered steel (f386)',
  },
  {
    id: 'S13',
    label: 'S13 · Hydrogen Ignition',
    shortLabel: 'S13',
    group: 'shot',
    location: [0.202, -0.55, 0.288],
    target: [0.18, 0.0, 0.3],
    lensMm: 46,
    notes: 'Macro on crown, volumetric starting vortex ring & pale blue flame (f405)',
  },
  {
    id: 'S14',
    label: 'S14 · Triptych (C · H₂ · Ne)',
    shortLabel: 'S14',
    group: 'shot',
    location: [0.178, -1.17, 0.284],
    target: [0.18, 0.0, 0.22],
    lensMm: 40,
    notes: 'Carbon + Hydrogen + UNLIT crystal-clear borosilicate Neon glass (f444)',
  },
  {
    id: 'S15',
    label: 'S15 · Neon Tape',
    shortLabel: 'S15',
    group: 'shot',
    location: [0.533, -0.362, 0.077],
    target: [0.54, -0.152, 0.0045],
    lensMm: 62,
    notes: 'Macro on Neon masking tape strip',
  },
  {
    id: 'S16',
    label: 'S16 · Right G-5000 PSU',
    shortLabel: 'S16',
    group: 'shot',
    location: [0.581, -0.365, 0.135],
    target: [0.826, -0.014, 0.113],
    lensMm: 48,
    notes: '23° 3/4 macro on CH.4 plaque, bat-handle toggle & diamond-cut ruby jewel (f526)',
  },
  {
    id: 'S17',
    label: 'S17 · Neon HV Socket',
    shortLabel: 'S17',
    group: 'shot',
    location: [0.517, -0.382, 0.247],
    target: [0.54, 0.0, 0.24],
    lensMm: 50,
    notes: 'Macro on Neon HV socket & fractal forked breakdown arcs (f540)',
  },
  {
    id: 'S18',
    label: 'S18 · Neon Reveal',
    shortLabel: 'S18',
    group: 'shot',
    location: [0.535, -1.205, 0.269],
    target: [0.547, 0.02, 0.223],
    lensMm: 38,
    notes: 'Hydrogen pale-blue flame + Neon fiery crimson plasma + Right PSU (f590)',
  },
  {
    id: 'S19',
    label: 'S19 · Finale Wide Dolly',
    shortLabel: 'S19',
    group: 'shot',
    location: [0.0, -1.872, 0.371],
    target: [0.0, 0.02, 0.212],
    lensMm: 30,
    notes: 'Full symmetrical 4-element darkroom finale framing (f640)',
  },
];

export const BENCH_CAMERA_PRESETS = CAMERA_PRESETS.filter((p) => p.group === 'bench');
export const SHOT_CAMERA_PRESETS = CAMERA_PRESETS.filter((p) => p.group === 'shot');

const CAMERA_MAP = new Map<string, CameraPresetConfig>(
  CAMERA_PRESETS.map((preset) => [preset.id, preset])
);

export function getCameraPreset(id: string): CameraPresetConfig {
  return CAMERA_MAP.get(id) ?? CAMERA_PRESETS[0];
}
