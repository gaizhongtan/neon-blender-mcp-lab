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
  location: Vec3; // Blender metric Z-up [X, Y, Z]
  target: Vec3;   // Blender metric Z-up [X, Y, Z]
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
 * clamping effective aspect >= 1.30 so narrow mobile viewports never clip outer stations.
 */
export function lensMmToVerticalFov(lensMm: number, aspect: number): number {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 16 / 9;
  const effectiveAspect = Math.max(safeAspect, 1.3);
  const sensorHeightMm = 36.0 / effectiveAspect;
  const fovRad = 2 * Math.atan(sensorHeightMm / (2 * Math.max(lensMm, 12)));
  return THREE.MathUtils.clamp(THREE.MathUtils.radToDeg(fovRad), 18, 60);
}

export const CAMERA_PRESETS: readonly CameraPresetConfig[] = [
  {
    id: 'hero_wide',
    label: 'Hero Wide (4-Station)',
    shortLabel: 'Hero Wide',
    group: 'bench',
    location: [0.0, -1.95, 0.42],
    target: [0.0, 0.0, 0.21],
    lensMm: 35,
    notes: 'Default symmetrical wide framing showing all 4 elements & both G-5000 HV PSUs',
  },
  {
    id: 'triptych_maxres',
    label: 'Triptych (C · H₂ · Ne)',
    shortLabel: 'Triptych',
    group: 'bench',
    location: [0.18, -1.05, 0.3],
    target: [0.18, 0.0, 0.22],
    lensMm: 50,
    notes: 'Matches S14 triptych framing across Carbon, Hydrogen, and Neon',
  },
  {
    id: 'argon_closeup',
    label: 'Argon Closeup',
    shortLabel: 'Argon',
    group: 'bench',
    location: [-0.54, -0.62, 0.24],
    target: [-0.54, 0.0, 0.22],
    lensMm: 65,
    notes: 'Argon Plücker tube + brass HV socket',
  },
  {
    id: 'carbon_closeup',
    label: 'Carbon Closeup',
    shortLabel: 'Carbon',
    group: 'bench',
    location: [-0.18, -0.62, 0.24],
    target: [-0.18, 0.0, 0.22],
    lensMm: 65,
    notes: 'Carbon Tirrill burner + C₂ cone & soot flame',
  },
  {
    id: 'hydrogen_closeup',
    label: 'Hydrogen Closeup',
    shortLabel: 'Hydrogen',
    group: 'bench',
    location: [0.18, -0.62, 0.24],
    target: [0.18, 0.0, 0.22],
    lensMm: 65,
    notes: 'Hydrogen Tirrill burner + slender sapphire flame',
  },
  {
    id: 'neon_closeup',
    label: 'Neon Closeup',
    shortLabel: 'Neon',
    group: 'bench',
    location: [0.54, -0.62, 0.24],
    target: [0.54, 0.0, 0.22],
    lensMm: 65,
    notes: 'Neon Plücker tube + brass HV socket',
  },
  {
    id: 'overhead',
    label: 'Overhead Blueprint',
    shortLabel: 'Overhead',
    group: 'bench',
    location: [0.0, -0.15, 1.55],
    target: [0.0, 0.05, 0.05],
    lensMm: 35,
    notes: '4-row grid inspection (tape / stands / PSUs / rear brass valves)',
  },
  // 19 3D Storyboard Shot Cameras (S01–S19)
  {
    id: 'S01',
    label: 'S01 · Argon Tape',
    shortLabel: 'S01',
    group: 'shot',
    location: [-0.54, -0.34, 0.08],
    target: [-0.54, -0.15, 0.01],
    lensMm: 80,
    notes: 'Macro low angle on Argon masking tape',
  },
  {
    id: 'S02',
    label: 'S02 · Left G-5000 PSU',
    shortLabel: 'S02',
    group: 'shot',
    location: [-0.69, -0.32, 0.1],
    target: [-0.84, 0.04, 0.07],
    lensMm: 75,
    notes: 'Tight 3/4 macro on CH.1 toggle & amethyst jewel',
  },
  {
    id: 'S03',
    label: 'S03 · Argon HV Socket',
    shortLabel: 'S03',
    group: 'shot',
    location: [-0.54, -0.3, 0.2],
    target: [-0.54, 0.0, 0.21],
    lensMm: 85,
    notes: 'Extreme macro on Argon socket & breakdown arc',
  },
  {
    id: 'S04',
    label: 'S04 · Argon Reveal',
    shortLabel: 'S04',
    group: 'shot',
    location: [-0.52, -0.98, 0.26],
    target: [-0.56, 0.0, 0.21],
    lensMm: 48,
    notes: 'Full Argon tube + Left PSU + unlit Carbon edge',
  },
  {
    id: 'S05',
    label: 'S05 · Carbon Tape',
    shortLabel: 'S05',
    group: 'shot',
    location: [-0.18, -0.35, 0.08],
    target: [-0.18, -0.17, 0.01],
    lensMm: 80,
    notes: 'Macro on stacked Carbon + (CH₄) tape strips',
  },
  {
    id: 'S06',
    label: 'S06 · Carbon GAS Valve',
    shortLabel: 'S06',
    group: 'shot',
    location: [-0.1, 0.06, 0.16],
    target: [-0.18, 0.34, 0.05],
    lensMm: 75,
    notes: 'High 3/4 macro on rear brass GAS turret',
  },
  {
    id: 'S07',
    label: 'S07 · Carbon Base & Knob',
    shortLabel: 'S07',
    group: 'shot',
    location: [-0.08, -0.26, 0.08],
    target: [-0.18, 0.0, 0.06],
    lensMm: 85,
    notes: 'Macro on H-4000 / TIRRILL USA & needle wheel',
  },
  {
    id: 'S08',
    label: 'S08 · Carbon Nozzle Flame',
    shortLabel: 'S08',
    group: 'shot',
    location: [-0.18, -0.36, 0.22],
    target: [-0.18, 0.0, 0.23],
    lensMm: 75,
    notes: 'Macro on crown, C₂ cyan cone & golden plume',
  },
  {
    id: 'S09',
    label: 'S09 · 3-Station (Ar · C · H₂)',
    shortLabel: 'S09',
    group: 'shot',
    location: [-0.18, -1.08, 0.29],
    target: [-0.18, 0.0, 0.22],
    lensMm: 48,
    notes: 'Medium-wide Argon + Carbon + unlit Hydrogen',
  },
  {
    id: 'S10',
    label: 'S10 · Hydrogen Tape',
    shortLabel: 'S10',
    group: 'shot',
    location: [0.18, -0.34, 0.08],
    target: [0.18, -0.15, 0.01],
    lensMm: 80,
    notes: 'Macro on Hydrogen tape strip',
  },
  {
    id: 'S11',
    label: 'S11 · Hydrogen GAS Valve',
    shortLabel: 'S11',
    group: 'shot',
    location: [0.24, 0.06, 0.16],
    target: [0.18, 0.34, 0.05],
    lensMm: 75,
    notes: 'Macro on Hydrogen rear brass GAS turret',
  },
  {
    id: 'S12',
    label: 'S12 · Hydrogen Burner',
    shortLabel: 'S12',
    group: 'shot',
    location: [0.24, -0.44, 0.16],
    target: [0.18, 0.0, 0.14],
    lensMm: 70,
    notes: 'Portrait showing open air collar, spud jet & heat bluing',
  },
  {
    id: 'S13',
    label: 'S13 · Hydrogen Ignition',
    shortLabel: 'S13',
    group: 'shot',
    location: [0.18, -0.35, 0.22],
    target: [0.18, 0.0, 0.22],
    lensMm: 75,
    notes: 'Macro on crown, starting vortex & pale blue flame',
  },
  {
    id: 'S14',
    label: 'S14 · Triptych (C · H₂ · Ne)',
    shortLabel: 'S14',
    group: 'shot',
    location: [0.18, -1.08, 0.29],
    target: [0.18, 0.0, 0.22],
    lensMm: 48,
    notes: 'Carbon + Hydrogen + UNLIT clear glass Neon',
  },
  {
    id: 'S15',
    label: 'S15 · Neon Tape',
    shortLabel: 'S15',
    group: 'shot',
    location: [0.54, -0.34, 0.08],
    target: [0.54, -0.15, 0.01],
    lensMm: 80,
    notes: 'Macro on Neon tape strip',
  },
  {
    id: 'S16',
    label: 'S16 · Right G-5000 PSU',
    shortLabel: 'S16',
    group: 'shot',
    location: [0.69, -0.32, 0.1],
    target: [0.84, 0.04, 0.07],
    lensMm: 75,
    notes: 'Tight 3/4 macro on CH.4 toggle & ruby jewel',
  },
  {
    id: 'S17',
    label: 'S17 · Neon HV Socket',
    shortLabel: 'S17',
    group: 'shot',
    location: [0.54, -0.3, 0.2],
    target: [0.54, 0.0, 0.21],
    lensMm: 85,
    notes: 'Extreme macro on Neon socket & crimson breakdown arc',
  },
  {
    id: 'S18',
    label: 'S18 · Neon Reveal',
    shortLabel: 'S18',
    group: 'shot',
    location: [0.52, -0.98, 0.26],
    target: [0.56, 0.0, 0.21],
    lensMm: 48,
    notes: 'Hydrogen + Neon + Right G-5000 PSU',
  },
  {
    id: 'S19',
    label: 'S19 · Finale Wide Dolly',
    shortLabel: 'S19',
    group: 'shot',
    location: [0.0, -2.18, 0.44],
    target: [0.0, 0.0, 0.2],
    lensMm: 36,
    notes: 'Full symmetrical 4-element finale framing',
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
