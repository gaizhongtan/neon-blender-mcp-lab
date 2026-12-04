export type StoryboardAct =
  | 'Act 1: Argon'
  | 'Act 2: Carbon'
  | 'Act 3: Hydrogen'
  | 'Act 4: Neon'
  | 'Act 5: Finale'
  | 'End Card';

export type ShotAccent = 'argon' | 'carbon' | 'hydrogen' | 'neon' | 'finale' | 'brand';

export interface StoryboardShot {
  id: string;
  act: StoryboardAct;
  element: ShotAccent;
  accentHex: string;
  startFrame: number;
  endFrame: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  cameraPreset: string | null;
  isHeroPlate: boolean;
  title: string;
  framing: string;
  visualDescription: string;
  audioCue: string;
}

export const FILM_FPS = 24;
export const FILM_TOTAL_FRAMES = 840;
export const FILM_DURATION_SEC = 35.0;

export const HERO_PLATE_SHOT_IDS = [
  'S02',
  'S04',
  'S08',
  'S12',
  'S14',
  'S16',
  'S18',
  'S19',
  'S20',
] as const;

export type HeroPlateShotId = (typeof HERO_PLATE_SHOT_IDS)[number];

/**
 * Exact 20-shot storyboard from Gemini Elements 3D: Gemini 4 Neon (24.0 fps, f000–f839, 35.00 s).
 */
export const STORYBOARD_SHOTS: readonly StoryboardShot[] = [
  {
    id: 'S01',
    act: 'Act 1: Argon',
    element: 'argon',
    accentHex: '#8a6bff',
    startFrame: 0,
    endFrame: 40,
    startSec: 0.0,
    endSec: 1.71,
    durationSec: 1.71,
    cameraPreset: 'S01',
    isHeroPlate: false,
    title: 'Argon Tape Label',
    framing: 'Macro low-angle shallow DOF',
    visualDescription:
      'Hand-torn crepe tape "Argon" in crisp shallow-DOF focus on dark satin epoxy bench; blurred cast-iron hex base & brass valve behind.',
    audioCue: 'Quiet dark ambient low harmonic drone (-40 -> -30 dBFS)',
  },
  {
    id: 'S02',
    act: 'Act 1: Argon',
    element: 'argon',
    accentHex: '#8a6bff',
    startFrame: 41,
    endFrame: 74,
    startSec: 1.71,
    endSec: 3.12,
    durationSec: 1.42,
    cameraPreset: 'S02',
    isHeroPlate: true,
    title: 'Left G-5000 HV Switch',
    framing: 'Tight 3/4 macro Left G-5000 PSU (CH. 1)',
    visualDescription:
      'Tight 3/4 macro on CH. 1 — ARGON (Ar) TUBE · 4.2 Torr PSU; chrome toggle flips UP (f065–f070) and amethyst jewel lights bright lavender-white.',
    audioCue: 'Crisp metallic toggle CLACK + transformer hum (-28 -> -26 dBFS)',
  },
  {
    id: 'S03',
    act: 'Act 1: Argon',
    element: 'argon',
    accentHex: '#8a6bff',
    startFrame: 75,
    endFrame: 113,
    startSec: 3.12,
    endSec: 4.75,
    durationSec: 1.62,
    cameraPreset: 'S03',
    isHeroPlate: false,
    title: 'Argon Breakdown Arc',
    framing: 'Extreme macro Argon HV socket & cathode',
    visualDescription:
      'Extreme macro on Argon brass HV socket & lower borosilicate tube; jagged white-violet breakdown sparks (f078–f085) rise into striated blue-violet plasma.',
    audioCue: 'HV electrical ZAP/CRACKLE (-21.9 dBFS peak at 3.5s) -> 60 Hz hum',
  },
  {
    id: 'S04',
    act: 'Act 1: Argon',
    element: 'argon',
    accentHex: '#8a6bff',
    startFrame: 114,
    endFrame: 148,
    startSec: 4.75,
    endSec: 6.21,
    durationSec: 1.46,
    cameraPreset: 'S04',
    isHeroPlate: true,
    title: 'Argon Station Reveal',
    framing: 'Medium reveal (Argon + unlit Carbon)',
    visualDescription:
      'Full constricted Argon Plücker tube glowing electric blue-violet; Left HV PSU active with arched leads; unlit Carbon burner right; bokeh amber/red-capped glassware top-left.',
    audioCue: 'Steady 60 Hz HV electrical hum (-24.7 dBFS)',
  },
  {
    id: 'S05',
    act: 'Act 2: Carbon',
    element: 'carbon',
    accentHex: '#ff9e2c',
    startFrame: 149,
    endFrame: 184,
    startSec: 6.21,
    endSec: 7.71,
    durationSec: 1.5,
    cameraPreset: 'S05',
    isHeroPlate: false,
    title: 'Carbon (CH₄) Tape',
    framing: 'Macro low-angle shallow DOF',
    visualDescription:
      'Stacked double torn crepe tape "Carbon" + "(CH₄)" sharp in foreground; blurred Tirrill base & brass thumbscrew behind.',
    audioCue: 'Quiet dark-lab bed + distant hum (-33 dBFS)',
  },
  {
    id: 'S06',
    act: 'Act 2: Carbon',
    element: 'carbon',
    accentHex: '#ff9e2c',
    startFrame: 185,
    endFrame: 212,
    startSec: 7.71,
    endSec: 8.88,
    durationSec: 1.17,
    cameraPreset: 'S06',
    isHeroPlate: false,
    title: 'Carbon GAS Turret',
    framing: 'Macro high 3/4 Carbon rear GAS valve',
    visualDescription:
      'High 3/4 macro on Carbon rear brass GAS turret; tapered lever rotates 90° CCW from 9 o’clock (closed) to 6 o’clock (open, inline with clamped black hose).',
    audioCue: 'Metallic brass valve turn + initial gas HISS (-28.4 dBFS at 8.0s)',
  },
  {
    id: 'S07',
    act: 'Act 2: Carbon',
    element: 'carbon',
    accentHex: '#ff9e2c',
    startFrame: 213,
    endFrame: 241,
    startSec: 8.88,
    endSec: 10.08,
    durationSec: 1.21,
    cameraPreset: 'S07',
    isHeroPlate: false,
    title: 'Tirrill H-4000 Needle Knob',
    framing: 'Macro Tirrill base (H-4000 / TIRRILL USA)',
    visualDescription:
      'Macro on cast-iron H-4000 / TIRRILL USA base & diamond-knurled brass needle-valve wheel rotating ~35° CCW; partially closed air-intake collar above.',
    audioCue: 'Fine brass screw click/turn + rising gas hiss (-32 -> -29 dBFS)',
  },
  {
    id: 'S08',
    act: 'Act 2: Carbon',
    element: 'carbon',
    accentHex: '#ff9e2c',
    startFrame: 242,
    endFrame: 266,
    startSec: 10.08,
    endSec: 11.12,
    durationSec: 1.04,
    cameraPreset: 'S08',
    isHeroPlate: true,
    title: 'Carbon C₂ Cone & Soot Flame',
    framing: 'Macro Carbon slotted crown & blued barrel',
    visualDescription:
      'Slotted stabilizer crown stays unlit for 5-frame gas latency (f242–f246), then erupts into electric cyan-turquoise C₂ Swan cone + billowing luminous yellow-orange soot flame.',
    audioCue: 'Dramatic ignition WHOOSH + turbulent flame roar (-17.0 dBFS peak at 10.5s)',
  },
  {
    id: 'S09',
    act: 'Act 2: Carbon',
    element: 'carbon',
    accentHex: '#ff9e2c',
    startFrame: 267,
    endFrame: 308,
    startSec: 11.12,
    endSec: 12.88,
    durationSec: 1.75,
    cameraPreset: 'S09',
    isHeroPlate: false,
    title: 'Argon + Carbon Reveal',
    framing: 'Medium-wide 3-station reveal',
    visualDescription:
      'Medium-wide 3-station framing: Argon (violet) + Carbon (tall flickering yellow-orange flame, cyan base, faint smoke wisp) + unlit Hydrogen burner right.',
    audioCue: 'Layered flame roar + Argon 60 Hz hum (-20 to -23 dBFS)',
  },
  {
    id: 'S10',
    act: 'Act 3: Hydrogen',
    element: 'hydrogen',
    accentHex: '#5c9dff',
    startFrame: 309,
    endFrame: 344,
    startSec: 12.88,
    endSec: 14.38,
    durationSec: 1.5,
    cameraPreset: 'S10',
    isHeroPlate: false,
    title: 'Hydrogen Tape Label',
    framing: 'Macro low-angle shallow DOF',
    visualDescription:
      'Hand-torn crepe tape "Hydrogen" sharp in foreground; blurred Tirrill base & brass thumbscrew behind.',
    audioCue: 'Quiet dark-lab bed (-31 dBFS)',
  },
  {
    id: 'S11',
    act: 'Act 3: Hydrogen',
    element: 'hydrogen',
    accentHex: '#5c9dff',
    startFrame: 345,
    endFrame: 369,
    startSec: 14.38,
    endSec: 15.42,
    durationSec: 1.04,
    cameraPreset: 'S11',
    isHeroPlate: false,
    title: 'Hydrogen GAS Turret',
    framing: 'Macro top-front Hydrogen rear GAS valve',
    visualDescription:
      'Top-front macro on Hydrogen rear brass GAS valve; lever rotates smoothly 90° CCW from 9 o’clock to 6 o’clock feeding clamped rubber hose.',
    audioCue: 'Brass valve turn + crisp high-pressure H₂ hiss (-28.1 dBFS at 14.5s)',
  },
  {
    id: 'S12',
    act: 'Act 3: Hydrogen',
    element: 'hydrogen',
    accentHex: '#5c9dff',
    startFrame: 370,
    endFrame: 399,
    startSec: 15.42,
    endSec: 16.67,
    durationSec: 1.25,
    cameraPreset: 'S12',
    isHeroPlate: true,
    title: 'Hydrogen Burner Portrait',
    framing: 'Medium-close portrait Hydrogen Tirrill burner',
    visualDescription:
      'Full portrait of Hydrogen Tirrill burner: H-4000 / TIRRILL USA base, fully OPEN air collar exposing conical brass spud jet, cobalt/magenta/gold heat-tempered barrel.',
    audioCue: 'Rising pressurized H₂ jet hiss (-31 -> -29 dBFS)',
  },
  {
    id: 'S13',
    act: 'Act 3: Hydrogen',
    element: 'hydrogen',
    accentHex: '#5c9dff',
    startFrame: 400,
    endFrame: 423,
    startSec: 16.67,
    endSec: 17.67,
    durationSec: 1.0,
    cameraPreset: 'S13',
    isHeroPlate: false,
    title: 'Hydrogen Vortex & Flame',
    framing: 'Macro Hydrogen stabilizer crown',
    visualDescription:
      'Ignites with buoyant translucent pale-blue starting vortex ring (f405) over sharp laminar inner cone, settling into slender low-luminosity sapphire-blue flame.',
    audioCue: 'Sharp crisp H₂ ignition WHOOSH + high-pitched jet hiss (-20.1 dBFS at 17.0s)',
  },
  {
    id: 'S14',
    act: 'Act 3: Hydrogen',
    element: 'hydrogen',
    accentHex: '#5c9dff',
    startFrame: 424,
    endFrame: 464,
    startSec: 17.67,
    endSec: 19.38,
    durationSec: 1.71,
    cameraPreset: 'S14',
    isHeroPlate: true,
    title: 'Triptych (Unlit Neon)',
    framing: 'Medium-wide 3-station triptych',
    visualDescription:
      'Medium-wide 3-station shot: Carbon (luminous orange/cyan) + Hydrogen (slender translucent pale blue) + UNLIT dark clear borosilicate Neon tube catching crisp rim highlights.',
    audioCue: 'Combined dual-flame roar/hiss (-21 to -22 dBFS)',
  },
  {
    id: 'S15',
    act: 'Act 4: Neon',
    element: 'neon',
    accentHex: '#ff3520',
    startFrame: 465,
    endFrame: 499,
    startSec: 19.38,
    endSec: 20.83,
    durationSec: 1.46,
    cameraPreset: 'S15',
    isHeroPlate: false,
    title: 'Neon Tape Label',
    framing: 'Macro low-angle shallow DOF',
    visualDescription:
      'Hand-torn crepe tape "Neon" sharp in foreground; blurred hex base & brass valve behind.',
    audioCue: 'Quiet dark-lab bed (-31 dBFS)',
  },
  {
    id: 'S16',
    act: 'Act 4: Neon',
    element: 'neon',
    accentHex: '#ff3520',
    startFrame: 500,
    endFrame: 530,
    startSec: 20.83,
    endSec: 22.12,
    durationSec: 1.29,
    cameraPreset: 'S16',
    isHeroPlate: true,
    title: 'Right G-5000 HV Switch',
    framing: 'Tight 3/4 macro Right G-5000 PSU (CH. 4)',
    visualDescription:
      'Tight 3/4 macro on CH. 4 — NEON (Ne) TUBE · 5.5 Torr PSU; chrome toggle flips UP and faceted ruby jewel lights warm neon orange-amber.',
    audioCue: 'Crisp toggle CLACK + transformer buzz (-25.0 dBFS at 21.5s)',
  },
  {
    id: 'S17',
    act: 'Act 4: Neon',
    element: 'neon',
    accentHex: '#ff3520',
    startFrame: 531,
    endFrame: 571,
    startSec: 22.12,
    endSec: 23.83,
    durationSec: 1.71,
    cameraPreset: 'S17',
    isHeroPlate: false,
    title: 'Neon Breakdown Filament',
    framing: 'Extreme macro Neon HV socket & cathode',
    visualDescription:
      'Extreme macro on Neon brass HV socket & lower glass tube; jagged white-peach vertical breakdown arc (f536–f545) expands into fiery crimson/vermilion striated plasma.',
    audioCue: 'Sharp HV arc ZAP/CRACKLE (-19.5 dBFS at 22.5s) -> 60 Hz hum',
  },
  {
    id: 'S18',
    act: 'Act 4: Neon',
    element: 'neon',
    accentHex: '#ff3520',
    startFrame: 572,
    endFrame: 603,
    startSec: 23.83,
    endSec: 25.17,
    durationSec: 1.33,
    cameraPreset: 'S18',
    isHeroPlate: true,
    title: 'Neon Station Reveal',
    framing: 'Medium reveal (Hydrogen + Neon + Right PSU)',
    visualDescription:
      'Hydrogen (pale blue flame) + Neon (intense fiery crimson-orange discharge tube) + Right G-5000 PSU active + warm bokeh glassware top-right.',
    audioCue: 'Layered flames + dual 60 Hz HV hum (-22.6 dBFS)',
  },
  {
    id: 'S19',
    act: 'Act 5: Finale',
    element: 'finale',
    accentHex: '#c8a256',
    startFrame: 604,
    endFrame: 714,
    startSec: 25.17,
    endSec: 29.79,
    durationSec: 4.62,
    cameraPreset: 'S19',
    isHeroPlate: true,
    title: '4-Element Hero Dolly-Out',
    framing: 'Wide symmetrical slow dolly-out + fade f696–f714',
    visualDescription:
      'Wide symmetrical slow dolly-out showing ALL FOUR active elements (Argon, Carbon, Hydrogen, Neon), both G-5000 PSUs, 4 brass valves, all tape labels, rich 4-color bench reflections; smooth fade to black (f696–f714).',
    audioCue: 'Full 4-element soundscape (-19.7 dBFS peak), fading smoothly from 29.0s',
  },
  {
    id: 'S20',
    act: 'End Card',
    element: 'brand',
    accentHex: '#1d4bb3',
    startFrame: 715,
    endFrame: 839,
    startSec: 29.79,
    endSec: 35.0,
    durationSec: 5.21,
    cameraPreset: null,
    isHeroPlate: true,
    title: 'Gemini 4 Neon End Card',
    framing: '2D motion-graphics brand card + fade-out',
    visualDescription:
      'Fade-in (29.79–30.25s) to radiant royal-blue cobalt gradient (#1d4bb3), 4-color Gemini sparkle (✦) reveals & locks left of white "Gemini 4 Neon" wordmark, fading cleanly to black (34.25–35.00s).',
    audioCue: 'Warm resonant musical chord swell (-22.2 dBFS at 30.5s) -> silence',
  },
];

export function findShotForFrame(frame: number): StoryboardShot {
  const clamped = Math.max(0, Math.min(FILM_TOTAL_FRAMES - 1, Math.floor(frame)));
  for (const shot of STORYBOARD_SHOTS) {
    if (clamped >= shot.startFrame && clamped <= shot.endFrame) {
      return shot;
    }
  }
  return STORYBOARD_SHOTS[STORYBOARD_SHOTS.length - 1];
}

export function findShotForTime(sec: number): StoryboardShot {
  const frame = Math.max(0, Math.min(FILM_TOTAL_FRAMES - 1, Math.floor((sec + 1e-4) * FILM_FPS)));
  return findShotForFrame(frame);
}

export function formatSeconds(sec: number): string {
  const clamped = Math.max(0, Number.isFinite(sec) ? sec : 0);
  return `${clamped.toFixed(2).padStart(5, '0')}s`;
}

export function formatFrameBadge(frame: number): string {
  const clamped = Math.max(0, Math.min(FILM_TOTAL_FRAMES - 1, Math.floor(frame)));
  return `f${String(clamped).padStart(3, '0')}`;
}
