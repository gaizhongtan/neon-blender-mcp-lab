import * as THREE from 'three';
import type { ElementId, StationState } from '../api/client';

export interface ProceduralLabHandle {
  root: THREE.Group;
  update: (stations: Record<ElementId, StationState>, timeSec: number, dtSec: number) => void;
  dispose: () => void;
}

const PLASMA_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;

  void main() {
    vUv = uv;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewPos = -mvPos.xyz;
    vNormalView = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const PLASMA_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uIntensity;
  uniform float uVoltageFactor;
  uniform float uBreakdownPulse;
  uniform vec3 uOuterColor;
  uniform vec3 uCoreColor;

  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;

  void main() {
    vec3 viewDir = normalize(vViewPos);
    float ndotv = abs(dot(normalize(vNormalView), viewDir));
    float coreMask = pow(clamp(ndotv, 0.0, 1.0), 1.35);

    // Standing horizontal ionization striations along tube height
    float striation = 0.78 + 0.22 * sin(vUv.y * 52.0 - uTime * 4.2);
    float fineRipple = 0.92 + 0.08 * sin(vUv.y * 124.0 + uTime * 11.0);

    // Brighter pinch inside narrow central Plucker capillary (vUv.y in 0.25..0.75)
    float capillary = smoothstep(0.16, 0.34, vUv.y) * (1.0 - smoothstep(0.66, 0.84, vUv.y));
    float capillaryBoost = 1.0 + 0.85 * capillary;

    // Subtle Faraday dark space fade near cathode/anode ends
    float endFade = smoothstep(0.03, 0.14, vUv.y) * (1.0 - smoothstep(0.87, 0.98, vUv.y));

    // Brief electrical breakdown filament pulse when switched ON
    float sparkWave = sin(vUv.y * 95.0 - uTime * 38.0) * sin(vUv.x * 28.0 + uTime * 22.0);
    float sparkBoost = uBreakdownPulse * smoothstep(0.25, 0.95, abs(sparkWave)) * 2.1;

    vec3 col = mix(uOuterColor, uCoreColor, clamp(coreMask * 0.82 + capillary * 0.25 + sparkBoost * 0.4, 0.0, 1.0));
    float energy = (0.45 + 0.55 * coreMask) * striation * fineRipple * capillaryBoost * endFade;
    energy *= max(uIntensity, 0.0) * clamp(uVoltageFactor, 0.2, 2.2);
    energy += sparkBoost * endFade;

    float alpha = clamp(energy * 0.92, 0.0, 0.98);
    gl_FragColor = vec4(col * (energy * 1.45), alpha);
  }
`;

const FLAME_VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uTurbulence;
  uniform float uHeightScale;

  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;

  void main() {
    vUv = uv;
    vec3 pos = position;

    float h = clamp(vUv.y, 0.0, 1.0);
    pos.y *= mix(0.82, 1.26, clamp(uHeightScale * 0.55, 0.0, 1.0));

    float swayA = sin(uTime * 9.5 + h * 7.5) * 0.0055 * uTurbulence * h * h;
    float swayB = cos(uTime * 14.2 + h * 11.0) * 0.0038 * uTurbulence * h * h;
    pos.x += swayA;
    pos.z += swayB;

    float breathe = 1.0 + 0.07 * sin(uTime * 12.0 - h * 5.0) * uTurbulence * h;
    pos.x *= breathe;
    pos.z *= breathe;

    vec4 mvPos = modelViewMatrix * vec4(pos, 1.0);
    vViewPos = -mvPos.xyz;
    vNormalView = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const FLAME_FRAGMENT_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uIntensity;
  uniform float uTurbulence;
  uniform vec3 uBaseColor;
  uniform vec3 uMidColor;
  uniform vec3 uTipColor;

  varying vec2 vUv;
  varying vec3 vNormalView;
  varying vec3 vViewPos;

  void main() {
    float h = clamp(vUv.y, 0.0, 1.0);
    vec3 viewDir = normalize(vViewPos);
    float ndotv = abs(dot(normalize(vNormalView), viewDir));

    float flicker = 0.88 + 0.12 * sin(uTime * 18.0 - h * 13.0) * clamp(uTurbulence, 0.2, 2.5);
    float lick = 0.90 + 0.10 * cos(vUv.x * 18.84 + uTime * 9.0 - h * 8.0);

    vec3 col = mix(uBaseColor, uMidColor, smoothstep(0.08, 0.46, h));
    col = mix(col, uTipColor, smoothstep(0.50, 0.96, h));

    float baseMask = smoothstep(0.0, 0.08, h);
    float tipMask = 1.0 - smoothstep(0.56, 1.0, h);
    float radial = pow(clamp(ndotv, 0.0, 1.0), 0.75);

    float lum = baseMask * tipMask * radial * flicker * lick * max(uIntensity, 0.0);
    gl_FragColor = vec4(col * (lum * 1.65), clamp(lum * 0.92, 0.0, 0.95));
  }
`;

function createBenchRoughnessTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#525252';
    ctx.fillRect(0, 0, 512, 256);

    // Subtle organic epoxy smudges and lab bench sheen variations
    for (let i = 0; i < 95; i += 1) {
      const x = (Math.sin(i * 19.7) * 0.5 + 0.5) * 512;
      const y = (Math.cos(i * 31.3) * 0.5 + 0.5) * 256;
      const rx = 24 + ((i * 17) % 72);
      const ry = 10 + ((i * 13) % 34);
      const shade = 62 + ((i * 23) % 44);
      const grad = ctx.createRadialGradient(x, y, 2, x, y, rx);
      grad.addColorStop(0, `rgba(${shade}, ${shade}, ${shade}, 0.24)`);
      grad.addColorStop(1, 'rgba(82, 82, 82, 0)');
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(1, ry / rx);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(0, 0, rx, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 1);
  return tex;
}

function createHeatBluedBarrelTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // M8 physically grounded desaturated metallic heat-tempering oxidation LUT (bottom -> top)
    const grad = ctx.createLinearGradient(0, 256, 0, 0);
    grad.addColorStop(0.0, '#7c828b'); // brushed chrome-steel base
    grad.addColorStop(0.32, '#8a8c90');
    grad.addColorStop(0.50, '#9c8d74'); // subtle pale straw (~230 C)
    grad.addColorStop(0.64, '#8d725c'); // muted bronze (~260 C)
    grad.addColorStop(0.76, '#645c6e'); // dusty plum-violet (~280 C)
    grad.addColorStop(0.87, '#515e73'); // gunmetal slate-blue (~305 C)
    grad.addColorStop(0.95, '#464d59'); // dark oxidized crown neck
    grad.addColorStop(1.0, '#5a6069');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 256);

    // Fine lathe-turn circumferential machining micro-grooves
    ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
    for (let y = 0; y < 256; y += 3) {
      ctx.fillRect(0, y, 64, 1);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createPsuPlaqueTexture(channel: 'argon' | 'neon'): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // Brushed anodized aluminum base
    const bg = ctx.createLinearGradient(0, 0, 512, 256);
    bg.addColorStop(0, '#cfd5de');
    bg.addColorStop(0.5, '#b8c0cb');
    bg.addColorStop(1, '#c6cdd7');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, 512, 256);

    // Outer dark etched border + 4 corner rivets
    ctx.strokeStyle = '#1d222b';
    ctx.lineWidth = 6;
    ctx.strokeRect(10, 10, 492, 236);

    ctx.fillStyle = '#4e5663';
    for (const [rx, ry] of [
      [24, 24],
      [488, 24],
      [24, 232],
      [488, 232],
    ]) {
      ctx.beginPath();
      ctx.arc(rx, ry, 7, 0, Math.PI * 2);
      ctx.fill();
    }

    // Top red DANGER band
    ctx.fillStyle = '#c8261d';
    ctx.fillRect(36, 22, 440, 48);
    ctx.fillStyle = '#fff5f2';
    ctx.font = 'bold 31px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('⚡  DANGER  ⚡', 256, 47);

    // High voltage line
    ctx.fillStyle = '#141820';
    ctx.font = 'bold 24px ui-monospace, monospace';
    ctx.fillText('5,000 V AC · HIGH VOLTAGE', 256, 94);

    // Channel specification line
    ctx.fillStyle = channel === 'argon' ? '#36217a' : '#8a1b12';
    ctx.font = 'bold 21px ui-monospace, monospace';
    const chanText =
      channel === 'argon'
        ? 'CH. 1 — ARGON (Ar) TUBE · 4.2 Torr'
        : 'CH. 4 — NEON (Ne) TUBE · 5.5 Torr';
    ctx.fillText(chanText, 256, 128);

    // Manufacturer & model telemetry
    ctx.fillStyle = '#1b2029';
    ctx.font = 'bold 16px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText('CENTRAL SCIENTIFIC CO. · CHICAGO, USA', 256, 162);

    ctx.font = '600 15px ui-monospace, monospace';
    ctx.fillText(
      channel === 'argon'
        ? 'MODEL G-5000 · 60 Hz · 18 mA RMS · S/N 54-0017'
        : 'MODEL G-5000 · 60 Hz · 18 mA RMS · S/N 54-0024',
      256,
      190
    );

    ctx.fillStyle = '#3c4350';
    ctx.font = 'bold 13px ui-monospace, monospace';
    ctx.fillText('DISCONNECT BEFORE SERVICING', 256, 220);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createGasMedallionTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#c8a256';
    ctx.fillRect(0, 0, 128, 128);

    ctx.beginPath();
    ctx.arc(64, 64, 54, 0, Math.PI * 2);
    ctx.fillStyle = '#162b5c';
    ctx.fill();
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#e5c985';
    ctx.stroke();

    ctx.fillStyle = '#f3f6fc';
    ctx.font = 'bold 34px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('GAS', 64, 66);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createMaskingTapeTexture(label: string, seedOffset: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 84;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, 256, 84);

    // Jagged hand-torn crepe paper silhouette
    ctx.beginPath();
    ctx.moveTo(14, 10);
    ctx.lineTo(240, 12);
    for (let y = 12; y <= 72; y += 8) {
      const jag = Math.sin(y * 0.7 + seedOffset) * 6;
      ctx.lineTo(242 + jag, y);
    }
    ctx.lineTo(14, 74);
    for (let y = 74; y >= 10; y -= 8) {
      const jag = Math.cos(y * 0.65 + seedOffset * 1.7) * 6;
      ctx.lineTo(14 + jag, y);
    }
    ctx.closePath();

    const grad = ctx.createLinearGradient(0, 10, 0, 74);
    grad.addColorStop(0, '#ebe2c9');
    grad.addColorStop(0.5, '#e2d7b9');
    grad.addColorStop(1, '#d7caa8');
    ctx.fillStyle = grad;
    ctx.fill();

    // Subtle crepe paper wrinkle fibers
    ctx.strokeStyle = 'rgba(130, 114, 82, 0.16)';
    ctx.lineWidth = 1;
    for (let x = 22; x < 236; x += 7) {
      ctx.beginPath();
      ctx.moveTo(x, 12);
      ctx.lineTo(x + Math.sin(x + seedOffset) * 2, 72);
      ctx.stroke();
    }

    // Felt-tip handwritten black marker text
    ctx.fillStyle = '#1b1814';
    ctx.font = '600 36px "Segoe UI", "Helvetica Neue", ui-sans-serif, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.save();
    ctx.translate(128, 43);
    ctx.rotate((seedOffset % 2 === 0 ? 1 : -1) * 0.015);
    ctx.fillText(label, 0, 0);
    ctx.restore();
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildPluckerTubeProfile(radiusScale = 1.0): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.0135 * radiusScale, 0.0),
    new THREE.Vector2(0.0145 * radiusScale, 0.014),
    new THREE.Vector2(0.014 * radiusScale, 0.048),
    new THREE.Vector2(0.0082 * radiusScale, 0.072),
    new THREE.Vector2(0.0056 * radiusScale, 0.092),
    new THREE.Vector2(0.0056 * radiusScale, 0.156),
    new THREE.Vector2(0.0085 * radiusScale, 0.176),
    new THREE.Vector2(0.0142 * radiusScale, 0.198),
    new THREE.Vector2(0.0142 * radiusScale, 0.228),
    new THREE.Vector2(0.0102 * radiusScale, 0.242),
    new THREE.Vector2(0.001 * radiusScale, 0.247),
  ];
}

function buildFlameProfile(maxRadius: number, height: number): THREE.Vector2[] {
  return [
    new THREE.Vector2(0.001, 0.0),
    new THREE.Vector2(maxRadius * 0.68, height * 0.07),
    new THREE.Vector2(maxRadius * 1.0, height * 0.24),
    new THREE.Vector2(maxRadius * 0.86, height * 0.50),
    new THREE.Vector2(maxRadius * 0.54, height * 0.74),
    new THREE.Vector2(maxRadius * 0.22, height * 0.91),
    new THREE.Vector2(0.0008, height),
  ];
}

function buildInsulatorGeometry(sheds: number, height: number, radius: number): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = [new THREE.Vector2(radius * 0.72, 0)];
  const step = height / sheds;
  for (let i = 0; i < sheds; i += 1) {
    const y0 = i * step;
    pts.push(new THREE.Vector2(radius * 0.55, y0 + step * 0.18));
    pts.push(new THREE.Vector2(radius * 1.0, y0 + step * 0.48));
    pts.push(new THREE.Vector2(radius * 0.92, y0 + step * 0.72));
    pts.push(new THREE.Vector2(radius * 0.55, y0 + step * 0.92));
  }
  pts.push(new THREE.Vector2(radius * 0.42, height));
  return new THREE.LatheGeometry(pts, 20);
}

/**
 * Build the procedural 4-station dark laboratory bench matching PROJECT.md § 4 coordinates:
 * Argon (-0.54), Carbon (-0.18), Hydrogen (+0.18), Neon (+0.54),
 * flanked by mirrored G-5000 HV power supplies (±0.84, Z=-0.06, yaw=±12°),
 * rear brass GAS turrets (Z=-0.34), hand-torn masking tape labels (Z=+0.155/+0.195),
 * and bokeh laboratory glassware (Z=-0.58).
 */
export function buildProceduralLabScene(): ProceduralLabHandle {
  const root = new THREE.Group();
  root.name = 'Procedural_Gemini_Elements_Lab';

  const texturesToDispose: THREE.Texture[] = [];
  const geometriesToDispose: THREE.BufferGeometry[] = [];
  const materialsToDispose: THREE.Material[] = [];

  const trackGeo = <T extends THREE.BufferGeometry>(g: T): T => {
    geometriesToDispose.push(g);
    return g;
  };
  const trackMat = <T extends THREE.Material>(m: T): T => {
    materialsToDispose.push(m);
    return m;
  };
  const trackTex = <T extends THREE.Texture>(t: T): T => {
    texturesToDispose.push(t);
    return t;
  };

  // Shared PBR Materials
  const benchRoughTex = trackTex(createBenchRoughnessTexture());
  const barrelBlueTex = trackTex(createHeatBluedBarrelTexture());
  const gasMedallionTex = trackTex(createGasMedallionTexture());

  const matBench = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#0c0f17'),
      roughness: 0.28,
      roughnessMap: benchRoughTex,
      metalness: 0.04,
      clearcoat: 0.42,
      clearcoatRoughness: 0.2,
    })
  );

  const matDarkWall = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#06080e'),
      roughness: 0.88,
      metalness: 0.04,
    })
  );

  const matWallBatten = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#0d121c'),
      roughness: 0.82,
      metalness: 0.06,
    })
  );

  const matCastIron = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#252a34'),
      roughness: 0.68,
      metalness: 0.58,
    })
  );

  const matBrass = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#c8a256'),
      roughness: 0.26,
      metalness: 0.9,
    })
  );

  const matBrassDark = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#9a7a3a'),
      roughness: 0.36,
      metalness: 0.86,
    })
  );

  const matChrome = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#d2dae6'),
      roughness: 0.14,
      metalness: 0.96,
    })
  );

  const matSteelBlued = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#ffffff'),
      map: barrelBlueTex,
      roughness: 0.24,
      metalness: 0.9,
    })
  );

  const matRubber = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#14161c'),
      roughness: 0.82,
      metalness: 0.06,
    })
  );

  const matPhenolic = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#5a1e1a'),
      roughness: 0.42,
      metalness: 0.12,
    })
  );

  const matPsuChassis = trackMat(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color('#1a202b'),
      roughness: 0.62,
      metalness: 0.42,
    })
  );

  const matWhitePorcelain = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#e6e2d8'),
      roughness: 0.14,
      metalness: 0.02,
      clearcoat: 0.88,
      clearcoatRoughness: 0.1,
    })
  );

  const matMaroonPorcelain = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#5e1920'),
      roughness: 0.16,
      metalness: 0.04,
      clearcoat: 0.88,
      clearcoatRoughness: 0.12,
    })
  );

  const matGlass = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#d9ecff'),
      roughness: 0.05,
      metalness: 0.02,
      ior: 1.47,
      reflectivity: 0.95,
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
      side: THREE.DoubleSide,
    })
  );

  const matAmberGlass = trackMat(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#6a3512'),
      roughness: 0.12,
      metalness: 0.02,
      transparent: true,
      opacity: 0.72,
      clearcoat: 0.85,
    })
  );

  // 1. Benchtop, Chamfer Lip, Backsplash & Deep Recessed Vertical-Paneled Wall (M8 parity)
  const benchGroup = new THREE.Group();
  benchGroup.name = 'Bench_Environment';
  root.add(benchGroup);

  const benchSlab = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.2, 0.06, 0.8)), matBench);
  benchSlab.name = 'Bench_Top';
  benchSlab.position.set(0, -0.03, -0.1);
  benchGroup.add(benchSlab);

  const frontChamfer = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.2, 0.012, 0.012)), matBench);
  frontChamfer.position.set(0, -0.005, 0.301);
  frontChamfer.rotation.x = Math.PI / 4;
  benchGroup.add(frontChamfer);

  const backsplash = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(2.2, 0.12, 0.04)), matDarkWall);
  backsplash.name = 'Bench_Backsplash';
  backsplash.position.set(0, 0.06, -0.46);
  benchGroup.add(backsplash);

  const backWall = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(4.4, 2.2)), matDarkWall);
  backWall.name = 'Wall_Panels';
  backWall.position.set(0, 0.75, -1.62);
  benchGroup.add(backWall);

  const battenGeo = trackGeo(new THREE.BoxGeometry(0.02, 2.15, 0.018));
  for (let x = -1.92; x <= 1.92; x += 0.24) {
    const batten = new THREE.Mesh(battenGeo, matWallBatten);
    batten.position.set(x, 0.75, -1.61);
    benchGroup.add(batten);
  }

  // Helper: Tirrill H-4000 cast-iron hex base + brass manifold + needle wheel
  let carbonNeedleWheel: THREE.Mesh | null = null;
  const buildTirrillBase = (x: number, isBurner: boolean, openCollar: boolean): THREE.Group => {
    const stand = new THREE.Group();
    stand.position.set(x, 0, 0);

    // Flanged hexagonal cast-iron foot
    const hexFoot = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.044, 0.056, 0.016, 6)), matCastIron);
    hexFoot.position.y = 0.008;
    stand.add(hexFoot);

    const hexCollar = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.022, 0.032, 0.018, 6)), matCastIron);
    hexCollar.position.y = 0.024;
    stand.add(hexCollar);

    // Brass T-manifold
    const stem = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.012, 0.014, 0.032, 16)), matBrass);
    stem.position.y = 0.048;
    stand.add(stem);

    // Rear gas hose barb
    const barb = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0055, 0.0065, 0.034, 12)), matBrassDark);
    barb.rotation.x = Math.PI / 2;
    barb.position.set(0, 0.046, -0.024);
    stand.add(barb);

    // Side diamond-knurled needle-valve thumbwheel (+X side matching Tirrill H-4000)
    const knobAxle = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.005, 0.005, 0.024, 12)), matBrassDark);
    knobAxle.rotation.z = Math.PI / 2;
    knobAxle.position.set(0.022, 0.048, 0);
    stand.add(knobAxle);

    const knobWheel = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.014, 0.014, 0.007, 18)), matBrass);
    knobWheel.rotation.z = Math.PI / 2;
    knobWheel.position.set(0.036, 0.048, 0);
    if (isBurner && !openCollar) {
      knobWheel.name = 'Carbon_Needle_Knob';
      carbonNeedleWheel = knobWheel;
    }
    stand.add(knobWheel);

    if (isBurner) {
      // Slotted rotary air collar + internal conical brass spud jet (visible when open on Hydrogen)
      const spudJet = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.006, 0.022, 14)), matBrass);
      spudJet.position.y = 0.075;
      stand.add(spudJet);

      const collarHeight = openCollar ? 0.016 : 0.026;
      const collar = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0155, 0.0155, collarHeight, 18, 1, true)), matBrassDark);
      collar.position.y = openCollar ? 0.068 : 0.077;
      stand.add(collar);

      // Heat-blued polished steel burner barrel
      const barrel = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0102, 0.0112, 0.135, 22)), matSteelBlued);
      barrel.position.y = 0.148;
      stand.add(barrel);

      // Slotted stainless flame-stabilizer crown
      const crown = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0138, 0.0124, 0.024, 24)), matChrome);
      crown.position.y = 0.222;
      stand.add(crown);

      const crownRim = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.0128, 0.0018, 10, 24)), matChrome);
      crownRim.rotation.x = Math.PI / 2;
      crownRim.position.y = 0.234;
      stand.add(crownRim);
    } else {
      // Machined brass HV socket adapter for Argon & Neon Plucker tubes
      const hexNut = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.019, 0.019, 0.015, 6)), matBrass);
      hexNut.position.y = 0.072;
      stand.add(hexNut);

      const oRing = new THREE.Mesh(trackGeo(new THREE.TorusGeometry(0.016, 0.0028, 10, 22)), matRubber);
      oRing.rotation.x = Math.PI / 2;
      oRing.position.y = 0.083;
      stand.add(oRing);

      // 3 horizontal machined brass socket ribs
      for (let r = 0; r < 3; r += 1) {
        const rib = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0185, 0.0185, 0.0048, 22)), matBrass);
        rib.position.y = 0.092 + r * 0.009;
        stand.add(rib);
      }

      const knurlCollar = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0192, 0.0186, 0.026, 24)), matBrassDark);
      knurlCollar.position.y = 0.128;
      stand.add(knurlCollar);

      const phenolicRim = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.018, 0.0185, 0.012, 22)), matPhenolic);
      phenolicRim.position.y = 0.146;
      stand.add(phenolicRim);
    }

    return stand;
  };

  // Helper: Plucker discharge tube + animated striated plasma ShaderMaterial
  const outerTubeGeo = trackGeo(new THREE.LatheGeometry(buildPluckerTubeProfile(1.0), 28));
  const plasmaCoreGeo = trackGeo(new THREE.LatheGeometry(buildPluckerTubeProfile(0.68), 24));

  const buildDischargeStation = (
    element: 'argon' | 'neon',
    x: number,
    outerHex: string,
    coreHex: string
  ) => {
    const group = new THREE.Group();
    group.name = element === 'argon' ? 'Station_Argon' : 'Station_Neon';
    root.add(group);

    const stand = buildTirrillBase(x, false, false);
    group.add(stand);

    const glassMesh = new THREE.Mesh(outerTubeGeo, matGlass);
    glassMesh.name = element === 'argon' ? 'Argon_Tube_Glass' : 'Neon_Tube_Glass';
    glassMesh.position.set(x, 0.15, 0);
    group.add(glassMesh);

    // Internal dark metallic hollow cathode/anode electrode cups
    const cupGeo = trackGeo(new THREE.CylinderGeometry(0.0068, 0.0068, 0.022, 16));
    const lowerCup = new THREE.Mesh(cupGeo, matCastIron);
    lowerCup.position.set(x, 0.168, 0);
    group.add(lowerCup);

    const upperCup = new THREE.Mesh(cupGeo, matCastIron);
    upperCup.position.set(x, 0.376, 0);
    group.add(upperCup);

    // Rubber-booted top HV electrode clip
    const topClip = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.008, 0.011, 0.022, 16)), matRubber);
    topClip.position.set(x, 0.402, 0);
    group.add(topClip);

    const plasmaMat = trackMat(
      new THREE.ShaderMaterial({
        vertexShader: PLASMA_VERTEX_SHADER,
        fragmentShader: PLASMA_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
        uniforms: {
          uTime: { value: 0 },
          uIntensity: { value: 1.35 },
          uVoltageFactor: { value: 1.0 },
          uBreakdownPulse: { value: 0 },
          uOuterColor: { value: new THREE.Color(outerHex) },
          uCoreColor: { value: new THREE.Color(coreHex) },
        },
      })
    );

    const plasmaMesh = new THREE.Mesh(plasmaCoreGeo, plasmaMat);
    plasmaMesh.name = element === 'argon' ? 'Argon_Plasma_Core' : 'Neon_Plasma_Core';
    plasmaMesh.position.set(x, 0.151, 0);
    group.add(plasmaMesh);

    return { plasmaMesh, plasmaMat };
  };

  const argonTube = buildDischargeStation('argon', -0.54, '#6a4cff', '#efe8ff');
  const neonTube = buildDischargeStation('neon', 0.54, '#ff2614', '#ffd0a8');

  // 2. Carbon (CH4) Burner & Dual-Zone Flame
  const carbonGroup = new THREE.Group();
  carbonGroup.name = 'Station_Carbon';
  root.add(carbonGroup);
  carbonGroup.add(buildTirrillBase(-0.18, true, false));

  const carbonConeMat = trackMat(
    new THREE.ShaderMaterial({
      vertexShader: FLAME_VERTEX_SHADER,
      fragmentShader: FLAME_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 1.45 },
        uTurbulence: { value: 0.35 },
        uHeightScale: { value: 0.9 },
        uBaseColor: { value: new THREE.Color('#00f0ff') },
        uMidColor: { value: new THREE.Color('#19e6e0') },
        uTipColor: { value: new THREE.Color('#7afff8') },
      },
    })
  );
  const carbonConeMesh = new THREE.Mesh(
    trackGeo(new THREE.LatheGeometry(buildFlameProfile(0.0115, 0.056), 20)),
    carbonConeMat
  );
  carbonConeMesh.name = 'Carbon_Flame_Cone';
  carbonConeMesh.position.set(-0.18, 0.234, 0);
  carbonGroup.add(carbonConeMesh);

  const carbonPlumeMat = trackMat(
    new THREE.ShaderMaterial({
      vertexShader: FLAME_VERTEX_SHADER,
      fragmentShader: FLAME_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 1.45 },
        uTurbulence: { value: 1.15 },
        uHeightScale: { value: 1.15 },
        uBaseColor: { value: new THREE.Color('#fff2b2') },
        uMidColor: { value: new THREE.Color('#ff9e2c') },
        uTipColor: { value: new THREE.Color('#ff4d08') },
      },
    })
  );
  const carbonPlumeMesh = new THREE.Mesh(
    trackGeo(new THREE.LatheGeometry(buildFlameProfile(0.024, 0.195), 24)),
    carbonPlumeMat
  );
  carbonPlumeMesh.name = 'Carbon_Flame_Plume';
  carbonPlumeMesh.position.set(-0.18, 0.238, 0);
  carbonGroup.add(carbonPlumeMesh);

  // 3. Hydrogen (H2) Burner & Slender Pale Sapphire Flame + Starting Vortex Ring
  const hydrogenGroup = new THREE.Group();
  hydrogenGroup.name = 'Station_Hydrogen';
  root.add(hydrogenGroup);
  hydrogenGroup.add(buildTirrillBase(0.18, true, true));

  const hydrogenPlumeMat = trackMat(
    new THREE.ShaderMaterial({
      vertexShader: FLAME_VERTEX_SHADER,
      fragmentShader: FLAME_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 1.05 },
        uTurbulence: { value: 0.75 },
        uHeightScale: { value: 0.95 },
        uBaseColor: { value: new THREE.Color('#9cd0ff') },
        uMidColor: { value: new THREE.Color('#4a86ff') },
        uTipColor: { value: new THREE.Color('#2750d8') },
      },
    })
  );
  const hydrogenPlumeMesh = new THREE.Mesh(
    trackGeo(new THREE.LatheGeometry(buildFlameProfile(0.013, 0.142), 20)),
    hydrogenPlumeMat
  );
  hydrogenPlumeMesh.name = 'Hydrogen_Flame_Plume';
  hydrogenPlumeMesh.position.set(0.18, 0.234, 0);
  hydrogenGroup.add(hydrogenPlumeMesh);

  const hydrogenVortexMat = trackMat(
    new THREE.MeshBasicMaterial({
      color: new THREE.Color('#7ec2ff'),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    })
  );
  const hydrogenVortexMesh = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(0.016, 0.004, 10, 22)),
    hydrogenVortexMat
  );
  hydrogenVortexMesh.name = 'Hydrogen_Flame_Vortex';
  hydrogenVortexMesh.rotation.x = Math.PI / 2;
  hydrogenVortexMesh.position.set(0.18, 0.248, 0);
  hydrogenVortexMesh.visible = false;
  hydrogenGroup.add(hydrogenVortexMesh);

  // 4. Dual Mirrored CENTRAL SCIENTIFIC CO. MODEL G-5000 HV Power Supplies
  const psuGroup = new THREE.Group();
  psuGroup.name = 'HV_Power_Supplies';
  root.add(psuGroup);

  const whiteInsulatorGeo = trackGeo(buildInsulatorGeometry(3, 0.044, 0.013));
  const maroonInsulatorGeo = trackGeo(buildInsulatorGeometry(5, 0.068, 0.0145));

  const buildPsuUnit = (side: 'argon' | 'neon') => {
    const isLeft = side === 'argon';
    const xPos = isLeft ? -0.84 : 0.84;
    const yawRad = THREE.MathUtils.degToRad(isLeft ? 12 : -12);

    const unit = new THREE.Group();
    unit.name = isLeft ? 'PSU_Argon_G5000' : 'PSU_Neon_G5000';
    unit.position.set(xPos, 0, -0.06);
    unit.rotation.y = yawRad;
    psuGroup.add(unit);

    // Stepped charcoal metal chassis
    const footFlange = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.194, 0.012, 0.172)), matCastIron);
    footFlange.position.y = 0.006;
    unit.add(footFlange);

    const body = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.18, 0.132, 0.156)), matPsuChassis);
    body.position.y = 0.076;
    unit.add(body);

    const topLid = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.186, 0.01, 0.162)), matCastIron);
    topLid.position.y = 0.145;
    unit.add(topLid);

    // Engraved anodized aluminum front plaque
    const plaqueTex = trackTex(createPsuPlaqueTexture(side));
    const plaqueMat = trackMat(
      new THREE.MeshStandardMaterial({
        map: plaqueTex,
        roughness: 0.34,
        metalness: 0.45,
      })
    );
    const plaque = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(0.156, 0.078)), plaqueMat);
    plaque.position.set(0, 0.098, 0.079);
    unit.add(plaque);

    // Chrome SPST bat-handle toggle switch
    const toggleCollar = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.008, 0.009, 0.008, 14)), matChrome);
    toggleCollar.rotation.x = Math.PI / 2;
    toggleCollar.position.set(-0.044, 0.036, 0.081);
    unit.add(toggleCollar);

    const togglePivot = new THREE.Group();
    togglePivot.name = isLeft ? 'PSU_Argon_Toggle' : 'PSU_Neon_Toggle';
    togglePivot.position.set(-0.044, 0.036, 0.084);
    const toggleBat = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0036, 0.0022, 0.022, 12)), matChrome);
    toggleBat.rotation.x = Math.PI / 2;
    toggleBat.position.z = 0.011;
    togglePivot.add(toggleBat);
    unit.add(togglePivot);

    // Faceted diamond-cut jewel pilot lamp (amethyst left / ruby right)
    const jewelBaseColor = isLeft ? '#5c24e8' : '#d6140c';
    const jewelEmissiveColor = isLeft ? '#8448ff' : '#ff2e14';
    const jewelMat = trackMat(
      new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(jewelBaseColor),
        emissive: new THREE.Color(jewelEmissiveColor),
        emissiveIntensity: 1.8,
        roughness: 0.06,
        metalness: 0.05,
        ior: isLeft ? 1.65 : 1.76,
        clearcoat: 1.0,
        clearcoatRoughness: 0.04,
        flatShading: true,
      })
    );
    const jewelBezel = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.011, 0.012, 0.007, 16)), matChrome);
    jewelBezel.rotation.x = Math.PI / 2;
    jewelBezel.position.set(0.0, 0.036, 0.081);
    unit.add(jewelBezel);

    const jewelMesh = new THREE.Mesh(trackGeo(new THREE.IcosahedronGeometry(0.0086, 1)), jewelMat);
    jewelMesh.name = isLeft ? 'PSU_Argon_Jewel' : 'PSU_Neon_Jewel';
    jewelMesh.position.set(0.0, 0.036, 0.085);
    jewelMesh.scale.set(1.0, 1.0, 0.72);
    unit.add(jewelMesh);

    // Glossy scalloped Bakelite control dial
    const dial = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.015, 0.017, 0.014, 12)), matRubber);
    dial.rotation.x = Math.PI / 2;
    dial.position.set(0.046, 0.036, 0.084);
    unit.add(dial);

    // Horizontally mirrored top porcelain insulators:
    // Left PSU: outer (-X) shorter 3-shed white, inner (+X) taller 5-shed maroon
    // Right PSU: inner (-X) taller 5-shed maroon, outer (+X) shorter 3-shed white
    const whiteX = isLeft ? -0.046 : 0.046;
    const maroonX = isLeft ? 0.046 : -0.046;

    const whiteIns = new THREE.Mesh(whiteInsulatorGeo, matWhitePorcelain);
    whiteIns.position.set(whiteX, 0.15, 0);
    unit.add(whiteIns);

    const maroonIns = new THREE.Mesh(maroonInsulatorGeo, matMaroonPorcelain);
    maroonIns.position.set(maroonX, 0.15, 0);
    unit.add(maroonIns);

    // Brass terminal finials
    const finialGeo = trackGeo(new THREE.SphereGeometry(0.0068, 12, 12));
    const whiteFinial = new THREE.Mesh(finialGeo, matBrass);
    whiteFinial.position.set(whiteX, 0.197, 0);
    unit.add(whiteFinial);

    const maroonFinial = new THREE.Mesh(finialGeo, matBrass);
    maroonFinial.position.set(maroonX, 0.221, 0);
    unit.add(maroonFinial);

    // World-space arched HV leads from insulators to tube top clip & lower brass socket
    const tubeX = isLeft ? -0.54 : 0.54;
    const dir = isLeft ? 1 : -1;
    const highLeadCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(xPos + maroonX * Math.cos(yawRad), 0.221, -0.06 - maroonX * Math.sin(yawRad)),
      new THREE.Vector3(xPos + dir * 0.14, 0.36, -0.04),
      new THREE.Vector3(tubeX - dir * 0.06, 0.43, -0.01),
      new THREE.Vector3(tubeX, 0.405, 0),
    ]);
    const highLead = new THREE.Mesh(trackGeo(new THREE.TubeGeometry(highLeadCurve, 24, 0.0032, 8, false)), matRubber);
    psuGroup.add(highLead);

    const lowLeadCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(xPos + whiteX * Math.cos(yawRad), 0.197, -0.06 - whiteX * Math.sin(yawRad)),
      new THREE.Vector3(xPos + dir * 0.12, 0.23, -0.08),
      new THREE.Vector3(tubeX - dir * 0.11, 0.12, -0.05),
      new THREE.Vector3(tubeX - dir * 0.018, 0.11, 0),
    ]);
    const lowLead = new THREE.Mesh(trackGeo(new THREE.TubeGeometry(lowLeadCurve, 24, 0.0032, 8, false)), matRubber);
    psuGroup.add(lowLead);

    return { togglePivot, jewelMat };
  };

  const leftPsu = buildPsuUnit('argon');
  const rightPsu = buildPsuUnit('neon');

  // 5. Rear Brass GAS Turret Valves (×4) & Clamped Matte-Black Rubber Hoses (Carbon & Hydrogen only)
  const plumbingGroup = new THREE.Group();
  plumbingGroup.name = 'Gas_Plumbing';
  root.add(plumbingGroup);

  const gasMedallionMat = trackMat(
    new THREE.MeshStandardMaterial({
      map: gasMedallionTex,
      roughness: 0.28,
      metalness: 0.55,
    })
  );

  const valveHandles: Partial<Record<ElementId, THREE.Group>> = {};
  const stationPositions: Array<{ id: ElementId; x: number; hasHose: boolean }> = [
    { id: 'argon', x: -0.54, hasHose: false },
    { id: 'carbon', x: -0.18, hasHose: true },
    { id: 'hydrogen', x: 0.18, hasHose: true },
    { id: 'neon', x: 0.54, hasHose: false },
  ];

  for (const st of stationPositions) {
    const turret = new THREE.Group();
    turret.position.set(st.x, 0, -0.34);
    plumbingGroup.add(turret);

    const flange = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.022, 0.026, 0.008, 18)), matBrassDark);
    flange.position.y = 0.004;
    turret.add(flange);

    const post = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.013, 0.015, 0.052, 18)), matBrass);
    post.position.y = 0.032;
    turret.add(post);

    const medallion = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0115, 0.0115, 0.003, 18)), gasMedallionMat);
    medallion.position.y = 0.059;
    turret.add(medallion);

    // Front brass hose barb pointing toward burner (+Z)
    const barb = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(0.0055, 0.0068, 0.034, 12)), matBrassDark);
    barb.rotation.x = Math.PI / 2;
    barb.position.set(0, 0.036, 0.024);
    turret.add(barb);

    // Rotating tapered brass valve lever handle
    const handlePivot = new THREE.Group();
    handlePivot.name =
      st.id === 'carbon'
        ? 'Carbon_Valve_Handle'
        : st.id === 'hydrogen'
          ? 'Hydrogen_Valve_Handle'
          : `${st.id}_Valve_Handle`;
    handlePivot.position.set(0, 0.056, 0.0);
    const lever = new THREE.Mesh(trackGeo(new THREE.BoxGeometry(0.009, 0.006, 0.044)), matBrass);
    lever.position.z = 0.022;
    handlePivot.add(lever);
    handlePivot.rotation.y = st.hasHose ? 0 : -Math.PI / 2;
    turret.add(handlePivot);
    valveHandles[st.id] = handlePivot;

    if (st.hasHose) {
      const hoseCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(st.x, 0.036, -0.305),
        new THREE.Vector3(st.x + (st.id === 'carbon' ? -0.025 : 0.025), 0.015, -0.21),
        new THREE.Vector3(st.x + (st.id === 'carbon' ? -0.018 : 0.018), 0.012, -0.10),
        new THREE.Vector3(st.x, 0.046, -0.038),
      ]);
      const hose = new THREE.Mesh(trackGeo(new THREE.TubeGeometry(hoseCurve, 26, 0.0068, 10, false)), matRubber);
      plumbingGroup.add(hose);

      // Slotted stainless worm-gear clamps on both ends
      const clampGeo = trackGeo(new THREE.TorusGeometry(0.0082, 0.0018, 8, 18));
      const clampRear = new THREE.Mesh(clampGeo, matChrome);
      clampRear.position.set(st.x, 0.036, -0.305);
      plumbingGroup.add(clampRear);

      const clampFront = new THREE.Mesh(clampGeo, matChrome);
      clampFront.position.set(st.x, 0.046, -0.038);
      plumbingGroup.add(clampFront);
    }
  }

  // 6. Hand-Torn Crinkled Crepe Masking-Tape Bench Labels
  const tapeGroup = new THREE.Group();
  tapeGroup.name = 'Tape_Labels';
  root.add(tapeGroup);

  const tapeConfigs: Array<{ name: string; label: string; x: number; z: number; w: number; d: number; seed: number }> = [
    { name: 'Tape_Argon', label: 'Argon', x: -0.54, z: 0.155, w: 0.112, d: 0.034, seed: 1 },
    { name: 'Tape_Carbon', label: 'Carbon', x: -0.18, z: 0.152, w: 0.118, d: 0.034, seed: 2 },
    { name: 'Tape_Carbon_CH4', label: '(CH₄)', x: -0.18, z: 0.194, w: 0.092, d: 0.03, seed: 3 },
    { name: 'Tape_Hydrogen', label: 'Hydrogen', x: 0.18, z: 0.155, w: 0.132, d: 0.034, seed: 4 },
    { name: 'Tape_Neon', label: 'Neon', x: 0.54, z: 0.155, w: 0.102, d: 0.034, seed: 5 },
  ];

  for (const cfg of tapeConfigs) {
    const tex = trackTex(createMaskingTapeTexture(cfg.label, cfg.seed));
    const mat = trackMat(
      new THREE.MeshStandardMaterial({
        map: tex,
        transparent: true,
        roughness: 0.86,
        metalness: 0.02,
        polygonOffset: true,
        polygonOffsetFactor: -2,
      })
    );
    const strip = new THREE.Mesh(trackGeo(new THREE.PlaneGeometry(cfg.w, cfg.d)), mat);
    strip.name = cfg.name;
    strip.rotation.x = -Math.PI / 2;
    strip.rotation.z = (cfg.seed % 2 === 0 ? 1 : -1) * 0.02;
    strip.position.set(cfg.x, 0.001, cfg.z);
    tapeGroup.add(strip);
  }

  // 7. Subtle Background Bokeh Glassware (Far-Left & Far-Right)
  const buildBottle = (x: number, z: number, radius: number, height: number, redCap: boolean) => {
    const bGroup = new THREE.Group();
    bGroup.position.set(x, 0, z);
    const body = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(radius, radius * 1.02, height, 18)), matAmberGlass);
    body.position.y = height * 0.5;
    bGroup.add(body);

    const neck = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(radius * 0.42, radius * 0.52, height * 0.22, 16)), matAmberGlass);
    neck.position.y = height * 1.08;
    bGroup.add(neck);

    const capMat = redCap ? matPhenolic : matRubber;
    const cap = new THREE.Mesh(trackGeo(new THREE.CylinderGeometry(radius * 0.46, radius * 0.46, 0.02, 16)), capMat);
    cap.position.y = height * 1.2;
    bGroup.add(cap);
    benchGroup.add(bGroup);
  };

  buildBottle(-1.02, -0.58, 0.036, 0.15, false);
  buildBottle(-0.92, -0.62, 0.028, 0.125, true);
  buildBottle(1.01, -0.58, 0.035, 0.145, false);

  const erlenmeyer = new THREE.Mesh(trackGeo(new THREE.ConeGeometry(0.044, 0.135, 20)), matGlass);
  erlenmeyer.position.set(0.91, 0.068, -0.61);
  benchGroup.add(erlenmeyer);

  // 8. Studio Darkroom Base Illumination (subtle cool rim & bench fill)
  const hemiLight = new THREE.HemisphereLight('#3c527a', '#090b10', 0.42);
  root.add(hemiLight);

  const overheadRim = new THREE.DirectionalLight('#90b2e6', 0.72);
  overheadRim.position.set(0.35, 1.85, -1.25);
  root.add(overheadRim);

  const frontKeyFill = new THREE.DirectionalLight('#6b84b0', 0.34);
  frontKeyFill.position.set(-0.6, 0.9, 1.6);
  root.add(frontKeyFill);

  // Track previous enabled states for breakdown spark & vortex ignition pulses
  const prevEnabled: Record<ElementId, boolean> = {
    argon: true,
    carbon: true,
    hydrogen: true,
    neon: true,
  };
  let argonBreakdown = 0;
  let neonBreakdown = 0;
  let hydrogenVortex = 0;

  const update = (stations: Record<ElementId, StationState>, timeSec: number, dtSec: number) => {
    const dt = Math.min(Math.max(dtSec, 0.001), 0.1);

    // Detect OFF -> ON edge transitions for authentic breakdown/ignition pulses
    if (stations.argon.enabled && !prevEnabled.argon) argonBreakdown = 1.0;
    if (stations.neon.enabled && !prevEnabled.neon) neonBreakdown = 1.0;
    if (stations.hydrogen.enabled && !prevEnabled.hydrogen) hydrogenVortex = 1.0;

    prevEnabled.argon = stations.argon.enabled;
    prevEnabled.carbon = stations.carbon.enabled;
    prevEnabled.hydrogen = stations.hydrogen.enabled;
    prevEnabled.neon = stations.neon.enabled;

    argonBreakdown = Math.max(0, argonBreakdown - dt * 2.1);
    neonBreakdown = Math.max(0, neonBreakdown - dt * 2.1);
    hydrogenVortex = Math.max(0, hydrogenVortex - dt * 2.4);

    // Argon plasma + Left G-5000 PSU
    const argonOn = stations.argon.enabled && stations.argon.intensity > 0.01;
    argonTube.plasmaMesh.visible = argonOn;
    argonTube.plasmaMat.uniforms.uTime.value = timeSec;
    argonTube.plasmaMat.uniforms.uIntensity.value = argonOn ? stations.argon.intensity : 0;
    argonTube.plasmaMat.uniforms.uVoltageFactor.value = Math.max(0.25, stations.argon.voltage_kv / 5.0);
    argonTube.plasmaMat.uniforms.uBreakdownPulse.value = argonBreakdown;
    leftPsu.togglePivot.rotation.x = THREE.MathUtils.lerp(
      leftPsu.togglePivot.rotation.x,
      stations.argon.enabled ? -0.44 : 0.44,
      Math.min(1, dt * 14)
    );
    leftPsu.jewelMat.emissiveIntensity = stations.argon.enabled ? 2.4 : 0.05;

    // Carbon dual-zone flame + rear valve
    const carbonOn = stations.carbon.enabled && stations.carbon.intensity > 0.01;
    carbonConeMesh.visible = carbonOn;
    carbonPlumeMesh.visible = carbonOn;
    carbonConeMat.uniforms.uTime.value = timeSec;
    carbonConeMat.uniforms.uIntensity.value = carbonOn ? stations.carbon.intensity : 0;
    carbonConeMat.uniforms.uTurbulence.value = stations.carbon.flame_turbulence * 0.3;
    carbonPlumeMat.uniforms.uTime.value = timeSec;
    carbonPlumeMat.uniforms.uIntensity.value = carbonOn ? stations.carbon.intensity : 0;
    carbonPlumeMat.uniforms.uTurbulence.value = stations.carbon.flame_turbulence;
    carbonPlumeMat.uniforms.uHeightScale.value = Math.max(0.4, stations.carbon.intensity);
    if (valveHandles.carbon) {
      valveHandles.carbon.rotation.y = THREE.MathUtils.lerp(
        valveHandles.carbon.rotation.y,
        stations.carbon.enabled ? 0 : -Math.PI / 2,
        Math.min(1, dt * 10)
      );
    }
    if (carbonNeedleWheel) {
      carbonNeedleWheel.rotation.x = THREE.MathUtils.lerp(
        carbonNeedleWheel.rotation.x,
        stations.carbon.enabled ? 0.611 : 0,
        Math.min(1, dt * 10)
      );
    }

    // Hydrogen slender flame + starting vortex + rear valve
    const hydrogenOn = stations.hydrogen.enabled && stations.hydrogen.intensity > 0.01;
    hydrogenPlumeMesh.visible = hydrogenOn;
    hydrogenPlumeMat.uniforms.uTime.value = timeSec;
    hydrogenPlumeMat.uniforms.uIntensity.value = hydrogenOn ? stations.hydrogen.intensity * 0.78 : 0;
    hydrogenPlumeMat.uniforms.uTurbulence.value = stations.hydrogen.flame_turbulence * 0.65;
    hydrogenPlumeMat.uniforms.uHeightScale.value = Math.max(0.4, stations.hydrogen.intensity * 0.85);
    if (valveHandles.hydrogen) {
      valveHandles.hydrogen.rotation.y = THREE.MathUtils.lerp(
        valveHandles.hydrogen.rotation.y,
        stations.hydrogen.enabled ? 0 : -Math.PI / 2,
        Math.min(1, dt * 10)
      );
    }

    if (hydrogenOn && hydrogenVortex > 0.02) {
      hydrogenVortexMesh.visible = true;
      const progress = 1.0 - hydrogenVortex;
      hydrogenVortexMesh.position.y = 0.245 + progress * 0.13;
      const sc = 0.85 + progress * 1.65;
      hydrogenVortexMesh.scale.set(sc, sc, sc);
      hydrogenVortexMat.opacity = hydrogenVortex * 0.85;
    } else {
      hydrogenVortexMesh.visible = false;
    }

    // Neon plasma + Right G-5000 PSU (glass tube stays clearly visible when unlit!)
    const neonOn = stations.neon.enabled && stations.neon.intensity > 0.01;
    neonTube.plasmaMesh.visible = neonOn;
    neonTube.plasmaMat.uniforms.uTime.value = timeSec;
    neonTube.plasmaMat.uniforms.uIntensity.value = neonOn ? stations.neon.intensity : 0;
    neonTube.plasmaMat.uniforms.uVoltageFactor.value = Math.max(0.25, stations.neon.voltage_kv / 5.0);
    neonTube.plasmaMat.uniforms.uBreakdownPulse.value = neonBreakdown;
    rightPsu.togglePivot.rotation.x = THREE.MathUtils.lerp(
      rightPsu.togglePivot.rotation.x,
      stations.neon.enabled ? -0.44 : 0.44,
      Math.min(1, dt * 14)
    );
    rightPsu.jewelMat.emissiveIntensity = stations.neon.enabled ? 2.4 : 0.05;
  };

  const dispose = () => {
    for (const tex of texturesToDispose) tex.dispose();
    for (const mat of materialsToDispose) mat.dispose();
    for (const geo of geometriesToDispose) geo.dispose();
  };

  return { root, update, dispose };
}
