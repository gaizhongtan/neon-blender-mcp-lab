import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import type { ElementId, StationState } from '../api/client';
import { blToThree, getCameraPreset, lensMmToVerticalFov } from '../data/cameras';
import { buildProceduralLabScene, type ProceduralLabHandle } from '../scene/buildProceduralLab';

export interface LabViewport3DProps {
  stations: Record<ElementId, StationState>;
  activeCamera: string;
  glbUrl: string | null;
  glbRevision: number;
  bloomEnabled: boolean;
  resetSignal: number;
  onAssetModeChange?: (mode: 'procedural' | 'glb' | 'schematic') => void;
}

interface GlbBindings {
  root: THREE.Object3D;
  mixer: THREE.AnimationMixer | null;
  clipCount: number;
  argonCore: THREE.Object3D[];
  argonArcs: THREE.Object3D[];
  neonCore: THREE.Object3D[];
  neonArcs: THREE.Object3D[];
  carbonCone: THREE.Object3D[];
  carbonPlume: THREE.Object3D[];
  carbonNeedle: THREE.Object3D[];
  hydrogenPlume: THREE.Object3D[];
  hydrogenVortex: THREE.Object3D[];
  argonJewel: THREE.Object3D[];
  neonJewel: THREE.Object3D[];
  argonToggle: THREE.Object3D[];
  neonToggle: THREE.Object3D[];
  carbonValve: THREE.Object3D[];
  hydrogenValve: THREE.Object3D[];
}

interface CameraTween {
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  startFov: number;
  endFov: number;
  elapsed: number;
  duration: number;
}

/**
 * Generate a lightweight dark-studio PMREM environment map (overhead softbox + cool/warm rims)
 * so PBR brass, chrome, tempered steel, and borosilicate glass catch crisp specular reflections.
 */
function createDarkLabEnvironment(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget | null {
  try {
    const pmrem = new THREE.PMREMGenerator(renderer);
    pmrem.compileEquirectangularShader();
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color('#04060b');

    const addPanel = (
      w: number,
      h: number,
      pos: [number, number, number],
      lookAt: [number, number, number],
      colorHex: string,
      intensity: number
    ) => {
      const geo = new THREE.PlaneGeometry(w, h);
      const col = new THREE.Color(colorHex).multiplyScalar(intensity);
      const mat = new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(pos[0], pos[1], pos[2]);
      mesh.lookAt(lookAt[0], lookAt[1], lookAt[2]);
      envScene.add(mesh);
    };

    // Overhead darkroom strip softbox
    addPanel(5.2, 1.4, [0, 4.2, 0.4], [0, 0, 0], '#dce8ff', 2.4);
    // Cool left rim & warm right rim strips for specular glassware & metal edge highlights
    addPanel(2.0, 2.2, [-4.5, 2.2, -1.6], [0, 0.4, 0], '#8db8ff', 1.9);
    addPanel(2.0, 2.2, [4.5, 2.2, -1.6], [0, 0.4, 0], '#ffd2a8', 1.8);
    // Subtle front fill card so brushed plaques & cast-iron embosses stay legible
    addPanel(4.2, 1.4, [0, 1.4, 4.8], [0, 0.3, 0], '#9ab4dc', 0.95);

    const rt = pmrem.fromScene(envScene, 0.04);
    envScene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        (obj.material as THREE.Material).dispose();
      }
    });
    pmrem.dispose();
    return rt;
  } catch {
    return null;
  }
}

function disposeObjectTree(root: THREE.Object3D): void {
  const disposedTextures = new Set<THREE.Texture>();
  const disposedMaterials = new Set<THREE.Material>();
  const disposedGeometries = new Set<THREE.BufferGeometry>();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry && !disposedGeometries.has(mesh.geometry)) {
      disposedGeometries.add(mesh.geometry);
      mesh.geometry.dispose();
    }
    const mat = mesh.material;
    if (!mat) return;
    const mats = Array.isArray(mat) ? mat : [mat];
    for (const m of mats) {
      if (!m || disposedMaterials.has(m)) continue;
      disposedMaterials.add(m);
      for (const val of Object.values(m)) {
        if (val instanceof THREE.Texture && !disposedTextures.has(val)) {
          disposedTextures.add(val);
          val.dispose();
        }
      }
      m.dispose();
    }
  });
}

function captureRestTransform(obj: THREE.Object3D): void {
  obj.userData.baseScale = obj.scale.clone();
  obj.userData.restRotX = obj.rotation.x;
  obj.userData.restRotY = obj.rotation.y;
  obj.userData.restRotZ = obj.rotation.z;
}

function indexGlbBindings(root: THREE.Object3D, animations: THREE.AnimationClip[] = []): GlbBindings {
  const bindings: GlbBindings = {
    root,
    mixer: animations.length > 0 ? new THREE.AnimationMixer(root) : null,
    clipCount: animations.length,
    argonCore: [],
    argonArcs: [],
    neonCore: [],
    neonArcs: [],
    carbonCone: [],
    carbonPlume: [],
    carbonNeedle: [],
    hydrogenPlume: [],
    hydrogenVortex: [],
    argonJewel: [],
    neonJewel: [],
    argonToggle: [],
    neonToggle: [],
    carbonValve: [],
    hydrogenValve: [],
  };

  root.traverse((obj) => {
    const name = obj.name || '';
    if (obj instanceof THREE.Light) {
      // Attenuate Blender KHR_lights_punctual so they complement rather than blow out darkroom lighting
      obj.intensity = Math.min(obj.intensity * 0.14, 2.2);
    }

    // W1: Strictly separate transient per-frame fractal breakdown arcs from steady plasma cores!
    if (/argon.*(breakdown|arc|spark)/i.test(name)) {
      obj.visible = false;
      bindings.argonArcs.push(obj);
    } else if (/neon.*(breakdown|arc|spark)/i.test(name)) {
      obj.visible = false;
      bindings.neonArcs.push(obj);
    } else if (
      /^Argon_Plasma_Core$/i.test(name) ||
      (/argon.*(plasma|core|glow)/i.test(name) && !/(breakdown|arc|spark)/i.test(name))
    ) {
      captureRestTransform(obj);
      bindings.argonCore.push(obj);
    } else if (
      /^Neon_Plasma_Core$/i.test(name) ||
      (/neon.*(plasma|core|glow)/i.test(name) && !/(breakdown|arc|spark)/i.test(name))
    ) {
      captureRestTransform(obj);
      bindings.neonCore.push(obj);
    } else if (/^Carbon_Flame_Cone$/i.test(name) || /carbon.*cone/i.test(name)) {
      captureRestTransform(obj);
      bindings.carbonCone.push(obj);
    } else if (/^Carbon_Flame_Plume$/i.test(name) || /carbon.*(flame|plume)/i.test(name)) {
      captureRestTransform(obj);
      bindings.carbonPlume.push(obj);
    } else if (/^Carbon_Needle_Knob$/i.test(name)) {
      captureRestTransform(obj);
      bindings.carbonNeedle.push(obj);
    } else if (/^Hydrogen_Flame_Vortex$/i.test(name) || /hydrogen.*vortex/i.test(name)) {
      captureRestTransform(obj);
      obj.visible = false;
      bindings.hydrogenVortex.push(obj);
    } else if (/^Hydrogen_Flame_Plume$/i.test(name) || /hydrogen.*(flame|plume)/i.test(name)) {
      captureRestTransform(obj);
      bindings.hydrogenPlume.push(obj);
    } else if (/^PSU_Argon_Jewel$/i.test(name)) {
      bindings.argonJewel.push(obj);
    } else if (/^PSU_Neon_Jewel$/i.test(name)) {
      bindings.neonJewel.push(obj);
    } else if (/^PSU_Argon_Toggle$/i.test(name)) {
      captureRestTransform(obj);
      bindings.argonToggle.push(obj);
    } else if (/^PSU_Neon_Toggle$/i.test(name)) {
      captureRestTransform(obj);
      bindings.neonToggle.push(obj);
    } else if (/^Carbon_Valve_Handle$/i.test(name)) {
      captureRestTransform(obj);
      bindings.carbonValve.push(obj);
    } else if (/^Hydrogen_Valve_Handle$/i.test(name)) {
      captureRestTransform(obj);
      bindings.hydrogenValve.push(obj);
    }
  });

  return bindings;
}

function setEmissiveOnObjects(objects: THREE.Object3D[], visible: boolean, intensity: number): void {
  for (const obj of objects) {
    obj.visible = visible;
    obj.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m instanceof THREE.MeshStandardMaterial || m instanceof THREE.MeshPhysicalMaterial) {
          m.emissiveIntensity = visible && intensity > 0 ? Math.max(0.2, intensity) : 0;
        }
      }
    });
  }
}

function InteractiveSvgLabFallback({
  stations,
  activeCamera,
  reason,
}: {
  stations: Record<ElementId, StationState>;
  activeCamera: string;
  reason: string;
}) {
  const argonGlow = stations.argon.enabled ? Math.min(1, 0.25 + stations.argon.intensity * 0.45) : 0;
  const carbonGlow = stations.carbon.enabled ? Math.min(1, 0.25 + stations.carbon.intensity * 0.45) : 0;
  const hydrogenGlow = stations.hydrogen.enabled ? Math.min(1, 0.2 + stations.hydrogen.intensity * 0.35) : 0;
  const neonGlow = stations.neon.enabled ? Math.min(1, 0.25 + stations.neon.intensity * 0.45) : 0;

  return (
    <div className="viewport-fallback" role="region" aria-label="2D Dark-Lab Schematic Fallback">
      <svg
        viewBox="0 0 960 540"
        className="viewport-fallback-svg"
        role="img"
        aria-label="Gemini Elements 3D 4-station laboratory bench schematic"
      >
        <defs>
          <radialGradient id="fb-argon" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#d8ccff" stopOpacity={argonGlow} />
            <stop offset="55%" stopColor="#8a6bff" stopOpacity={argonGlow * 0.5} />
            <stop offset="100%" stopColor="#8a6bff" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="fb-carbon" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#fff1b8" stopOpacity={carbonGlow} />
            <stop offset="50%" stopColor="#ff9e2c" stopOpacity={carbonGlow * 0.55} />
            <stop offset="100%" stopColor="#ff5a10" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="fb-hydrogen" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#b8d8ff" stopOpacity={hydrogenGlow} />
            <stop offset="60%" stopColor="#5c9dff" stopOpacity={hydrogenGlow * 0.45} />
            <stop offset="100%" stopColor="#3b6cff" stopOpacity="0" />
          </radialGradient>
          <radialGradient id="fb-neon" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#ffb899" stopOpacity={neonGlow} />
            <stop offset="55%" stopColor="#ff3520" stopOpacity={neonGlow * 0.55} />
            <stop offset="100%" stopColor="#ff2a18" stopOpacity="0" />
          </radialGradient>
        </defs>

        <rect width="960" height="540" fill="#080b12" />
        {/* Vertical dark paneled studio wall */}
        {[120, 240, 360, 480, 600, 720, 840].map((x) => (
          <line key={x} x1={x} y1="0" x2={x} y2="395" stroke="#131926" strokeWidth="2" />
        ))}
        {/* Satin epoxy benchtop */}
        <polygon points="40,395 920,395 960,480 0,480" fill="#121723" stroke="#242e42" strokeWidth="1.5" />
        <rect x="0" y="480" width="960" height="60" fill="#0a0d15" />

        {/* Spectral glow halos */}
        <circle cx="290" cy="240" r="120" fill="url(#fb-argon)" />
        <circle cx="415" cy="215" r="130" fill="url(#fb-carbon)" />
        <circle cx="545" cy="235" r="105" fill="url(#fb-hydrogen)" />
        <circle cx="670" cy="240" r="120" fill="url(#fb-neon)" />

        {/* Left G-5000 PSU */}
        <g transform="translate(95, 295)">
          <rect x="0" y="0" width="96" height="98" rx="4" fill="#1d2431" stroke="#364259" />
          <rect x="12" y="12" width="72" height="16" fill="#c8261d" />
          <text x="48" y="23" textAnchor="middle" fill="#fff" fontSize="9" fontFamily="monospace" fontWeight="bold">DANGER</text>
          <text x="48" y="42" textAnchor="middle" fill="#cbd5e1" fontSize="7" fontFamily="monospace">G-5000 CH.1</text>
          <circle cx="48" cy="70" r="6" fill={stations.argon.enabled ? '#d8ccff' : '#353c4a'} />
        </g>

        {/* Right G-5000 PSU */}
        <g transform="translate(769, 295)">
          <rect x="0" y="0" width="96" height="98" rx="4" fill="#1d2431" stroke="#364259" />
          <rect x="12" y="12" width="72" height="16" fill="#c8261d" />
          <text x="48" y="23" textAnchor="middle" fill="#fff" fontSize="9" fontFamily="monospace" fontWeight="bold">DANGER</text>
          <text x="48" y="42" textAnchor="middle" fill="#cbd5e1" fontSize="7" fontFamily="monospace">G-5000 CH.4</text>
          <circle cx="48" cy="70" r="6" fill={stations.neon.enabled ? '#ff7b3b' : '#353c4a'} />
        </g>

        {/* Station 1: Argon Plucker Tube */}
        <g transform="translate(290, 0)">
          <rect x="-12" y="345" width="24" height="50" fill="#c8a256" rx="2" />
          <rect x="-26" y="388" width="52" height="12" fill="#2b3342" rx="3" />
          <rect x="-9" y="160" width="18" height="186" rx="8" fill="none" stroke="#8aa3c4" strokeOpacity="0.6" strokeWidth="2" />
          {stations.argon.enabled && (
            <rect x="-4" y="172" width="8" height="162" rx="4" fill="#b49aff" opacity={argonGlow} />
          )}
          <rect x="-32" y="418" width="64" height="20" rx="2" fill="#e6ddc5" />
          <text x="0" y="432" textAnchor="middle" fill="#1d1a15" fontSize="11" fontWeight="600">Argon</text>
        </g>

        {/* Station 2: Carbon Bunsen Burner */}
        <g transform="translate(415, 0)">
          <rect x="-8" y="280" width="16" height="110" fill="#5e6b82" rx="2" />
          <rect x="-26" y="388" width="52" height="12" fill="#2b3342" rx="3" />
          {stations.carbon.enabled && (
            <>
              <path d="M0,140 C16,195 20,248 0,278 C-20,248 -16,195 0,140 Z" fill="#ff9e2c" opacity={carbonGlow} />
              <path d="M0,234 C7,255 8,272 0,279 C-8,272 -7,255 0,234 Z" fill="#19e6e0" opacity={carbonGlow} />
            </>
          )}
          <rect x="-34" y="418" width="68" height="20" rx="2" fill="#e6ddc5" />
          <text x="0" y="432" textAnchor="middle" fill="#1d1a15" fontSize="11" fontWeight="600">Carbon</text>
          <rect x="-24" y="442" width="48" height="16" rx="2" fill="#e0d6bc" />
          <text x="0" y="453" textAnchor="middle" fill="#1d1a15" fontSize="9.5" fontWeight="600">(CH₄)</text>
        </g>

        {/* Station 3: Hydrogen Bunsen Burner */}
        <g transform="translate(545, 0)">
          <rect x="-8" y="280" width="16" height="110" fill="#5e6b82" rx="2" />
          <rect x="-26" y="388" width="52" height="12" fill="#2b3342" rx="3" />
          {stations.hydrogen.enabled && (
            <path d="M0,180 C10,220 11,258 0,279 C-11,258 -10,220 0,180 Z" fill="#5c9dff" opacity={hydrogenGlow} />
          )}
          <rect x="-38" y="418" width="76" height="20" rx="2" fill="#e6ddc5" />
          <text x="0" y="432" textAnchor="middle" fill="#1d1a15" fontSize="11" fontWeight="600">Hydrogen</text>
        </g>

        {/* Station 4: Neon Plucker Tube */}
        <g transform="translate(670, 0)">
          <rect x="-12" y="345" width="24" height="50" fill="#c8a256" rx="2" />
          <rect x="-26" y="388" width="52" height="12" fill="#2b3342" rx="3" />
          <rect x="-9" y="160" width="18" height="186" rx="8" fill="none" stroke="#8aa3c4" strokeOpacity="0.6" strokeWidth="2" />
          {stations.neon.enabled && (
            <rect x="-4" y="172" width="8" height="162" rx="4" fill="#ff543d" opacity={neonGlow} />
          )}
          <rect x="-30" y="418" width="60" height="20" rx="2" fill="#e6ddc5" />
          <text x="0" y="432" textAnchor="middle" fill="#1d1a15" fontSize="11" fontWeight="600">Neon</text>
        </g>
      </svg>

      <div className="viewport-fallback-badge" role="status">
        <strong>2D Dark-Lab Schematic Fallback</strong> — {reason} · Camera: <code>{activeCamera}</code>
      </div>
    </div>
  );
}

export function LabViewport3D({
  stations,
  activeCamera,
  glbUrl,
  glbRevision,
  bloomEnabled,
  resetSignal,
  onAssetModeChange,
}: LabViewport3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stationsRef = useRef<Record<ElementId, StationState>>(stations);
  const bloomEnabledRef = useRef<boolean>(bloomEnabled);
  const activeCameraRef = useRef<string>(activeCamera);
  const glbUrlRef = useRef<string | null>(glbUrl);
  const glbRevisionRef = useRef<number>(glbRevision);

  const [webglUnavailable, setWebglUnavailable] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [assetMode, setAssetMode] = useState<'procedural' | 'glb' | 'schematic'>('procedural');
  const [glbStatusText, setGlbStatusText] = useState<string>('Procedural 3D Lab');

  const triggerCameraRef = useRef<((presetId: string, immediate?: boolean) => void) | null>(null);
  const loadGlbRef = useRef<((url: string | null, revision: number) => void) | null>(null);

  useEffect(() => {
    stationsRef.current = stations;
  }, [stations]);

  useEffect(() => {
    bloomEnabledRef.current = bloomEnabled;
  }, [bloomEnabled]);

  useEffect(() => {
    activeCameraRef.current = activeCamera;
    triggerCameraRef.current?.(activeCamera, false);
  }, [activeCamera, resetSignal]);

  useEffect(() => {
    glbUrlRef.current = glbUrl;
    glbRevisionRef.current = glbRevision;
    loadGlbRef.current?.(glbUrl, glbRevision);
  }, [glbUrl, glbRevision]);

  useEffect(() => {
    onAssetModeChange?.(assetMode);
  }, [assetMode, onAssetModeChange]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let disposed = false;
    let innerCleanup: (() => void) | null = null;

    const bootViewport = (): (() => void) | null => {
      if (disposed) return null;

      // Create canvas imperatively inside effect to avoid React StrictMode stale WebGL context collisions.
      const canvas = document.createElement('canvas');
      canvas.className = 'lab-webgl-canvas';
      canvas.setAttribute('aria-label', 'Interactive Three.js 3D Dark Laboratory Viewport');

    const ctxOpts: WebGLContextAttributes = {
      alpha: false,
      antialias: true,
      powerPreference: 'default',
      failIfMajorPerformanceCaveat: false,
      preserveDrawingBuffer: true,
    };

    // Pre-probe WebGL context BEFORE instantiating THREE.WebGLRenderer so --disable-webgl emits ZERO console.error!
    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
    try {
      gl = canvas.getContext('webgl2', ctxOpts) || canvas.getContext('webgl', ctxOpts);
    } catch {
      gl = null;
    }

    if (!gl) {
      setWebglUnavailable(true);
      setAssetMode('schematic');
      return null;
    }

    setWebglUnavailable(false);
    container.innerHTML = '';
    container.appendChild(canvas);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        context: gl as WebGLRenderingContext,
        antialias: true,
        powerPreference: 'default',
        preserveDrawingBuffer: true,
      });
    } catch {
      canvas.remove();
      setWebglUnavailable(true);
      setAssetMode('schematic');
      return null;
    }

    let rendererInfo = '';
    try {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      rendererInfo = String(
        dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) || ''
      );
    } catch {
      rendererInfo = '';
    }
    const isSoftwareRenderer = /swiftshader|llvmpipe|softpipe|software|subzero/i.test(rendererInfo);

    const initialW = Math.max(container.clientWidth || 640, 280);
    const initialH = Math.max(container.clientHeight || 360, 200);

    renderer.setPixelRatio(isSoftwareRenderer ? 1 : Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(initialW, initialH, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    if ('transmissionResolutionScale' in renderer) {
      (renderer as THREE.WebGLRenderer & { transmissionResolutionScale: number }).transmissionResolutionScale =
        isSoftwareRenderer ? 0.25 : 0.75;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#06080e');
    scene.fog = new THREE.FogExp2('#06080e', 0.14);

    // W3: Attach dark-studio PMREM environment on hardware GPUs; on software WebGL (SwiftShader)
    // use a lightweight HemisphereLight so initial mount never freezes main-thread /api/scene hydration.
    const envRT = !isSoftwareRenderer ? createDarkLabEnvironment(renderer) : null;
    if (envRT) {
      scene.environment = envRT.texture;
    } else if (isSoftwareRenderer) {
      const hemi = new THREE.HemisphereLight('#b8ccf0', '#181c26', 0.85);
      scene.add(hemi);
    }

    const initialPreset = getCameraPreset(activeCameraRef.current);
    const camera = new THREE.PerspectiveCamera(
      lensMmToVerticalFov(initialPreset.lensMm, initialW / initialH),
      initialW / initialH,
      0.04,
      25
    );
    camera.position.copy(blToThree(initialPreset.location));

    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 0.22;
    controls.maxDistance = 4.2;
    controls.target.copy(blToThree(initialPreset.target));
    controls.update();

    // Post-processing composer (RenderPass -> half-res UnrealBloomPass -> OutputPass) on hardware GPUs;
    // software rasterizers (SwiftShader/llvmpipe) render directly to keep main-thread & screenshot latency responsive.
    let composer: EffectComposer | null = null;
    let bloomPass: UnrealBloomPass | null = null;
    let outputPass: OutputPass | null = null;
    if (!isSoftwareRenderer) {
      try {
        composer = new EffectComposer(renderer);
        const renderPass = new RenderPass(scene, camera);
        bloomPass = new UnrealBloomPass(
          new THREE.Vector2(Math.max(128, Math.floor(initialW / 2)), Math.max(128, Math.floor(initialH / 2))),
          0.34,
          0.32,
          0.85
        );
        outputPass = new OutputPass();
        composer.addPass(renderPass);
        composer.addPass(bloomPass);
        composer.addPass(outputPass);
      } catch {
        if (outputPass) {
          outputPass.dispose();
          outputPass = null;
        }
        if (bloomPass) {
          bloomPass.dispose();
          bloomPass = null;
        }
        if (composer) {
          composer.dispose();
          composer = null;
        }
      }
    }

    // 4 calibrated elemental station PointLights active in BOTH GLB & procedural modes
    const ambientFill = new THREE.AmbientLight('#121828', 0.42);
    scene.add(ambientFill);

    const argonLight = new THREE.PointLight('#8a6bff', 1.6, 1.65, 2.0);
    argonLight.position.set(-0.54, 0.28, 0.05);
    scene.add(argonLight);

    const carbonLight = new THREE.PointLight('#ff9e2c', 2.0, 1.8, 2.0);
    carbonLight.position.set(-0.18, 0.34, 0.05);
    scene.add(carbonLight);

    const hydrogenLight = new THREE.PointLight('#5c9dff', 0.95, 1.35, 2.0);
    hydrogenLight.position.set(0.18, 0.3, 0.05);
    scene.add(hydrogenLight);

    const neonLight = new THREE.PointLight('#ff3520', 1.75, 1.65, 2.0);
    neonLight.position.set(0.54, 0.28, 0.05);
    scene.add(neonLight);

    // Build procedural dark-lab fallback immediately so canvas has non-blank 3D scene on frame 1
    const procedural: ProceduralLabHandle = buildProceduralLabScene();
    scene.add(procedural.root);

    let activeGlb: GlbBindings | null = null;
    let activeAbort: AbortController | null = null;
    let currentTween: CameraTween | null = null;

    // Edge-transition timers for Live GLB breakdown arc bursts & Hydrogen vortex puffs
    const prevGlbEnabled: Record<ElementId, boolean> = {
      argon: stationsRef.current.argon.enabled,
      carbon: stationsRef.current.carbon.enabled,
      hydrogen: stationsRef.current.hydrogen.enabled,
      neon: stationsRef.current.neon.enabled,
    };
    let glbArgonArcTimer = 0;
    let glbNeonArcTimer = 0;
    let glbHydrogenVortexTimer = 0;

    const cancelTween = () => {
      currentTween = null;
    };
    controls.addEventListener('start', cancelTween);

    const moveToPreset = (presetId: string, immediate = false) => {
      const preset = getCameraPreset(presetId);
      const targetPos = blToThree(preset.location);
      const targetLook = blToThree(preset.target);
      const aspect = Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1);
      const targetFov = lensMmToVerticalFov(preset.lensMm, aspect);

      if (immediate) {
        currentTween = null;
        camera.position.copy(targetPos);
        controls.target.copy(targetLook);
        camera.fov = targetFov;
        camera.updateProjectionMatrix();
        controls.update();
        return;
      }

      currentTween = {
        startPos: camera.position.clone(),
        endPos: targetPos,
        startTarget: controls.target.clone(),
        endTarget: targetLook,
        startFov: camera.fov,
        endFov: targetFov,
        elapsed: 0,
        duration: 0.52,
      };
    };

    triggerCameraRef.current = moveToPreset;

    const clearGlb = () => {
      if (activeGlb) {
        activeGlb.mixer?.stopAllAction();
        scene.remove(activeGlb.root);
        disposeObjectTree(activeGlb.root);
        activeGlb = null;
      }
      procedural.root.visible = true;
      setAssetMode('procedural');
      setGlbStatusText('Procedural 3D Lab');
    };

    const loadGlb = (url: string | null, revision: number) => {
      if (activeAbort) {
        activeAbort.abort();
        activeAbort = null;
      }

      if (!url) {
        clearGlb();
        return;
      }

      const controller = new AbortController();
      activeAbort = controller;
      const cacheBusted = `${url}${url.includes('?') ? '&' : '?'}v=${revision}`;

      fetch(cacheBusted, { signal: controller.signal, cache: 'no-cache' })
        .then(async (resp) => {
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const buffer = await resp.arrayBuffer();
          // Binary glTF magic header: 0x46546C67 ('glTF' LE)
          if (buffer.byteLength < 12 || new DataView(buffer).getUint32(0, true) !== 0x46546c67) {
            throw new Error('Invalid GLB binary header');
          }
          if (controller.signal.aborted) return;

          const loader = new GLTFLoader();
          loader.parse(
            buffer,
            '',
            (gltf: GLTF) => {
              if (controller.signal.aborted) {
                disposeObjectTree(gltf.scene);
                return;
              }
              if (activeGlb) {
                activeGlb.mixer?.stopAllAction();
                scene.remove(activeGlb.root);
                disposeObjectTree(activeGlb.root);
              }
              activeGlb = indexGlbBindings(gltf.scene, gltf.animations);
              scene.add(gltf.scene);
              procedural.root.visible = false;
              setAssetMode('glb');
              setGlbStatusText(
                activeGlb.clipCount > 0 ? 'Live Blender GLB (Anim)' : 'Live Blender GLB'
              );
            },
            () => {
              if (!controller.signal.aborted) {
                clearGlb();
              }
            }
          );
        })
        .catch(() => {
          if (!controller.signal.aborted) {
            clearGlb();
          }
        });
    };

    loadGlbRef.current = loadGlb;
    if (glbUrlRef.current) {
      loadGlb(glbUrlRef.current, glbRevisionRef.current);
    }

    let isContextLost = false;
    let isTabHidden = document.hidden;

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      isContextLost = true;
      setContextLost(true);
    };

    const handleContextRestored = () => {
      isContextLost = false;
      setContextLost(false);
    };

    const handleVisibility = () => {
      isTabHidden = document.hidden;
    };

    canvas.addEventListener('webglcontextlost', handleContextLost, false);
    canvas.addEventListener('webglcontextrestored', handleContextRestored, false);
    document.addEventListener('visibilitychange', handleVisibility);

    const resize = () => {
      const w = Math.max(container.clientWidth, 280);
      const h = Math.max(container.clientHeight, 200);
      const preset = getCameraPreset(activeCameraRef.current);
      camera.aspect = w / h;
      if (!currentTween) {
        camera.fov = lensMmToVerticalFov(preset.lensMm, w / h);
      }
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
      if (composer) {
        composer.setSize(w, h);
      }
      if (bloomPass) {
        bloomPass.setSize(Math.max(128, Math.floor(w / 2)), Math.max(128, Math.floor(h / 2)));
      }
    };

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(container);

    let rafId = 0;
    let initTimerId = 0;
    let prevMs = performance.now();
    let lastRenderEndMs = 0;
    const startMs = prevMs;
    const minIdleMs = isSoftwareRenderer ? 450 : 0;

    const animate = (nowMs: number) => {
      rafId = window.requestAnimationFrame(animate);
      if (isContextLost || isTabHidden) return;
      if (minIdleMs > 0 && nowMs - lastRenderEndMs < minIdleMs) return;

      const dtSec = Math.min((nowMs - prevMs) / 1000, 0.1);
      prevMs = nowMs;
      const timeSec = (nowMs - startMs) / 1000;

      // Smooth cubic ease-out camera transition
      if (currentTween) {
        currentTween.elapsed += dtSec;
        const u = Math.min(currentTween.elapsed / currentTween.duration, 1);
        const eased = 1 - Math.pow(1 - u, 3);
        camera.position.lerpVectors(currentTween.startPos, currentTween.endPos, eased);
        controls.target.lerpVectors(currentTween.startTarget, currentTween.endTarget, eased);
        camera.fov = THREE.MathUtils.lerp(currentTween.startFov, currentTween.endFov, eased);
        camera.updateProjectionMatrix();
        if (u >= 1) currentTween = null;
      }

      controls.update();

      const st = stationsRef.current;

      // Update 4 calibrated elemental PointLights in both GLB & procedural modes
      const argonEff = st.argon.enabled ? st.argon.intensity * Math.max(0.25, st.argon.voltage_kv / 5.0) : 0;
      const carbonFlicker = 0.92 + 0.08 * Math.sin(timeSec * 15.5) * Math.min(st.carbon.flame_turbulence, 2.5);
      const carbonEff = st.carbon.enabled ? st.carbon.intensity * carbonFlicker : 0;
      const hydrogenFlicker = 0.95 + 0.05 * Math.sin(timeSec * 22.0);
      const hydrogenEff = st.hydrogen.enabled ? st.hydrogen.intensity * hydrogenFlicker : 0;
      const neonEff = st.neon.enabled ? st.neon.intensity * Math.max(0.25, st.neon.voltage_kv / 5.0) : 0;

      argonLight.intensity = argonEff * 1.35;
      carbonLight.intensity = carbonEff * 1.6;
      hydrogenLight.intensity = hydrogenEff * 0.78;
      neonLight.intensity = neonEff * 1.45;

      if (procedural.root.visible) {
        procedural.update(st, timeSec, dtSec);
      }

      if (activeGlb) {
        // Detect OFF -> ON station switches for transient breakdown arcs & Hydrogen vortex puff
        if (st.argon.enabled && !prevGlbEnabled.argon) glbArgonArcTimer = 0.36;
        if (st.neon.enabled && !prevGlbEnabled.neon) glbNeonArcTimer = 0.42;
        if (st.hydrogen.enabled && !prevGlbEnabled.hydrogen) glbHydrogenVortexTimer = 0.46;
        prevGlbEnabled.argon = st.argon.enabled;
        prevGlbEnabled.carbon = st.carbon.enabled;
        prevGlbEnabled.hydrogen = st.hydrogen.enabled;
        prevGlbEnabled.neon = st.neon.enabled;

        glbArgonArcTimer = Math.max(0, glbArgonArcTimer - dtSec);
        glbNeonArcTimer = Math.max(0, glbNeonArcTimer - dtSec);
        glbHydrogenVortexTimer = Math.max(0, glbHydrogenVortexTimer - dtSec);

        const arShimmer = 1 + 0.04 * Math.sin(timeSec * 12.5);
        const neShimmer = 1 + 0.04 * Math.sin(timeSec * 13.8 + 1.1);
        const argonOn = st.argon.enabled && st.argon.intensity > 0.01 && st.argon.voltage_kv >= 1.2;
        const neonOn = st.neon.enabled && st.neon.intensity > 0.01 && st.neon.voltage_kv >= 1.2;
        const carbonOn = st.carbon.enabled && st.carbon.intensity > 0.01;
        const hydrogenOn = st.hydrogen.enabled && st.hydrogen.intensity > 0.01;

        setEmissiveOnObjects(activeGlb.argonCore, argonOn, argonEff * 3.6 * arShimmer);
        setEmissiveOnObjects(activeGlb.neonCore, neonOn, neonEff * 3.9 * neShimmer);
        setEmissiveOnObjects(activeGlb.carbonCone, carbonOn, carbonEff * 2.8);
        setEmissiveOnObjects(activeGlb.carbonPlume, carbonOn, carbonEff * 3.4);
        setEmissiveOnObjects(activeGlb.hydrogenPlume, hydrogenOn, hydrogenEff * 1.9);

        // W1/W5: Cycle per-frame fractal breakdown arcs briefly on ignition, strictly hidden in steady state
        const showArArc = argonOn && glbArgonArcTimer > 0.01 && activeGlb.argonArcs.length > 0;
        const arIdx = showArArc
          ? Math.floor(((0.36 - glbArgonArcTimer) / 0.36) * activeGlb.argonArcs.length) % activeGlb.argonArcs.length
          : -1;
        activeGlb.argonArcs.forEach((arc, i) => {
          setEmissiveOnObjects([arc], showArArc && i === arIdx, 18.0);
        });

        const showNeArc = neonOn && glbNeonArcTimer > 0.01 && activeGlb.neonArcs.length > 0;
        const neIdx = showNeArc
          ? Math.floor(((0.42 - glbNeonArcTimer) / 0.42) * activeGlb.neonArcs.length) % activeGlb.neonArcs.length
          : -1;
        activeGlb.neonArcs.forEach((arc, i) => {
          setEmissiveOnObjects([arc], showNeArc && i === neIdx, 20.0);
        });

        // Hydrogen starting vortex puff during OFF -> ON ignition
        const showHVortex = hydrogenOn && glbHydrogenVortexTimer > 0.01;
        setEmissiveOnObjects(activeGlb.hydrogenVortex, showHVortex, showHVortex ? 4.5 * (glbHydrogenVortexTimer / 0.46) : 0);
        for (const v of activeGlb.hydrogenVortex) {
          if (showHVortex) {
            const p = 1.0 - glbHydrogenVortexTimer / 0.46;
            const sc = 0.55 + p * 0.95;
            v.scale.set(sc, sc, sc);
          }
        }

        // Flame scale & sway flicker (preserves GLB rest baseScale)
        for (const obj of activeGlb.carbonPlume) {
          const base = obj.userData.baseScale as THREE.Vector3 | undefined;
          const s = 1 + 0.045 * Math.sin(timeSec * 14.0) * Math.min(st.carbon.flame_turbulence, 3.0);
          if (base instanceof THREE.Vector3) {
            obj.scale.set(base.x, base.y * s, base.z);
          } else {
            obj.scale.set(1, s, 1);
          }
        }
        for (const obj of activeGlb.hydrogenPlume) {
          const base = obj.userData.baseScale as THREE.Vector3 | undefined;
          const s = 1 + 0.025 * Math.sin(timeSec * 19.0) * Math.min(st.hydrogen.flame_turbulence, 3.0);
          if (base instanceof THREE.Vector3) {
            obj.scale.set(base.x, base.y * s, base.z);
          } else {
            obj.scale.set(1, s, 1);
          }
        }

        // Faceted pilot jewel glow & smooth RHR actuator kinematics (W2)
        for (const jewel of activeGlb.argonJewel) {
          setEmissiveOnObjects([jewel], true, st.argon.enabled ? 2.1 : 0.0);
        }
        for (const jewel of activeGlb.neonJewel) {
          setEmissiveOnObjects([jewel], true, st.neon.enabled ? 2.1 : 0.0);
        }
        const lerpAlpha = Math.min(1, dtSec * 12);
        for (const toggle of activeGlb.argonToggle) {
          toggle.rotation.x = THREE.MathUtils.lerp(toggle.rotation.x, st.argon.enabled ? -0.384 : 0.384, lerpAlpha);
        }
        for (const toggle of activeGlb.neonToggle) {
          toggle.rotation.x = THREE.MathUtils.lerp(toggle.rotation.x, st.neon.enabled ? -0.384 : 0.384, lerpAlpha);
        }
        for (const valve of activeGlb.carbonValve) {
          valve.rotation.y = THREE.MathUtils.lerp(valve.rotation.y, st.carbon.enabled ? 0 : -Math.PI / 2, lerpAlpha);
        }
        for (const valve of activeGlb.hydrogenValve) {
          valve.rotation.y = THREE.MathUtils.lerp(valve.rotation.y, st.hydrogen.enabled ? 0 : -Math.PI / 2, lerpAlpha);
        }
        for (const needle of activeGlb.carbonNeedle) {
          const restX = typeof needle.userData.restRotX === 'number' ? needle.userData.restRotX : 0;
          needle.rotation.x = THREE.MathUtils.lerp(
            needle.rotation.x,
            st.carbon.enabled ? restX + 0.611 : restX,
            lerpAlpha
          );
        }
      }

      if (composer && bloomEnabledRef.current) {
        composer.render();
      } else {
        renderer.render(scene, camera);
      }
      lastRenderEndMs = performance.now();
    };

    // Render first frame synchronously on hardware GPUs; on software WebGL (SwiftShader), yield
    // 80ms first so App.tsx finishes /api/health + /api/scene hydration before shader compilation.
    const paintInitialFrame = () => {
      procedural.update(stationsRef.current, 0, 0.016);
      if (composer && bloomEnabledRef.current) {
        composer.render();
      } else {
        renderer.render(scene, camera);
      }
      lastRenderEndMs = performance.now();
      rafId = window.requestAnimationFrame(animate);
    };

    if (isSoftwareRenderer) {
      initTimerId = window.setTimeout(paintInitialFrame, 80);
    } else {
      paintInitialFrame();
    }

    return () => {
      if (initTimerId) window.clearTimeout(initTimerId);
      window.cancelAnimationFrame(rafId);
      triggerCameraRef.current = null;
      loadGlbRef.current = null;
      if (activeAbort) activeAbort.abort();
      resizeObserver.disconnect();
      document.removeEventListener('visibilitychange', handleVisibility);
      canvas.removeEventListener('webglcontextlost', handleContextLost);
      canvas.removeEventListener('webglcontextrestored', handleContextRestored);
      controls.removeEventListener('start', cancelTween);
      controls.dispose();
      if (activeGlb) {
        activeGlb.mixer?.stopAllAction();
        scene.remove(activeGlb.root);
        disposeObjectTree(activeGlb.root);
      }
      scene.remove(procedural.root);
      procedural.dispose();
      if (envRT) {
        scene.environment = null;
        envRT.dispose();
      }
      if (outputPass) outputPass.dispose();
      if (bloomPass) bloomPass.dispose();
      if (composer) composer.dispose();
      renderer.dispose();
      canvas.remove();
    };
    };

    // Defer heavy WebGL/SwiftShader bootstrap by 120ms so parent App.tsx completes /api/health
    // and /api/scene hydration (mounting <video>, hero plates & MCP tools) before software GL compiles shaders.
    const bootTimer = window.setTimeout(() => {
      if (!disposed) {
        innerCleanup = bootViewport();
      }
    }, 120);

    return () => {
      disposed = true;
      window.clearTimeout(bootTimer);
      if (innerCleanup) {
        innerCleanup();
        innerCleanup = null;
      }
    };
  }, []);

  if (webglUnavailable) {
    return (
      <InteractiveSvgLabFallback
        stations={stations}
        activeCamera={activeCamera}
        reason="WebGL 3D context unavailable in this browser"
      />
    );
  }

  return (
    <div className="viewport-canvas-shell">
      <div ref={containerRef} className="viewport-canvas-mount" />
      {contextLost && (
        <div className="viewport-context-lost" role="status">
          WebGL context lost — awaiting automatic restoration…
        </div>
      )}
      <div className="viewport-hud-bottom" aria-hidden="true">
        <span className="hud-chip">
          <span className={`hud-dot ${assetMode === 'glb' ? 'dot-ok' : 'dot-brass'}`} />
          {glbStatusText}
        </span>
        <span className="hud-chip hud-mono">CAM: {activeCamera}</span>
        <span className="hud-chip hud-hint">Drag to orbit · Scroll to zoom</span>
      </div>
    </div>
  );
}
