import type { ElementId, LabPreset, McpToolDefinition, StationState } from '../api/client';

export interface ElementMeta {
  id: ElementId;
  name: string;
  formula: string;
  tapeLines: readonly string[];
  mode: 'discharge' | 'flame';
  xMeters: number;
  wavelengthLabel: string;
  apparatusLabel: string;
  specBadge: string;
  accentHex: string;
  secondaryHex: string;
  defaultState: StationState;
}

export const ELEMENT_ORDER: readonly ElementId[] = ['argon', 'carbon', 'hydrogen', 'neon'];

export const ELEMENT_METADATA: Record<ElementId, ElementMeta> = {
  argon: {
    id: 'argon',
    name: 'Argon',
    formula: 'Ar',
    tapeLines: ['Argon'],
    mode: 'discharge',
    xMeters: -0.54,
    wavelengthLabel: '415–470 nm · Blue-Violet Plasma',
    apparatusLabel: 'Plücker Tube · G-5000 CH. 1',
    specBadge: '4.2 Torr · 18 mA RMS',
    accentHex: '#8a6bff',
    secondaryHex: '#d8ccff',
    defaultState: {
      enabled: true,
      intensity: 1.35,
      voltage_kv: 5.0,
      flame_turbulence: 1.0,
    },
  },
  carbon: {
    id: 'carbon',
    name: 'Carbon',
    formula: 'CH₄',
    tapeLines: ['Carbon', '(CH₄)'],
    mode: 'flame',
    xMeters: -0.18,
    wavelengthLabel: '473/516 nm C₂ Cone + Soot Plume',
    apparatusLabel: 'Tirrill H-4000 · Partial Air Collar',
    specBadge: 'CH₄ Premix · Dual Zone',
    accentHex: '#ff9e2c',
    secondaryHex: '#19e6e0',
    defaultState: {
      enabled: true,
      intensity: 1.45,
      voltage_kv: 5.0,
      flame_turbulence: 1.15,
    },
  },
  hydrogen: {
    id: 'hydrogen',
    name: 'Hydrogen',
    formula: 'H₂',
    tapeLines: ['Hydrogen'],
    mode: 'flame',
    xMeters: 0.18,
    wavelengthLabel: '434/486 nm · Slender Sapphire',
    apparatusLabel: 'Tirrill H-4000 · Open Air Collar',
    specBadge: 'H₂ Jet · Low Luminosity',
    accentHex: '#5c9dff',
    secondaryHex: '#b8d8ff',
    defaultState: {
      enabled: true,
      intensity: 1.05,
      voltage_kv: 5.0,
      flame_turbulence: 0.85,
    },
  },
  neon: {
    id: 'neon',
    name: 'Neon',
    formula: 'Ne',
    tapeLines: ['Neon'],
    mode: 'discharge',
    xMeters: 0.54,
    wavelengthLabel: '585–640 nm · Fiery Crimson',
    apparatusLabel: 'Plücker Tube · G-5000 CH. 4',
    specBadge: '5.5 Torr · 18 mA RMS',
    accentHex: '#ff3520',
    secondaryHex: '#ff9b70',
    defaultState: {
      enabled: true,
      intensity: 1.4,
      voltage_kv: 5.0,
      flame_turbulence: 1.0,
    },
  },
};

export function createDefaultStations(): Record<ElementId, StationState> {
  return {
    argon: { ...ELEMENT_METADATA.argon.defaultState },
    carbon: { ...ELEMENT_METADATA.carbon.defaultState },
    hydrogen: { ...ELEMENT_METADATA.hydrogen.defaultState },
    neon: { ...ELEMENT_METADATA.neon.defaultState },
  };
}

export interface LabPresetOption {
  id: LabPreset;
  label: string;
  description: string;
  stations: Record<ElementId, StationState>;
  recommendedCamera: string;
}

export const LAB_PRESETS: readonly LabPresetOption[] = [
  {
    id: 'full_lit',
    label: 'full_lit — All 4 Elements Active',
    description: 'Symmetrical S19 finale state with Argon, Carbon, Hydrogen, and Neon lit.',
    recommendedCamera: 'hero_wide',
    stations: createDefaultStations(),
  },
  {
    id: 'triptych_unlit_neon',
    label: 'triptych_unlit_neon — S14 Triptych',
    description: 'Argon, Carbon & Hydrogen active; Neon unlit clear borosilicate glass.',
    recommendedCamera: 'triptych_maxres',
    stations: {
      argon: { enabled: true, intensity: 1.25, voltage_kv: 5.0, flame_turbulence: 1.0 },
      carbon: { enabled: true, intensity: 1.5, voltage_kv: 5.0, flame_turbulence: 1.2 },
      hydrogen: { enabled: true, intensity: 1.1, voltage_kv: 5.0, flame_turbulence: 0.9 },
      neon: { enabled: false, intensity: 0.0, voltage_kv: 0.0, flame_turbulence: 1.0 },
    },
  },
  {
    id: 'argon_solo',
    label: 'argon_solo — Act 1 Argon Only',
    description: 'Act 1 reveal (S04): Argon striated violet plasma active; other stations off.',
    recommendedCamera: 'S04',
    stations: {
      argon: { enabled: true, intensity: 1.5, voltage_kv: 5.0, flame_turbulence: 1.0 },
      carbon: { enabled: false, intensity: 0.0, voltage_kv: 5.0, flame_turbulence: 1.0 },
      hydrogen: { enabled: false, intensity: 0.0, voltage_kv: 5.0, flame_turbulence: 1.0 },
      neon: { enabled: false, intensity: 0.0, voltage_kv: 0.0, flame_turbulence: 1.0 },
    },
  },
  {
    id: 'all_off',
    label: 'all_off — Dark Lab Standby',
    description: 'All HV PSUs switched OFF and brass gas valves closed for apparatus inspection.',
    recommendedCamera: 'hero_wide',
    stations: {
      argon: { enabled: false, intensity: 0.0, voltage_kv: 0.0, flame_turbulence: 1.0 },
      carbon: { enabled: false, intensity: 0.0, voltage_kv: 5.0, flame_turbulence: 1.0 },
      hydrogen: { enabled: false, intensity: 0.0, voltage_kv: 5.0, flame_turbulence: 1.0 },
      neon: { enabled: false, intensity: 0.0, voltage_kv: 0.0, flame_turbulence: 1.0 },
    },
  },
  {
    id: 'animated_20shot',
    label: 'animated_20shot — Full 840-Frame Film',
    description: 'Complete 24 fps 20-shot choreography (S01–S20) with animated toggles & valves.',
    recommendedCamera: 'S19',
    stations: createDefaultStations(),
  },
];

/**
 * Authoritative read-only reference catalog for all 13 verified M1 MCP tools.
 * Used strictly for schema inspection when backend is offline — NEVER fakes execution.
 */
export const CANONICAL_MCP_TOOLS: readonly McpToolDefinition[] = [
  {
    name: 'blender_health',
    title: 'Blender Bridge Health',
    description: 'Check Blender 5.2.5 LTS bridge connectivity, version, OIDN support, and registered commands.',
    inputSchema: { type: 'object', properties: {}, required: [] },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'get_scene_info',
    title: 'Get Scene Info',
    description: 'Inspect Blender scene collections, objects, active camera, render settings, and optional materials.',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Optional substring filter on object names' },
        collection: { type: 'string', description: 'Optional collection filter' },
        include_materials: { type: 'boolean', default: false },
        limit: { type: 'integer', default: 50 },
      },
      required: [],
    },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'get_object_info',
    title: 'Get Object Info',
    description: 'Inspect transform, bounding box, modifiers, materials, and mesh counts for a named Blender object.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string', description: 'Exact Blender object name (e.g. Argon_Plasma_Core)' },
      },
      required: ['name'],
    },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'build_elements_lab',
    title: 'Build Gemini Elements 3D Lab',
    description: 'Build the procedural 4-station dark laboratory bench scene with optional preset and station overrides.',
    inputSchema: {
      type: 'object',
      properties: {
        preset: {
          type: 'string',
          enum: ['full_lit', 'triptych_unlit_neon', 'argon_solo', 'all_off', 'animated_20shot'],
          default: 'full_lit',
        },
        stations: { type: 'object', description: 'Optional per-element overrides' },
        reset_scene: { type: 'boolean', default: true },
      },
      required: [],
    },
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
  },
  {
    name: 'configure_element_station',
    title: 'Configure Element Station',
    description: 'Toggle and tune an individual station (argon, carbon, hydrogen, neon) intensity, voltage, or turbulence.',
    inputSchema: {
      type: 'object',
      properties: {
        element: { type: 'string', enum: ['argon', 'carbon', 'hydrogen', 'neon'] },
        enabled: { type: 'boolean' },
        intensity: { type: 'number', default: 1.0 },
        flame_turbulence: { type: 'number', default: 1.0 },
        voltage_kv: { type: 'number', default: 5.0 },
      },
      required: ['element', 'enabled'],
    },
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'set_camera_view',
    title: 'Set Camera View',
    description: 'Move and configure the active Blender camera using a canonical preset (hero_wide..S19) or explicit vectors.',
    inputSchema: {
      type: 'object',
      properties: {
        preset: { type: 'string', default: 'hero_wide' },
        location: { type: 'array', items: { type: 'number' } },
        target: { type: 'array', items: { type: 'number' } },
        lens_mm: { type: 'number', default: 50.0 },
        dof_fstop: { type: 'number' },
      },
      required: [],
    },
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'create_or_update_object',
    title: 'Create or Update Object',
    description: 'Create or update a primitive mesh or empty inside a Blender collection.',
    inputSchema: {
      type: 'object',
      properties: {
        name: { type: 'string' },
        primitive: { type: 'string', enum: ['CUBE', 'SPHERE', 'CYLINDER', 'CONE', 'TORUS', 'PLANE', 'EMPTY'] },
        location: { type: 'array', items: { type: 'number' } },
        rotation: { type: 'array', items: { type: 'number' } },
        scale: { type: 'array', items: { type: 'number' } },
        collection: { type: 'string' },
      },
      required: ['name', 'primitive', 'location'],
    },
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'set_material',
    title: 'Set Principled BSDF Material',
    description: 'Configure Principled BSDF PBR and emission sockets on a Blender object.',
    inputSchema: {
      type: 'object',
      properties: {
        object_name: { type: 'string' },
        material_name: { type: 'string' },
        base_color: { type: 'array', items: { type: 'number' } },
        metallic: { type: 'number' },
        roughness: { type: 'number' },
        ior: { type: 'number' },
        transmission: { type: 'number' },
        emission_color: { type: 'array', items: { type: 'number' } },
        emission_strength: { type: 'number' },
      },
      required: ['object_name', 'material_name'],
    },
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'render_preview',
    title: 'Render Preview PNG',
    description: 'Render a fast Cycles CPU preview PNG into jailed artifacts/ and optionally return inline ImageContent.',
    inputSchema: {
      type: 'object',
      properties: {
        camera: { type: 'string', default: 'hero_wide' },
        frame: { type: 'integer' },
        width: { type: 'integer', default: 640 },
        height: { type: 'integer', default: 360 },
        samples: { type: 'integer', default: 24 },
        engine: { type: 'string', enum: ['CYCLES', 'BLENDER_WORKBENCH', 'BLENDER_EEVEE'], default: 'CYCLES' },
        denoise: { type: 'boolean', default: true },
        glare: { type: 'boolean', default: true },
        output_name: { type: 'string' },
        return_image: { type: 'boolean', default: true },
      },
      required: [],
    },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'render_final',
    title: 'Render Final Hero PNG',
    description: 'Render a 1280×720 Cycles CPU + OIDN + AgX - Punchy + Fog Glow hero still into artifacts/.',
    inputSchema: {
      type: 'object',
      properties: {
        camera: { type: 'string', default: 'hero_wide' },
        frame: { type: 'integer' },
        width: { type: 'integer', default: 1280 },
        height: { type: 'integer', default: 720 },
        samples: { type: 'integer', default: 64 },
        denoise: { type: 'boolean', default: true },
        glare: { type: 'boolean', default: true },
        output_name: { type: 'string' },
        return_image: { type: 'boolean', default: false },
      },
      required: [],
    },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'export_scene',
    title: 'Export Scene Artifact',
    description: 'Export the active Blender scene to a path-jailed file in artifacts/ (glb, gltf, blend, obj, stl).',
    inputSchema: {
      type: 'object',
      properties: {
        format: { type: 'string', enum: ['glb', 'gltf', 'blend', 'obj', 'stl'] },
        output_name: { type: 'string' },
        apply_modifiers: { type: 'boolean', default: true },
        draco: { type: 'boolean', default: false },
      },
      required: ['format', 'output_name'],
    },
    annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
  {
    name: 'execute_blender_code',
    title: 'Execute Blender Python Code',
    description: 'Run Python inside Blender guarded by deny-by-default AST safe_mode (BLENDER_MCP_SAFE_MODE=1).',
    inputSchema: {
      type: 'object',
      properties: {
        code: { type: 'string', description: 'Python code operating on bpy/bmesh/mathutils' },
        timeout_sec: { type: 'number', default: 60.0 },
      },
      required: ['code'],
    },
    annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
  },
  {
    name: 'inspect_bpy_api',
    title: 'Inspect Live Blender 5.2 bpy API',
    description: 'Introspect a live Blender 5.2 Python API symbol rooted under bpy, bmesh, mathutils, or gpu.',
    inputSchema: {
      type: 'object',
      properties: {
        symbol: { type: 'string', description: 'e.g. bpy.types.CompositorNodeGlare' },
      },
      required: ['symbol'],
    },
    annotations: { readOnlyHint: true, destructiveHint: false, idempotentHint: true, openWorldHint: false },
  },
];

const TOOL_DEFAULT_TEMPLATES: Record<string, Record<string, unknown>> = {
  blender_health: {},
  get_scene_info: { include_materials: false, limit: 30 },
  get_object_info: { name: 'Argon_Plasma_Core' },
  build_elements_lab: { preset: 'full_lit', reset_scene: true },
  configure_element_station: { element: 'neon', enabled: true, intensity: 1.5, voltage_kv: 5.0 },
  set_camera_view: { preset: 'hero_wide' },
  create_or_update_object: { name: 'Test_Marker', primitive: 'SPHERE', location: [0.0, 0.0, 0.25], scale: [0.03, 0.03, 0.03] },
  set_material: {
    object_name: 'Neon_Plasma_Core',
    material_name: 'Neon_Plasma_Mat',
    emission_color: [1.0, 0.2, 0.12, 1.0],
    emission_strength: 12.0,
  },
  render_preview: { camera: 'hero_wide', width: 640, height: 360, samples: 24, return_image: true },
  render_final: { camera: 'S19', width: 1280, height: 720, samples: 48, return_image: false },
  export_scene: { format: 'glb', output_name: 'neon_elements_lab.glb' },
  execute_blender_code: { code: 'import bpy\nresult = {"objects": len(bpy.data.objects), "scene": bpy.context.scene.name}' },
  inspect_bpy_api: { symbol: 'bpy.types.CompositorNodeGlare' },
};

export function getDefaultArgsTemplate(tool: McpToolDefinition): string {
  if (TOOL_DEFAULT_TEMPLATES[tool.name]) {
    return JSON.stringify(TOOL_DEFAULT_TEMPLATES[tool.name], null, 2);
  }
  const props = tool.inputSchema?.properties ?? {};
  const required = new Set(tool.inputSchema?.required ?? []);
  const template: Record<string, unknown> = {};
  for (const [key, schema] of Object.entries(props)) {
    if ('default' in schema) {
      template[key] = schema.default;
    } else if (required.has(key)) {
      const t = schema.type;
      if (t === 'boolean') template[key] = true;
      else if (t === 'number' || t === 'integer') template[key] = 0;
      else if (t === 'array') template[key] = [];
      else if (t === 'object') template[key] = {};
      else template[key] = '';
    }
  }
  return JSON.stringify(template, null, 2);
}
