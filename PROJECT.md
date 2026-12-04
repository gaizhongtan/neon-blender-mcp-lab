# Project: neon-blender-mcp-lab (`Gemini Elements 3D: Gemini 4 Neon` — Blender MCP Lab Bench)

**Original Request**: `完全复现这个： Blender MCP 实验台：https://www.youtube.com/watch?v=xW3OcKd1G5E`
**Reference Film**: Google's official launch video `"Gemini Elements 3D: Gemini 4 Neon"` (YouTube `xW3OcKd1G5E` / Sundar Pichai X mirror `2123184309137965524`, Nov 18, 2026; 35.0s, 1920×1080, 24.0 fps, 840 frames, 48 kHz stereo AAC).
**Survey Sources**:
- `.agents/teamwork/explorer_survey_1/handoff.md` (workspace, VM hardware/toolchain, 1280×720 HD frames)
- `.agents/teamwork/spec_miner_survey_2/handoff.md` (exact 1920×1080 24 fps 20-shot `f000–f839` storyboard, audio RMS profile, verbatim 1080p inscriptions)
- `.agents/teamwork/spec_miner_survey_3/handoff.md` (Blender 5.2.5 LTS headless constraints, Blender Lab `\0` TCP protocol, MCP Python SDK v2 `MCPServer`, security guardrails, Web Workbench contracts)

---

## Architecture

A complete, genuine 4-layer reproduction uniting:
1. **Real Blender 5.2.5 LTS Engine + Dual-Mode Bridge Addon (`blender_addon/`)** — pure stdlib + `bpy` Blender 5.1+/5.2 Extension supporting both headless `--background` blocking `select` daemon mode (since `bpy.app.timers` does not fire in `--background`) and interactive GUI `bpy.app.timers` mode over loopback TCP `127.0.0.1:9876` (`\0`-delimited UTF-8 JSON, 10 MiB max, optional HMAC-SHA256 auth, `WeakSandboxForLLM`).
2. **Standards-Compliant MCP Server (`mcp_server/`)** — Python 3.12 + official `mcp>=2.0,<3` (`from mcp.server import MCPServer`) supporting BOTH `stdio` (strictly zero non-protocol bytes on `stdout`) and `Streamable HTTP` (`/mcp` with `Origin` validation), natively compatible with MCP `2026-07-28` and `2025-11-25`, guarded by deny-by-default AST `safe_mode.py` (`BLENDER_MCP_SAFE_MODE=1`) and `realpath` path jail (`artifacts/`).
3. **Procedural Photorealistic "Gemini Elements 3D" Scene, VFX, 20-Shot Film & Stereo Audio Pipeline (`scene_builder/` + `scripts/build_and_render_via_mcp.py`)** — driven **through our own MCP server** to build the exact 4-station dark laboratory bench (`Argon`, `Carbon (CH₄)`, `Hydrogen`, `Neon`), save `.blend`, export glTF/GLB (with glTF-friendly emissive/transmission proxies), render high-resolution Cycles CPU (`OIDN` + `AgX - Punchy` + Blender 5.x CPU Compositor `Fog Glow`) hero stills matching key video shots, and render + mux the complete 35.0s, 24 fps (840-frame) 20-shot showcase film with 48 kHz stereo physics-synced sound design.
4. **Interactive 3D Web Workbench (`workbench_api/` + `web/`)** — FastAPI/Starlette server mounting `/mcp` + REST `/api/*` + WebSocket `/ws/events` + single-flight Blender daemon/render supervisor + jailed `/artifacts/*`, paired with a Vite + React + TypeScript + Three.js interactive workbench UI (real-time GLB 3D viewport with OrbitControls & Bloom, Cycles Render Plate gallery/comparator, 20-shot MP4 film player, 4-station elemental controls & camera presets, live MCP Tool Inspector & JSON-RPC trace console).

```
MCP Clients (Antigravity / Claude / Codex / CLI / Tests)
   ├── stdio (JSON-RPC 2.0, clean stdout)
   └── Streamable HTTP POST /mcp (Origin-checked)
            │
            ▼
[mcp_server/] Python 3.12 · mcp>=2.0 MCPServer · AST safe_mode · Path Jail
   ├── \0-delimited TCP JSON (127.0.0.1:9876 + optional HMAC)
   └── Ephemeral CLI runner (blender --background --factory-startup, stdin=DEVNULL)
            │
            ▼
[blender_addon/] + [scene_builder/] Blender 5.2.5 LTS (bundled Py 3.13, Cycles CPU + OIDN + glTF 2.0)
   ├── artifacts/neon_elements_lab.blend
   ├── artifacts/neon_elements_lab.glb
   ├── artifacts/renders/*.png  (Cycles CPU hero stills matching S02/S04/S08/S12/S14/S16/S18/S19/S20)
   └── artifacts/gemini_elements_3d_reproduction.mp4 (35.0s, 24fps, 840 frames, 48kHz stereo AAC)
            │
            ▼
[workbench_api/] FastAPI/Starlette (/mcp, /api/*, /ws/events, /artifacts/*, single-flight supervisor)
            │
            ▼
[web/] Vite + React + TypeScript + Three.js Interactive 3D Lab Workbench ("Blender MCP 实验台")
```

---

## Feature Inventory

Every feature discovered during Step 0 Survey is assigned to a specific Milestone (zero unassigned):

| # | Feature | Description | Milestone | Source |
|---|---|---|---|---|
| F01 | Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap | Idempotent installer (`scripts/install_blender.sh`) downloading official `blender-5.2.5-linux-x64.tar.xz` (bundled Python 3.13, Cycles CPU, OIDN, glTF 2.0) to `/opt/blender-5.2.5` (symlinked to `/usr/local/bin/blender`) and installing `ffmpeg`, outside the git repo | M1 | survey_1, survey_3 |
| F02 | Dual-Mode Blender 5.2 Bridge Extension (`\0` TCP) | Blender 5.1+/5.2 extension (`blender_manifest.toml`) + headless `--background` blocking `select` daemon (`execute_blocking.py`) and GUI `bpy.app.timers` mode (`execute_interactive.py`) on `127.0.0.1:9876` using `\0`-delimited UTF-8 JSON (10 MiB limit, 10s read / 30s drain timeouts, optional HMAC-SHA256 token auth, `WeakSandboxForLLM`) | M1 | survey_1, survey_3 |
| F03 | Ephemeral Headless CLI Subprocess Fallback | Isolated `blender --background --factory-startup --python ...` execution with `stdin=subprocess.DEVNULL`, timeouts, output caps, and SHA-256 save receipts | M1 | survey_3 |
| F04 | MCP Server Dual Transport (`stdio` + Streamable HTTP) | Official `mcp>=2.0,<3` (`from mcp.server import MCPServer`) supporting `stdio` (zero stdout pollution, logs strictly to `stderr`) and `Streamable HTTP` (`/mcp` with `Origin` validation → `403` on invalid Origin), serving MCP `2026-07-28` and `2025-11-25` | M1 | survey_3 |
| F05 | MCP Tools, Resources, Prompts & Live `bpy` Introspection | 13 MCP tools (`blender_health`, `get_scene_info`, `get_object_info`, `build_elements_lab`, `configure_element_station`, `set_camera_view`, `create_or_update_object`, `set_material`, `render_preview`, `render_final`, `export_scene`, `execute_blender_code`, `inspect_bpy_api`), 5 `blender://` resources, 3 workflow prompts, `ToolAnnotations`, `ImageContent`, `isError=True` error handling | M1 | survey_3 |
| F06 | Security Guardrails (AST Safe Mode & Path Jail) | Deny-by-default AST validator (`BLENDER_MCP_SAFE_MODE=1` default) rejecting `os`/`subprocess`/`socket`/`eval`/`exec`/dunder escapes/`bpy.ops.script.*`/`wm.append` with line diagnostics; `realpath` path jail restricting all file I/O to `artifacts/`; loopback binding; script auto-run disabled | M1 | survey_3 |
| F07 | Dark Laboratory Benchtop, Architecture & Bokeh Glassware | Satin-matte dark charcoal/slate epoxy benchtop with chamfered front edge & subtle micro-roughness smudges catching 4-color specular reflections, rear dark matte backsplash curb, dark vertical-paneled back wall, and softly out-of-focus background glassware (far-left amber/red-capped reagent bottles, far-right amber bottles/Erlenmeyer silhouettes) | M2 | survey_1, survey_2, survey_3 |
| F08 | 4-Station Symmetrical Grid & Rear Brass `GAS` Turret Valves + Hoses | Linear 4-column Cartesian grid (`Argon`, `Carbon`, `Hydrogen`, `Neon`); 4 brushed-brass benchtop gas cocks along rear row with recessed circular navy-blue enamel `GAS` medallions, rotatable 90° CCW tapered levers, chrome screws, serrated barbs; clamped matte-black flexible rubber hoses (with slotted worm-gear clamps) feeding Carbon & Hydrogen burners; Argon & Neon rear valves closed & unconnected | M2 | survey_1, survey_2, survey_3 |
| F09 | Hero Tirrill Bunsen Burners (`H-4000 / TIRRILL USA`) | Pebbled cast-iron hexagonal flanged base with raised cast lettering `H-4000` / bar / `TIRRILL USA` + rear lug; brass T-manifold + side screw plug; hex packing nut + diamond-knurled brass needle-valve wheel w/ recessed slotted screw; rotary brass slotted air collar (partially closed on Carbon, fully open exposing internal conical brass spud jet on Hydrogen); twin-grooved polished steel barrel with rainbow thermal-tempering oxidation (straw→amber→magenta→cobalt→gunmetal); slotted stainless flame-stabilizer crown (~12–16 pilot slots) | M2 | survey_1, survey_2 |
| F10 | Plücker/Geissler Glass Discharge Tubes & Brass HV Sockets | Used on Argon (Station 1) & Neon (Station 4): Tirrill lower stand + custom machined brass HV socket adapter (hex coupling nut, black O-ring, 3 horizontal ribs, twin stainless screws, 3-row diamond-knurled collar, copper/red phenolic rim) + double-walled clear borosilicate (`IOR 1.47`) constricted-capillary Plücker glass tube + internal dark metallic hollow cathode/anode cups + rubber-booted top HV clip | M2 | survey_1, survey_2, survey_3 |
| F11 | Dual Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV Power Supplies | Flanking far-left (Argon) and far-right (Neon): wrinkle-finish charcoal metal chassis with stepped flange, 4 top screws, side cooling louvers; 4-rivet anodized aluminum front plaque (`[⚡] DANGER [⚡]` red band, `5,000 V AC · HIGH VOLTAGE`, `CH. 1 — ARGON (Ar) TUBE · 4.2 Torr` vs `CH. 4 — NEON (Ne) TUBE · 5.5 Torr`, `18 mA RMS`, `CENTRAL SCIENTIFIC CO. · CHICAGO, USA · LUMINOUS SPECTRUM SUPPLY`, `MODEL G-5000 · 60 Hz`, `DISCONNECT BEFORE SERVICING`, `S/N 54-0017` / `54-0024`); chrome SPST bat-handle toggle, faceted jewel pilot lamp (amethyst left / ruby right), glossy scalloped Bakelite dial w/ tick ring; **horizontally mirrored** top porcelain insulators (outer shorter 3–4 shed white, inner taller 5–6 shed maroon w/ brass finials) + arched black HV leads to top & lower tube electrodes | M2 | survey_1, survey_2 |
| F12 | Hand-Torn Crinkled Crepe Masking Tape Bench Labels | Flat off-white/beige crinkled crepe-paper tape strips with jagged asymmetric hand-torn edges and felt-tip handwritten black marker text placed in front of each base: `Argon`, stacked double strip `Carbon` + `(CH₄)`, `Hydrogen`, `Neon` | M2 | survey_1, survey_2 |
| F13 | Argon (`Ar`) Breakdown Arcs & Striated Blue-Violet Plasma VFX | Animated branching white-violet electrical breakdown sparks (`S03 f078–f085`) transitioning into royal blue-violet/lavender horizontally striated volumetric/layered plasma (`#6A4CFF`–`#D8CCFF`, bright capillary core, cathode dark space), violet benchtop specular reflections, and glTF-friendly emissive proxy | M3 | survey_1, survey_2, survey_3 |
| F14 | Carbon (`CH₄`) Ignition Latency, C₂ Swan Cone & Luminous Soot Flame VFX | ~5-frame unlit gas-travel pause (`S08 f242–f246`), erupting into sharp bright electric cyan-turquoise C₂ Swan-band premix inner cone (~473/516 nm) + tall (~1.5× barrel height) turbulent flickering golden-orange incandescent carbon soot plume + faint trailing smoke wisp + warm amber bench illumination + glTF emissive proxy | M3 | survey_1, survey_2, survey_3 |
| F15 | Hydrogen (`H₂`) Starting Vortex Ring & Slender Translucent Blue Flame VFX | Buoyant translucent pale-blue starting vortex puff (`S13 f405`) over sharp laminar inner cone settling into a slender (~1.1× barrel height), low-luminosity translucent pale sapphire/cobalt-blue flame (accurately much dimmer & narrower than Carbon) + subtle cool bench glint + glTF emissive proxy | M3 | survey_1, survey_2, survey_3 |
| F16 | Neon (`Ne`) Unlit Glass → Breakdown Filament → Fiery Crimson Striated Plasma VFX | Clear refractive unlit double-walled glass state (`S14`), then dramatic white-peach jagged vertical breakdown arc filament (`S17 f536–f545`) expanding into fiery crimson/vermilion-red (~585–640 nm, `#FF2A18`–`#FFB088`) horizontally striated plasma + intense red bench specular spill + glTF emissive proxy | M3 | survey_1, survey_2, survey_3 |
| F17 | 20-Shot Choreography (`S01–S20`), Mechanical Actuation & `Gemini 4 Neon` End Card | Exact 24 fps 840-frame (35.0s) timeline: 4 modular acts (Argon `f000–f148`, Carbon `f149–f308`, Hydrogen `f309–f464`, Neon `f465–f603`) with synchronized switch flips, pilot jewels, 90° CCW brass gas valves, 35° CCW needle-valve knob, continuous gentle camera drift/push/orbit + shallow macro DOF, `S19` (`f604–f714`) wide symmetrical 4-element slow dolly-out + fade-to-black, and `S20` (`f715–f839`) radiant royal-blue `Gemini 4 Neon` 4-color sparkle motion-graphics end card fading cleanly to black | M3 | survey_2 |
| F18 | Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.x CPU Compositor & Exports | Real Cycles CPU rendering (`device='CPU'`, adaptive sampling, guarded OIDN, `AgX - Punchy`), Blender 5.x `compositing_node_group` + `NodeGroupOutput` + `compositor_device='CPU'` + `Fog Glow` Glare, `.blend` archive export, glTF 2.0 `.glb` export (preserving PBR/transmission/emissive proxies), and structured MCP command handler registration (`scene_builder/assemble.py`) | M3 | survey_1, survey_3 |
| F19 | 48 kHz Stereo Physics-Synced Soundscape & End-to-End MCP Film Driver | Procedural 48 kHz stereo audio synthesis (`audio_synth.py`: dark lab ambient drone, toggle clacks, HV zap/crackle + 60 Hz hum, brass valve turns + gas hiss, Carbon whoosh + turbulent roar, Hydrogen crisp whoosh + jet hiss, end-card chord swell) + `scripts/build_and_render_via_mcp.py` driving our own MCP server to generate `neon_elements_lab.blend`, `neon_elements_lab.glb`, HD Cycles CPU hero stills (`S02/S04/S08/S12/S14/S16/S18/S19/S20`), and full 35.0s 24 fps stereo H.264/AAC `gemini_elements_3d_reproduction.mp4` | M3 | survey_2, survey_3 |
| F20 | Web Workbench Backend & Single-Flight Blender Supervisor | FastAPI/Starlette app (`workbench_api/`, default `127.0.0.1:8765`) mounting MCP Streamable HTTP at `/mcp`, REST `/api/*` (`health`, `scene`, `scene/build`, `stations/{element}`, `render`, `export`, `mcp/tools`, `mcp/call`, `mcp/logs`), WebSocket `/ws/events`, single-flight headless Blender daemon/render lock, and jailed `/artifacts/*` serving | M4 | survey_3 |
| F21 | Interactive 3D Web Workbench UI ("Blender MCP 实验台") & Documentation | Vite + React + TypeScript + Three.js app (`web/`): real-time Three.js GLB 3D viewport (OrbitControls + UnrealBloomPass + ACESFilmic + dynamic emissive/light state), Cycles Render Plate gallery & WebGL↔Cycles toggle compare, 20-shot MP4 film player with interactive shot-jump bar, 4-station elemental toggle/intensity/camera preset panel, live MCP Tool Inspector & JSON-RPC audit stream, and complete `README.md` | M5 | survey_1, survey_3 |
| F22 | End-to-End Integration, E2E Tiers 1–4 Pass & Tier 5 Adversarial Hardening | Full integration across M1–M5, 100% pass of E2E Testing Track Tiers 1–4 (`TEST_READY.md`), followed by Tier 5 Challenger-led adversarial coverage hardening, visual verification of hero stills & MP4, and final repo hygiene check | M6 | survey_1, survey_2, survey_3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orchestrator Conv ID |
|---|---|---|---|---|---|
| M1 | Runtime Bootstrap, Blender 5.2 Bridge & MCP Server Core | F01–F06: `scripts/install_blender.sh`, `pyproject.toml`, `configs/`, `blender_addon/`, `mcp_server/`, unit & bridge/MCP integration tests | none | DONE (`1,032/1,032` PASS, 5/5 unanimous, `Auditor=CLEAN`) | `0c733169f7fef9784fff5aef2b3191de` (`sub_orch_m1_r6`) |
| M2 | Photorealistic 3D Lab Bench Scene, Textures & Apparatus Geometry | F07–F12: `scene_builder/{config,textures,materials,bench,bunsen_burner,discharge_tube,power_supply}.py` + geometry/texture tests | M1 | DONE (`29/29` M2 + `61/61` M1 compat PASS, 5/5 unanimous, `Auditor=CLEAN`) | `57d330f947626135753bfe1ce0ce71c0` (`sub_orch_m2`) |
| M3 | Elemental VFX, 20-Shot Animation, Compositor, Audio & MCP Film Pipeline | F13–F19: `scene_builder/{vfx,animation,compositor,assemble,end_card,audio_synth}.py`, `scripts/build_and_render_via_mcp.py`, real `.blend`/`.glb`/Cycles hero stills/35s MP4 artifacts + tests | M2 | DONE (`15/15` M3 + `26/26` M4 PASS, 5/5 unanimous, `Auditor=CLEAN`, `20/20` SHA-256 locked) | `cd6730cab63c0c4b4434a4f850fb9454` (`sub_orch_m3_r12`) |
| M4 | Web Workbench Backend API & Blender Supervisor | F20: `workbench_api/` (`/mcp`, `/api/*`, `/ws/events`, `/artifacts/*`, single-flight supervisor) + API/WS tests | M1 | DONE (`26/26` PASS, 5/5 unanimous, `Auditor=CLEAN`, `7/7` SHA-256 locked) | `8c7f80131007987df017b77c93587113` (`sub_orch_m4_r7`) |
| M5 | Interactive 3D Web Workbench UI & Documentation | F21: `web/` (Vite + React + TS + Three.js viewport, Cycles comparator, 20-shot film player, elemental controls, MCP inspector) + `README.md` | M1 | DONE (0 TS/build errors, full Playwright + live M1/M4/M5 PASS, 5/5 unanimous, `Auditor=CLEAN`) | `09497b719c138a76583132b70b09af0d` (`sub_orch_m5`) |
| M6 | Final Milestone: E2E Suite Pass (Tiers 1–4) & Adversarial Hardening (Tier 5) | F22: Phase 1 sequential Tiers 1→2→3→4 E2E pass (`TEST_READY.md`) + Phase 2 Tier 5 Challenger-led hardening + final visual/hygiene verification | M1, M2, M3, M4, M5, E2E Track | IN_PROGRESS (Phase 1 Tiers 1→4 E2E → Phase 2 Tier 5 Hardening) | `a4948a7b632f65921b530ee082e62e96` (`sub_orch_m6`) |
| E2E | E2E Testing Track (Parallel, Opaque-Box) | Derive requirement-driven Tiers 1–4 opaque-box E2E test suite (`TEST_INFRA.md`, `tests/e2e/`, `TEST_READY.md`) covering F01–F21 | none (parallel) | DONE (`TEST_READY.md` published, `290/290` tests, `79/79` live M1 E2E PASS, 5/5 unanimous, `Auditor=CLEAN`) | `72af459e5061b2431f05ed76ea364e70` (`sub_orch_e2e_r6`) |

---

## Interface Contracts

### 1. Blender Runtime Environment Contract
- **Binary path**: `BLENDER_BIN` env var, defaulting to `shutil.which("blender") or "/usr/local/bin/blender"` (installed by `scripts/install_blender.sh` from official `blender-5.2.5-linux-x64.tar.xz` into `/opt/blender-5.2.5`).
- **Blender 5.2 LTS Mandatory API Rules**:
  - Cycles CPU rendering: `scene.render.engine = 'CYCLES'`, `scene.cycles.device = 'CPU'`, `scene.cycles.use_adaptive_sampling = True`, guarded `scene.cycles.use_denoising = True` (`OPENIMAGEDENOISE`), `scene.view_settings.view_transform = 'AgX'`, `scene.view_settings.look = 'AgX - Punchy'` (prefixed!).
  - Compositor (Blender 5.x): `scene.render.compositor_device = 'CPU'`, create `scene.compositing_node_group = bpy.data.node_groups.new("LabCompositor", "CompositorNodeTree")`, expose `Image` Color output on `tree.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')` connected to `NodeGroupOutput`, and configure Glare via `glare.inputs["Type"].default_value = "Fog Glow"` (NEVER legacy `scene.node_tree` or `CompositorNodeComposite`).
  - EEVEE ID (if benchmarked): `'BLENDER_EEVEE'` (NEVER `'BLENDER_EEVEE_NEXT'`).
  - Always pass `write_still=True` to `bpy.ops.render.render(write_still=True)`.
  - Always spawn `blender` subprocesses with `stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE`.

### 2. `mcp_server` ↔ `blender_addon` TCP Bridge Contract
- **Endpoint**: `BLENDER_MCP_HOST` (default `127.0.0.1`), `BLENDER_MCP_PORT` (default `9876`).
- **Framing**: UTF-8 JSON object terminated by single NUL byte (`b"\x00"`). Max frame size: `10_485_760` bytes (10 MiB).
- **Timeouts**: Server read timeout `10s`, partial-write drain deadline `30s`; client default timeout `300s`.
- **Optional Auth**: When `BLENDER_MCP_TOKEN` or `BLENDER_MCP_TOKEN_FILE` (`0600`) is set, every request carries `"auth": {"nonce": "<hex>", "hmac": "<sha256-hex>"}` where `hmac = HMAC_SHA256(token, canonical_payload_without_auth + ":" + nonce)`, verified via `hmac.compare_digest`.
- **Request Types**:
  - `{"type": "ping"}\0` → `{"status": "ok", "result": {"pong": true, "blender_version": "...", "background": true, "oidn_available": true, "commands": [...]}}\0`
  - `{"type": "command", "command": "<name>", "params": {...}}\0` → invokes registered handler in `CommandRegistry`.
  - `{"type": "execute", "code": "...", "strict_json": true|false}\0` → executes Python in `WeakSandboxForLLM` with captured `stdout`/`stderr`, returning `result` variable (fallback `default=repr` when `strict_json=false`).
- **Response Envelope**:
  - Success: `{"status": "ok", "result": ..., "stdout": "...", "stderr": "...", "duration_ms": <int>}\0`
  - Error: `{"status": "error", "error_code": "SANDBOX_VIOLATION|EXECUTION_ERROR|UNKNOWN_COMMAND|AUTH_FAILED|REQUEST_TOO_LARGE|INVALID_JSON|SCENE_BUILDER_NOT_INSTALLED|TIMEOUT", "message": "...", "traceback": "...", "stdout": "...", "stderr": "..."}\0`
- **Plugin Hook for M3 (`blender_addon/command_registry.py` ↔ `scene_builder/assemble.py`)**:
  - `blender_addon/command_registry.py` exposes `register_builtin_commands(registry)` (M1 core commands: `blender_health`, `get_scene_info`, `get_object_info`, `create_or_update_object`, `set_material`, `set_camera_view`, `render_preview`, `render_final`, `export_scene`, `inspect_bpy_api`, plus stubs for `build_elements_lab` and `configure_element_station` that dynamically delegate to `scene_builder.assemble.register_commands(registry)` when `scene_builder.assemble` is importable!).
  - M3 implements `scene_builder/assemble.py` exposing `register_commands(registry)` which overrides/binds `build_elements_lab`, `configure_element_station`, `set_camera_view` (with all 19 shot + preset cameras), `render_preview`, `render_final`, `export_scene`, and `render_sequence`.

### 3. MCP Server Public Interface Contract (`mcp_server/`)
- **SDK**: `mcp>=2.0,<3` (`from mcp.server import MCPServer`).
- **CLI Entrypoints**:
  - `python -m mcp_server` / `neon-blender-mcp` (defaults to `stdio`; `--transport streamable-http --host 127.0.0.1 --port 8766 --path /mcp` for standalone HTTP).
- **Tools (13)**:
  1. `blender_health()` (`readOnlyHint=True`)
  2. `get_scene_info(query?: str, collection?: str, include_materials?: bool=False, limit?: int=50)` (`readOnlyHint=True`)
  3. `get_object_info(name: str)` (`readOnlyHint=True`)
  4. `build_elements_lab(stations?: dict, preset?: "full_lit"|"triptych_unlit_neon"|"argon_solo"|"all_off"|"animated_20shot", reset_scene?: bool=True)` (`destructiveHint=True`)
  5. `configure_element_station(element: "argon"|"carbon"|"hydrogen"|"neon", enabled: bool, intensity?: float=1.0, flame_turbulence?: float=1.0, voltage_kv?: float=5.0)` (`idempotentHint=True`)
  6. `set_camera_view(preset?: "hero_wide"|"triptych_maxres"|"argon_closeup"|"carbon_closeup"|"hydrogen_closeup"|"neon_closeup"|"overhead"|"S01".."S19", location?: list[float], target?: list[float], lens_mm?: float=50.0, dof_fstop?: float)` (`idempotentHint=True`)
  7. `create_or_update_object(name: str, primitive: "CUBE"|"SPHERE"|"CYLINDER"|"CONE"|"TORUS"|"PLANE"|"EMPTY", location: list[float], rotation?: list[float], scale?: list[float], collection?: str)` (`destructiveHint=False`)
  8. `set_material(object_name: str, material_name: str, base_color?: list[float], metallic?: float, roughness?: float, ior?: float, transmission?: float, emission_color?: list[float], emission_strength?: float)` (`idempotentHint=True`)
  9. `render_preview(camera?: str, frame?: int, width?: int=640, height?: int=360, samples?: int=24, engine?: "CYCLES"|"BLENDER_WORKBENCH"|"BLENDER_EEVEE"="CYCLES", denoise?: bool=True, glare?: bool=True, output_name?: str, return_image?: bool=True)` (`readOnlyHint=True`; returns `TextContent` + `ImageContent` PNG when `return_image=True`)
  10. `render_final(camera?: str, frame?: int, width?: int=1280, height?: int=720, samples?: int=64, denoise?: bool=True, glare?: bool=True, output_name?: str, return_image?: bool=False)` (`readOnlyHint=True`)
  11. `export_scene(format: "glb"|"gltf"|"blend"|"obj"|"stl", output_name: str, apply_modifiers?: bool=True, draco?: bool=False)` (`idempotentHint=True`; path-jailed to `artifacts/`)
  12. `execute_blender_code(code: str, timeout_sec?: float=60.0)` (`destructiveHint=True`; guarded by AST `safe_mode.py` when `BLENDER_MCP_SAFE_MODE!=0`)
  13. `inspect_bpy_api(symbol: str)` (`readOnlyHint=True`)
- **Resources (5)**: `blender://scene/summary`, `blender://scene/elements`, `blender://object/{name}`, `blender://material/{name}`, `blender://artifacts/list`.
- **Prompts (3)**: `reconstruct_gemini_elements_lab`, `visual_critique_loop`, `blender_5_2_api_guardrails`.
- **Error Semantics**: Operational/validation failures return `CallToolResult(isError=True, content=[TextContent(...)])`; path-traversal and AST sandbox violations fail BEFORE touching Blender.

### 4. Scene Spatial, Visual & Storyboard Contract (`scene_builder/`)
- **Canonical Metric Coordinate System** (Z-up, Y-back, X-right, benchtop surface at `Z = 0.0`):
  - **Benchtop**: Width `2.20 m` (`X ∈ [-1.10, +1.10]`), Depth `0.80 m` (`Y ∈ [-0.30, +0.50]`), Thickness `0.06 m` with `0.008 m` chamfered front edge at `Y = -0.30`; Rear backsplash curb at `Y = +0.46`, height `0.12 m`; Dark matte vertical-paneled wall at `Y = +0.95`.
  - **4 Station X Coordinates (equally spaced `0.36 m`)**:
    - `Argon`: `X = -0.54`, `Y = 0.00`
    - `Carbon`: `X = -0.18`, `Y = 0.00`
    - `Hydrogen`: `X = +0.18`, `Y = 0.00`
    - `Neon`: `X = +0.54`, `Y = 0.00`
  - **Front Row — Masking Tape Labels**: `Y = -0.155`, `Z = 0.0004`, aligned with each station X (`Carbon` has stacked `(CH₄)` tape at `Y = -0.195`).
  - **Outer Flanking Mirrored G-5000 HV Power Supplies**:
    - Left (Argon): `X = -0.84`, `Y = +0.06`, slight inward yaw `~+12°` (white 3–4 shed insulator outward `-X`, tall maroon 5–6 shed insulator inward `+X`).
    - Right (Neon): `X = +0.84`, `Y = +0.06`, slight inward yaw `~-12°` (tall maroon 5–6 shed insulator inward `-X`, white 3–4 shed insulator outward `+X`).
  - **Rear Row — 4 Brass `GAS` Turret Valves**: `Y = +0.34`, `X ∈ {-0.54, -0.18, +0.18, +0.54}` (Carbon & Hydrogen connected by clamped matte-black rubber hoses; Argon & Neon valves closed & unconnected).
  - **Background Bokeh Glassware**: Far-left (`X ≈ -0.95..-1.05, Y ≈ +0.58`) amber bottle & red-stoppered reagent bottle; Far-right (`X ≈ +0.95..+1.08, Y ≈ +0.58`) amber bottle & Erlenmeyer silhouette.
- **Canonical Collection & Object Naming** (stable for MCP inspection & E2E verification):
  - Collections: `Bench_Environment`, `Station_Argon`, `Station_Carbon`, `Station_Hydrogen`, `Station_Neon`, `HV_Power_Supplies`, `Gas_Plumbing`, `Tape_Labels`, `Cameras`, `Lights`.
  - Key named objects: `Bench_Top`, `Bench_Backsplash`, `Wall_Panels`, `PSU_Argon_G5000`, `PSU_Neon_G5000`, `PSU_Argon_Toggle`, `PSU_Neon_Toggle`, `PSU_Argon_Jewel`, `PSU_Neon_Jewel`, `Argon_Tube_Glass`, `Argon_Plasma_Core`, `Carbon_Burner_Base`, `Carbon_Valve_Handle`, `Carbon_Needle_Knob`, `Carbon_Flame_Cone`, `Carbon_Flame_Plume`, `Hydrogen_Burner_Base`, `Hydrogen_Valve_Handle`, `Hydrogen_Flame_Vortex`, `Hydrogen_Flame_Plume`, `Neon_Tube_Glass`, `Neon_Plasma_Core`, `Tape_Argon`, `Tape_Carbon`, `Tape_Carbon_CH4`, `Tape_Hydrogen`, `Tape_Neon`.
- **20-Shot Storyboard (24 fps, frames `0–839`, 35.0s)** — exact cut table from `.agents/teamwork/spec_miner_survey_2/handoff.md § 1.3`:
  - Act 1 Argon: `S01` (`0–40` tape), `S02` (`41–74` PSU toggle/jewel), `S03` (`75–113` breakdown spark → striated violet plasma), `S04` (`114–148` Argon reveal).
  - Act 2 Carbon: `S05` (`149–184` `Carbon`+`(CH₄)` tape), `S06` (`185–212` `GAS` valve 90° CCW), `S07` (`213–241` `H-4000 / TIRRILL USA` & needle knob 35° CCW), `S08` (`242–266` 5-frame pause → cyan cone + yellow-orange flame), `S09` (`267–308` 3-station reveal).
  - Act 3 Hydrogen: `S10` (`309–344` tape), `S11` (`345–369` `GAS` valve 90° CCW), `S12` (`370–399` burner portrait w/ open collar & brass spud jet + rainbow bluing), `S13` (`400–423` starting vortex ring → pale blue flame), `S14` (`424–464` Carbon+Hydrogen+unlit Neon triptych).
  - Act 4 Neon: `S15` (`465–499` tape), `S16` (`500–530` Right PSU toggle/ruby jewel), `S17` (`531–571` white-peach vertical breakdown arc → fiery crimson striated plasma), `S18` (`572–603` Hydrogen+Neon reveal).
  - Act 5 Finale & End Card: `S19` (`604–714` wide 4-element slow dolly-out + fade-to-black `696–714`), `S20` (`715–839` radiant royal-blue `Gemini 4 Neon` 4-color sparkle end card + fade-to-black).

### 5. Web Workbench API (`workbench_api/`) ↔ Frontend (`web/`) Contract
- **Host/Port**: `WORKBENCH_HOST` (default `127.0.0.1`), `WORKBENCH_PORT` (default `8765`).
- **Endpoints**:
  - `POST /mcp` — Mounted MCP Streamable HTTP endpoint (`Origin` validated: localhost/127.0.0.1 allowed; external origins → `403 Forbidden`).
  - `GET /api/health` → `{status, blender_connected, blender_version, daemon_pid, oidn_available, active_job, artifacts_dir}`.
  - `GET /api/scene` → `{built, stations: {argon, carbon, hydrogen, neon}, active_camera, cameras: [...], glb_url, blend_url, film_url, renders: [{name, url, camera, width, height, sha256, created_at}], storyboard_shots: [...]}`.
  - `POST /api/scene/build` → `{preset?, stations?, export_glb?: true}` → invokes MCP `build_elements_lab` + `export_scene("glb")`, broadcasts `scene_updated` event.
  - `PATCH /api/stations/{element}` → `{enabled?, intensity?, voltage_kv?, flame_turbulence?, refresh_glb?: bool}` → invokes MCP `configure_element_station`, returns updated station state.
  - `POST /api/camera` → `{preset?, location?, target?, lens_mm?, dof_fstop?}` → invokes MCP `set_camera_view`.
  - `POST /api/render` → `{camera?, frame?, preset?: "preview"|"hero", width?, height?, samples?, glare?}` → single-flight lock (409 if busy), returns `{render_id, image_url, duration_ms, camera, width, height, samples, sha256}`.
  - `POST /api/export` → `{format: "glb"|"blend", output_name?}` → `{download_url, bytes, sha256}`.
  - `GET /api/mcp/tools` → list of MCP tool definitions (name, description, inputSchema, annotations).
  - `POST /api/mcp/call` → `{name, arguments}` → executes through MCP server layer, appends to audit log, emits `mcp_call` WS event, returns `{isError, content, structuredContent, duration_ms}`.
  - `GET /api/mcp/logs?limit=100` → recent JSON-RPC/tool call audit entries.
  - `WS /ws/events` → JSON messages `{type: "mcp_call"|"render_progress"|"render_complete"|"scene_updated"|"bridge_status", timestamp, payload}`.
  - `GET /artifacts/{filepath}` — Static file serving strictly jailed to `artifacts/` (`403`/`404` on traversal).

---

## Code Layout (Exclusive Write Ownership)

```text
neon-blender-mcp-lab/
├── PROJECT.md                           # Project Orchestrator only
├── TEST_INFRA.md                        # E2E Testing Track only
├── TEST_READY.md                        # E2E Testing Track only
├── .gitignore                           # M1 (ignores .venv/, node_modules/, __pycache__/, tmp, huge raw PNG frames)
├── pyproject.toml                       # M1 (Python 3.12, uv, mcp>=2.0,<3, fastapi, uvicorn, pydantic, pillow, numpy, av, pytest, httpx)
├── README.md                            # M5 (updated by M6 if final metrics change)
├── configs/
│   └── mcp_config.example.json          # M1 (Antigravity / Claude / Codex MCP config)
├── scripts/
│   ├── install_blender.sh               # M1 (idempotent Blender 5.2.5 LTS + ffmpeg installer)
│   └── build_and_render_via_mcp.py      # M3 (reproducible MCP-driven build + hero renders + 35s MP4 film)
├── blender_addon/                       # M1 exclusive
│   ├── blender_manifest.toml
│   ├── __init__.py
│   ├── protocol.py
│   ├── weak_sandbox.py
│   ├── command_registry.py
│   ├── execute_blocking.py
│   ├── execute_interactive.py
│   └── headless_daemon.py
├── mcp_server/                          # M1 exclusive
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── path_jail.py
│   ├── safe_mode.py
│   ├── bridge_client.py
│   ├── cli_runner.py
│   └── server.py
├── scene_builder/
│   ├── __init__.py                      # M2
│   ├── config.py                        # M2
│   ├── textures.py                      # M2
│   ├── materials.py                     # M2
│   ├── bench.py                         # M2
│   ├── bunsen_burner.py                 # M2
│   ├── discharge_tube.py                # M2
│   ├── power_supply.py                  # M2
│   ├── vfx.py                           # M3
│   ├── animation.py                     # M3
│   ├── compositor.py                    # M3
│   ├── assemble.py                      # M3
│   ├── end_card.py                      # M3
│   └── audio_synth.py                   # M3
├── workbench_api/                       # M4 exclusive
│   ├── __init__.py
│   ├── __main__.py
│   ├── models.py
│   ├── ws_hub.py
│   ├── supervisor.py
│   └── app.py
├── web/                                 # M5 exclusive (Vite + React + TS + Three.js)
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── api/client.ts
│       ├── components/LabViewport3D.tsx
│       ├── components/ElementControls.tsx
│       ├── components/RenderGallery.tsx
│       ├── components/FilmPlayer.tsx
│       └── components/McpInspector.tsx
├── artifacts/                           # Generated outputs (curated hero renders + .blend + .glb + .mp4; raw frame dumps gitignored)
└── tests/
    ├── unit/                            # M1 (protocol/safe_mode/path_jail) & M2 (textures/config)
    ├── integration/                     # M1 (bridge_mcp), M2 (scene_geometry), M3 (vfx_renders), M4 (workbench_api)
    └── e2e/                             # E2E Testing Track exclusive (Tiers 1–4; Tier 5 added in M6 Phase 2)
```

---

## Runtime & Hardware Constraints

- **Host VM**: Ubuntu 24.04.5 LTS, **2 vCPUs (AVX2)**, **7.8 GiB RAM**, **85 GiB free disk**, **NO hardware GPU (`/dev/dri` absent)**, `Xvfb :99` active, passwordless `sudo`.
- **Rendering Budget Strategy (CPU-Only)**:
  - Hero stills (`S02`, `S04`, `S08`, `S12`, `S14`, `S16`, `S18`, `S19`, `S20`): genuine **Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.x CPU Compositor `Fog Glow`** at **1280×720** (32–64 samples adaptive).
  - Full 35.0s, 24 fps, 840-frame film (`gemini_elements_3d_reproduction.mp4`): M3 benchmarks both **Cycles CPU** (e.g., 640×360 / 854×480 low-sample + OIDN + `max_bounces=4`) and **`BLENDER_EEVEE` via `Xvfb :99`** to choose the highest-fidelity genuine Blender render profile that completes reliably within the 2-vCPU budget, while also exposing `--profile 1080p-cycles` for GPU/workstation reproduction! Every 3D frame (`f000–f714`) MUST be genuinely rendered by Blender 5.2 from the real `.blend` scene (NEVER faked/placeholder frames), and `S20` (`f715–f839`) rendered as clean `Gemini 4 Neon` motion graphics.
