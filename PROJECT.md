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
| F22 | End-to-End Integration, E2E Tiers 1–4 Pass & Tier 5 Adversarial Hardening | Full integration across M1–M11, 100% pass of E2E Testing Track Tiers 1–4 (`TEST_READY.md`, 290/290 tests, 0 skips), followed by Phase 2 Tier 5 Challenger-led adversarial coverage & security hardening (closing all 6 Survey-3 hardening gaps + dedicated `test_tier5_adversarial_hardening.py`), whole-project forensic audit, visual verification & repo hygiene | M6 | survey_1, survey_2, survey_3 |
| F23 | Fresh VM Runtime, Playwright & Curated TrueType Font Bootstrap | Run `scripts/install_blender.sh` (Blender 5.2.5 LTS + `ffmpeg`/`ffprobe`), install curated apt TrueType fonts (`fonts-liberation-sans-narrow`, `fonts-opendin`, `fonts-bebas-neue`, `fonts-yusei-magic`, `fonts-dkg-handwriting`, `fonts-humor-sans`, `fonts-montserrat`, `fonts-manrope`, `fonts-inter`), bootstrap `.venv` (`uv sync --group dev` + `playwright` reusing pre-installed Chrome & `/opt/ms-playwright`), and build `web/dist` (`npm ci && npm run typecheck && npm run build`) | M7 | overhaul_survey_1, overhaul_survey_3 |
| F24 | Photorealistic Macro Typography, Organic Torn Tape, Cast Relief & Tempered Steel | Pure-Python `ctypes` `/lib/x86_64-linux-gnu/libfreetype.so.6` TrueType industrial bold rendering for G-5000 aluminum plaques (100% dual-Python 3.12/3.13 SHA-256 parity, zero Blender `PIL` dep) + `plaque_orm` micro-wear roughness/metallic; `ny=28` multi-octave fBM paper-fiber hand-torn crinkled masking tape (`Z ∈ [0.0002, 0.0020]`) + natural variable-width felt-tip handwriting; deepened beveled `H-4000 / TIRRILL USA` cast relief w/ burnished `Mat_Cast_Iron_Relief`; physically desaturated heat-tempered stainless steel + lathe micro-scratches (retaining cool+warm ramp stops) | M8 | overhaul_survey_1, overhaul_survey_2, overhaul_survey_3 |
| F25 | Recessed Darkroom Wall, Visible Bokeh Glassware & Faceted Cut-Crystal Jewels | Recessed darkened slatted back wall (`wall_y_front = 1.35 m`, `center_y <= 1.45 m`, 24 deep-reveal slats) & darkened backsplash; repositioned visible bokeh glassware outside PSU occlusion cones (`X ≈ -1.14, -0.68, +0.69, +1.15`, `Y ∈ [0.62, 0.66]`, `Z=0`); deepened obsidian-slate glossy-coat epoxy benchtop; diamond/brilliant-cut high-IOR (`1.65`/`1.76`) faceted amethyst/ruby pilot jewel domes + chrome parabolic reflector cups + `Volume Absorption` + Fresnel-calibrated self-emission (`2.2–2.8` ON / `0.0` OFF) | M8 | overhaul_survey_2, overhaul_survey_3 |
| F26 | Pure Cycles Procedural Volumetric Flames, Blue-Gray Smoke & S13 Starting Vortex Ring | Watertight closed manifold domains (`cap_bottom=True, cap_top=True`) + pure `Volume` `ShaderNodeVolumePrincipled` (`Surface` unlinked, `Generated` coords, outermost `Math(MULTIPLY)` on `Emission Strength`, ZERO Mantaflow `FLUID` modifiers): Carbon cyan C₂ Swan premix cone + 4D turbulent incandescent blackbody soot plume + trailing wispy blue-gray smoke plume; Hydrogen animated volumetric toroidal S13 starting vortex ring (`f401–f413`) + ethereal translucent slender pale-blue flame | M9 | overhaul_survey_2, overhaul_survey_3 |
| F27 | Soft-Attenuation Volumetric Striated Plasma & Per-Frame Fractal Forked Breakdown Arcs | Argon & Neon single watertight Plücker volumetric plasma columns with soft radial Gaussian attenuation (eliminating dead-white AgX clipping), high-contrast standing-wave horizontal ionization striations (`striation_depth ≈ 0.62`, zero grayscale `ValToRGB` in Neon), and per-frame regenerated fractal forked breakdown lightning bolt pools (`f078–f085` Argon, `f536–f545` Neon) with canonical `f080`/`f540` objects | M9 | overhaul_survey_2, overhaul_survey_3 |
| F28 | True 3/4 Macro PSU Framing, Controlled Darkroom Lighting, Compositor & GLB Proxy/Animation Export | `Cam_S02`/`Cam_S16` true `~25°` 3/4 macro perspective (`lens_mm = 48.0` preserved); tightened studio softbox/rim lights (`spread 48°–65°`) eliminating S19 bench edge washout; boosted 4-color elemental bench specular spill; internal jewel micro `POINT` lights (`0.35–0.40 W`); bokeh glass rim backlights; recalibrated `Fog Glow` (`threshold=1.25, size=0.55, strength=0.40`); Cycles volumetric bounce/step-rate profiles; `_cmd_export_scene_m3` temporary HDR emissive `Principled BSDF` proxy swap (`>= 4` cool+warm HDR emissives, no Draco) + GLB animation clip export | M9 | overhaul_survey_2, overhaul_survey_3 |
| F29 | Geometric `Gemini 4 Neon` End Card & Physical-Acoustics Stereo Soundscape | Geometric sans typography (installed apt geometric font / precision supersampled curves) + sleek `p=0.52` 4-color Gemini sparkle with dual-scale bloom, smooth cubic choreography, and anti-banding triangular dither (`end_card.py`); pure-NumPy FFT lab-room IR reverb, multi-layer stochastic Brownian combustion turbulence, two-stage SPST toggle detent, magnetostriction HV buzz + corona ticks, and lush filtered S20 chord mastered strictly `peak <= 0.85` (`audio_synth.py`) | M9 | overhaul_survey_1, overhaul_survey_2, overhaul_survey_3 |
| F30 | Web 3D Real-Time Viewport & Procedural Lab Parity (`W1–W8`) | Fix breakdown-arc regex in `LabViewport3D.tsx`, bind `Carbon_Needle_Knob`, add dark-studio `PMREMGenerator` IBL for PBR metals, preserve GLB rest transforms, wire `THREE.AnimationMixer` & procedural flame/plasma shader flicker, align `web/src/data/cameras.ts` 1:1 with Blender `animation.py` for pixel-accurate Split Compare, sync `buildProceduralLab.ts` geometry/materials/bokeh/wall depth, rebuild `web/dist/` | M10 | overhaul_survey_3 |
| F31 | 1920×1080 High-SPP Cycles Look-Dev Hero Stills, HD 35s Film & Canonical Artifact Rebuild | Upgrade `scripts/build_and_render_via_mcp.py`, empirically benchmark 5 representative frames on 2-vCPU hardware, render & visually inspect/tune ALL 9 key hero stills at `1920×1080` high-spp Cycles (`64–96 spp`, OIDN `HIGH`/`ACCURATE`) until matching Google official demo quality, regenerate canonical `.blend` & animated `.glb`, batch-render temporally-stable HD 35.0s (840-frame, 24 fps, 48 kHz stereo) MP4 film via chunked `--frames-dir --resume`, and sync legacy integration assertions | M11 | overhaul_survey_1, overhaul_survey_2, overhaul_survey_3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orchestrator Conv ID |
|---|---|---|---|---|---|
| M1 | Runtime Bootstrap, Blender 5.2 Bridge & MCP Server Core | F01–F06: `scripts/install_blender.sh`, `pyproject.toml`, `configs/`, `blender_addon/`, `mcp_server/`, unit & bridge/MCP integration tests | none | DONE (`1,032/1,032` PASS, 5/5 unanimous, `Auditor=CLEAN`) | `0c733169f7fef9784fff5aef2b3191de` (`sub_orch_m1_r6`) |
| M2 | Photorealistic 3D Lab Bench Scene, Textures & Apparatus Geometry | F07–F12: `scene_builder/{config,textures,materials,bench,bunsen_burner,discharge_tube,power_supply}.py` + geometry/texture tests | M1 | DONE (`29/29` M2 + `61/61` M1 compat PASS, 5/5 unanimous, `Auditor=CLEAN`) | `57d330f947626135753bfe1ce0ce71c0` (`sub_orch_m2`) |
| M3 | Elemental VFX, 20-Shot Animation, Compositor, Audio & MCP Film Pipeline | F13–F19: `scene_builder/{vfx,animation,compositor,assemble,end_card,audio_synth}.py`, `scripts/build_and_render_via_mcp.py`, initial artifacts + tests | M2 | DONE (`15/15` M3 + `26/26` M4 PASS, 5/5 unanimous, `Auditor=CLEAN`, `20/20` SHA-256 locked) | `cd6730cab63c0c4b4434a4f850fb9454` (`sub_orch_m3_r12`) |
| M4 | Web Workbench Backend API & Blender Supervisor | F20: `workbench_api/` (`/mcp`, `/api/*`, `/ws/events`, `/artifacts/*`, single-flight supervisor) + API/WS tests | M1 | DONE (`26/26` PASS, 5/5 unanimous, `Auditor=CLEAN`, `7/7` SHA-256 locked) | `8c7f80131007987df017b77c93587113` (`sub_orch_m4_r7`) |
| M5 | Interactive 3D Web Workbench UI & Documentation | F21: `web/` (Vite + React + TS + Three.js viewport, Cycles comparator, 20-shot film player, elemental controls, MCP inspector) + `README.md` | M1 | DONE (0 TS/build errors, full Playwright + live M1/M4/M5 PASS, 5/5 unanimous, `Auditor=CLEAN`) | `09497b719c138a76583132b70b09af0d` (`sub_orch_m5`) |
| E2E | E2E Testing Track (Parallel, Opaque-Box) | Derive requirement-driven Tiers 1–4 opaque-box E2E test suite (`TEST_INFRA.md`, `tests/e2e/`, `TEST_READY.md`) covering F01–F21 | none (parallel) | DONE (`TEST_READY.md` published, `290/290` tests, `79/79` live M1 E2E PASS, 5/5 unanimous, `Auditor=CLEAN`) | `72af459e5061b2431f05ed76ea364e70` (`sub_orch_e2e_r6`) |
| M7 | Overhaul O1: Fresh VM Environment, Playwright & Font Bootstrap | F23: Install Blender 5.2.5 LTS + `ffmpeg`/`ffprobe` (`scripts/install_blender.sh`), curated apt TrueType fonts, `.venv` (`uv sync --group dev` + `playwright`), `web/dist` build, baseline smoke verification | M1–M5, E2E | DONE (Blender 5.2.5 LTS, `ffmpeg`, TrueType fonts, Playwright, `web/dist` verified) | `8d3fada9c64cade2d48bc3f11d35680d` (`sub_orch_m7_bootstrap`) |
| M8 | Overhaul O2: P0+P1 Macro Materials, Typography, Darkroom Wall, Bokeh & Faceted Jewels | F24–F25: `scene_builder/{config,textures,materials,bench,bunsen_burner,power_supply}.py` + legacy M2 unit/integration test sync (`tests/unit/test_scene_textures.py`, `tests/integration/test_scene_geometry.py`) | M7 | DONE (FreeType plaques 100% Py3.12/3.13 SHA-256 parity, hand-torn `ny=28` tape, burnished `H-4000` emboss, desaturated tempered steel, recessed wall `Y=1.35 m`, bokeh glassware, diamond-faceted crystal jewels) | `/goal` (`gpu-render` → `main`) |
| M9 | Overhaul O3: P0+P1 Volumetric VFX, 3/4 Macro Cameras, Darkroom Lighting, Forked Arcs, Audio & End Card | F26–F29: `scene_builder/{vfx,animation,compositor,assemble,end_card,audio_synth}.py` (pure procedural Cycles volumetric flames/smoke/vortex/striated plasma, per-frame forked arcs, 3/4 S02/S16 cameras, darkroom lights + symmetric PSU spill, GLB proxy+anim export, Manrope geometric end card & physical-acoustics 48 kHz stereo audio `peak=0.735`) | M8 | DONE (Pure `ShaderNodeVolumePrincipled` VFX, per-frame fractal arcs, 3/4 macro PSU framing, `volume_biased=True` CPU 490× speedup, Manrope end card, physical-acoustics stereo WAV) | `/goal` (`gpu-render` → `main`) |
| M10 | Overhaul O4: Web 3D Real-Time Viewport & Procedural Lab Parity | F30: `web/src/` (`LabViewport3D.tsx`, `FilmPlayer.tsx`, `data/cameras.ts`, `scene/buildProceduralLab.ts`, W1–W8 fixes + SwiftShader non-blocking bootstrap) + `web/dist/` rebuild | M9 | DONE (`tsc --noEmit` 0 errors, `vite build` clean, 1:1 Blender camera parity, SwiftShader responsive GLB & UI E2E PASS) | `/goal` (`gpu-render` → `main`) |
| M11 | Overhaul O5: 1080p High-SPP Look-Dev Hero Stills, HD 35s Film & Canonical Artifact Rebuild | F31: `scripts/build_and_render_via_mcp.py`, Colab NVIDIA L4 OptiX + GPU OIDN multi-round look-dev & visual acceptance of all 9× `1920×1080 @ 96 spp` hero stills, canonical `.blend` (`27` packed images, `CPU`/`volume_biased=True`) & animated `f640` `.glb` (`6.77 MB`), full `1920×1080 @ 24fps` 840-frame 35.0s H.264/AAC film (`11.6 MB`), `tests/integration/test_vfx_renders.py` sync | M9 | DONE (All 9× `1920×1080 @ 96 spp` stills + `1920×1080 @ 24fps` 35.0s OptiX film visually accepted & all spectral/container predicates PASS) | `/goal` (`gpu-render` → `main`) |
| M6 | Final Milestone: E2E Suite Pass (Tiers 1–4) & Adversarial Hardening (Tier 5) | F22: Phase 1 sequential Tiers 1→2→3→4 E2E pass (`290/290`, 0 skips) + Phase 2 Survey-3 Tier 5 adversarial security/concurrency hardening (all 6 gaps closed in `weak_sandbox.py`, `execute_blocking.py`, `command_registry.py`, `mcp_server/server.py`, `workbench_api/{app,supervisor}.py`, `tests/e2e/test_tier5_adversarial_hardening.py`) + `README.md`/`PROJECT.md` update + clean merge to `main` | M1–M5, E2E, M7–M11 | DONE (`1,017/1,017` Unit, `85/85` Integration, `290/290` E2E Tiers 1–4, `7/7` Tier 5 = **`1,399/1,399` PASS, 0 skips**) | `/goal` (`gpu-render` → `main`) |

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
- **Plugin Hook for M3/M9 (`blender_addon/command_registry.py` ↔ `scene_builder/assemble.py`)**:
  - `blender_addon/command_registry.py` exposes `register_builtin_commands(registry)` and `_guard_simulation_disk_caches` (which disables all `FLUID` modifiers — volumetric VFX MUST use pure procedural Cycles volume shaders, never Mantaflow).
  - `scene_builder/assemble.py` exposes `register_commands(registry)` overriding `build_elements_lab`, `configure_element_station`, `set_camera_view`, `render_preview`, `render_final`, `export_scene` (with volumetric-to-glTF HDR emissive proxy swap), and `render_sequence`.

### 3. MCP Server Public Interface Contract (`mcp_server/`)
- **SDK**: `mcp>=2.0,<3` (`from mcp.server import MCPServer`).
- **CLI Entrypoints**:
  - `python -m mcp_server` / `neon-blender-mcp` (defaults to `stdio`; `--transport streamable-http --host 127.0.0.1 --port 8766 --path /mcp` for standalone HTTP).
- **Tools (13)**:
  1. `blender_health()` (`readOnlyHint=True`)
  2. `get_scene_info(query?: str, collection?: str, include_materials?: bool=False, limit?: int=50)` (`readOnlyHint=True`)
  3. `get_object_info(name: str)` (`readOnlyHint=True`)
  4. `build_elements_lab(stations?: dict, preset?: "full_lit"|"triptych_unlit_neon"|"argon_solo"|"all_off"|"animated_20shot", reset_scene?: bool=True)` (`destructiveHint=True`)
  5. `configure_element_station(element: "argon"|"carbon"|"hydrogen"|"neon", enabled: bool, intensity?: float=1.0, flame_turbulence?: float=1.0, voltage_kv?: float=5.0)` (`idempotentHint=True`; `intensity ∈ [0.0, 3.0]`)
  6. `set_camera_view(preset?: "hero_wide"|"triptych_maxres"|"argon_closeup"|"carbon_closeup"|"hydrogen_closeup"|"neon_closeup"|"overhead"|"S01".."S19", location?: list[float], target?: list[float], lens_mm?: float=50.0, dof_fstop?: float)` (`idempotentHint=True`)
  7. `create_or_update_object(name: str, primitive: "CUBE"|"SPHERE"|"CYLINDER"|"CONE"|"TORUS"|"PLANE"|"EMPTY", location: list[float], rotation?: list[float], scale?: list[float], collection?: str)` (`destructiveHint=False`)
  8. `set_material(object_name: str, material_name: str, base_color?: list[float], metallic?: float, roughness?: float, ior?: float, transmission?: float, emission_color?: list[float], emission_strength?: float)` (`idempotentHint=True`)
  9. `render_preview(camera?: str, frame?: int, width?: int=640, height?: int=360, samples?: int=24, engine?: "CYCLES"|"BLENDER_WORKBENCH"|"BLENDER_EEVEE"="CYCLES", denoise?: bool=True, glare?: bool=True, output_name?: str, return_image?: bool=True)` (`readOnlyHint=True`; returns `TextContent` + `ImageContent` PNG when `return_image=True`)
  10. `render_final(camera?: str, frame?: int, width?: int=1920, height?: int=1080, samples?: int=64, denoise?: bool=True, glare?: bool=True, output_name?: str, return_image?: bool=False)` (`readOnlyHint=True`)
  11. `export_scene(format: "glb"|"gltf"|"blend"|"obj"|"stl", output_name: str, apply_modifiers?: bool=True, draco?: bool=False)` (`idempotentHint=True`; path-jailed to `artifacts/`)
  12. `execute_blender_code(code: str, timeout_sec?: float=60.0)` (`destructiveHint=True`; guarded by AST `safe_mode.py` when `BLENDER_MCP_SAFE_MODE!=0`)
  13. `inspect_bpy_api(symbol: str)` (`readOnlyHint=True`)
- **Resources (5)**: `blender://scene/summary`, `blender://scene/elements`, `blender://object/{name}`, `blender://material/{name}`, `blender://artifacts/list`.
- **Prompts (3)**: `reconstruct_gemini_elements_lab`, `visual_critique_loop`, `blender_5_2_api_guardrails`.
- **Error Semantics**: Operational/validation failures return `CallToolResult(isError=True, content=[TextContent(...)])`; path-traversal, invalid render parameters, and AST sandbox violations fail BEFORE touching Blender or creating directories.

### 4. Scene Spatial, Visual & Storyboard Contract (`scene_builder/`)
- **Canonical Metric Coordinate System** (Z-up, Y-back, X-right, benchtop surface at `Z = 0.0`):
  - **Benchtop**: Width `2.20 m` (`X ∈ [-1.10, +1.10]`), Depth `0.80 m` (`Y ∈ [-0.30, +0.50]`), Thickness `0.06 m` with `0.008 m` chamfered front edge at `Y = -0.30`; Rear backsplash curb at `Y = +0.46`, height `0.12 m`; Dark matte vertical-paneled wall recessed to **`Y = +1.35 m`** (`center_y ≈ 1.37 m <= 1.45 m`, 24 deep-reveal vertical slats).
  - **4 Station X Coordinates (equally spaced `0.36 m`)**: `Argon: -0.54`, `Carbon: -0.18`, `Hydrogen: +0.18`, `Neon: +0.54` (`Y = 0.00`).
  - **Front Row — Masking Tape Labels**: `Y = -0.155`, `Z ∈ [0.0002, 0.0020]` (`Carbon` stacked `(CH₄)` at `Y = -0.195`).
  - **Outer Flanking Mirrored G-5000 HV Power Supplies**: Left `X = -0.84, Y = +0.06, yaw = +12°`; Right `X = +0.84, Y = +0.06, yaw = -12°`.
  - **Rear Row — 4 Brass `GAS` Turret Valves**: `Y = +0.34`, `X ∈ {-0.54, -0.18, +0.18, +0.54}`.
  - **Visible Background Bokeh Glassware**: Repositioned outside PSU occlusion cones while respecting `|X| >= 0.65`, `Y_min >= 0.46`, `Y_center < wall_y_min`, `Z_min = 0.0`: Left `(-1.14, 0.62)` amber bottle & `(-0.68, 0.66)` red-stopper reagent bottle; Right `(+0.69, 0.65)` amber bottle & `(+1.15, 0.64)` Erlenmeyer flask, lit by subtle glass rim backlights.
- **Canonical Collection & Object Naming**: All 10 collections and 27 canonical objects preserved verbatim (plus sibling per-frame breakdown arc objects `Argon_Breakdown_Arc_f078..f085`, `Neon_Breakdown_Arc_f536..f545`, keeping canonical `Argon_Breakdown_Arcs` on `f080` and `Neon_Breakdown_Arcs` on `f540`).
- **20-Shot Storyboard (24 fps, frames `0–839`, 35.0s)**: Preserved verbatim, with `Cam_S02` and `Cam_S16` upgraded to true `~25°` 3/4 macro perspectives (`lens_mm = 48.0` preserved).

### 5. Web Workbench API (`workbench_api/`) ↔ Frontend (`web/`) Contract
- **Host/Port**: `WORKBENCH_HOST` (default `127.0.0.1`), `WORKBENCH_PORT` (default `8765`).
- **Endpoints**: `POST /mcp` (Origin checked → 403), `GET /api/health`, `GET /api/scene`, `POST /api/scene/build` (acquires single-flight `active_job` lock), `PATCH /api/stations/{element}`, `POST /api/camera`, `POST /api/render` (single-flight 409 when busy), `POST /api/export`, `GET /api/mcp/tools`, `POST /api/mcp/call`, `GET /api/mcp/logs`, `WS /ws/events`, `GET /artifacts/{filepath}` (strictly jailed), plus HTTP body-size guard (`413`).

### 6. Photorealistic Overhaul & Dual-Compatible E2E Invariants (MANDATORY for M8–M11)
Synthesized from Overhaul Step 0 Surveys 1–3 (`teamwork_preview_explorer_survey_1`, `teamwork_preview_explorer_survey_2`, `teamwork_preview_spec_miner_survey_3`):
1. **No Mantaflow `FLUID` Modifiers**: `blender_addon/command_registry.py:1335` disables all `FLUID` modifiers during guarded renders. All volumetric flames, smoke, vortex rings, and plasmas MUST use pure procedural Cycles `ShaderNodeVolumePrincipled` on **watertight closed manifold meshes** (`cap_bottom=True, cap_top=True`).
2. **Pure `Volume` Output + `Generated` Coords + Outermost `Math(MULTIPLY)` on `Emission Strength`**:
   - Every Cycles volumetric VFX material MUST keep `Material Output.Surface` **unlinked** and `Volume` linked (`is_vol=True` for Tier 1 EXR oracle).
   - MUST use `ShaderNodeTexCoord.Generated` (`[0, 1]³`, NOT `Object` world offsets or UV-only!) so both scene meshes AND the isolated `0.24 m` EXR swatch cube evaluate identically.
   - MUST drive `ShaderNodeVolumePrincipled.inputs["Emission Strength"]` via outermost `ShaderNodeMath(MULTIPLY)` whose second input is the keyframed/API scalar (`0.0` OFF, `> 0.1` ON) — NEVER `Blackbody Intensity` alone and NEVER `Clamp`/`MapRange` outermost (Tier 3 & `inspect_blend_file` only fold `Value`/`Math(MULTIPLY|ADD|MULTIPLY_ADD)` on `Emission Strength`). For Carbon blackbody color, feed `ShaderNodeBlackbody` into `Emission Color` (optionally also subtle `Blackbody Intensity`).
3. **`Neon_Plasma_Core` Zero Grayscale `ValToRGB` Rule**: Never place a grayscale `(0,0,0)→(1,1,1)` `ShaderNodeValToRGB` inside `Mat_VFX_Neon_Core` (use `MapRange`/`Math` for scalar masks so Tier 3 `r_ch > b_ch * 1.4` passes).
4. **Faceted Cut-Crystal Jewels with Preserved Self-Emission**: `PSU_Argon_Jewel` / `PSU_Neon_Jewel` MUST combine diamond/brilliant-cut high-IOR (`1.65`/`1.76`) glass + `Volume Absorption` + chrome reflector cup + internal micro `POINT` lights (`0.35–0.40 W`) WITH Fresnel/LayerWeight-modulated self-emission directly on the jewel material (`Emission Strength ≈ 2.2–2.8` ON, `0.0` OFF) so facets stay vivid without AgX whiteout while passing Tier 1 isolated EXR (`max_lum > 0.5`) and Tier 2/3 static emission checks.
5. **Dual-Python Bit-Exact TrueType Plaques**: Render G-5000 plaques via pure-Python `ctypes` binding to `/lib/x86_64-linux-gnu/libfreetype.so.6` using installed system TrueType fonts (`LiberationSansNarrow-Bold` / `OpenDIN` / `LiberationSans-Bold`), guaranteeing 100% SHA-256 parity between host `.venv` Python 3.12 and Blender 5.2.5 bundled Python 3.13 with zero Blender `PIL` dependency.
6. **Hard Geometric/Material Bounds**:
   - `Wall_Panels`: `wall_y_front = 1.35 m` (`center_y <= 1.45 m`), `wall_panel_count = 24`.
   - Bokeh glassware: `|cx| >= 0.65`, `y_min >= 0.46`, `y_center < wall_y_min`, `z_min = 0.0`.
   - `Tape_*`: crinkled mesh strictly within `Z ∈ [0.0002, 0.0020]` (`z_min >= +0.05 mm`), `ny = 28` fBM torn edges, `alpha.min == 255`, `NormalMap.Strength ≈ 0.35`.
   - Barrel heat-bluing (all 4 stands): `>= 3` ramp stops with realistic desaturated cool+warm bounds (`spread >= 0.20`, cool `b > 1.05*g`/`1.08*r`, warm `r > 1.15*b`).
   - `Bench_Top`: ORM roughness `G ∈ [46, 88]` (`[0.18, 0.34]`) + boosted `Coat Weight ≈ 0.30, Coat Roughness ≈ 0.13` for rich 4-color specular reflections.
7. **GLB Volumetric Proxy Swap & Animation Export**: `_cmd_export_scene_m3` MUST wrap `.glb`/`.gltf` export in a `try/finally` context manager that temporarily swaps volumetric VFX materials to spectral HDR emissive `Principled BSDF` proxies (`alphaMode="BLEND"`, `emissiveTexture`, `KHR_materials_emissive_strength > 1.0`, `>= 4` cool+warm HDR emissives, keeping all 9 canonical `Mat_VFX_*` names, NO Draco) and exports clean animation clips (`animations >= 1`) so Three.js loads an animated, visually faithful GLB!
8. **Audio Peak Ceiling**: `audio_synth.py` MUST master WAV peak strictly `<= 0.85` (`-1.4 dBFS`) so decoded AAC float32 PCM stays strictly `<= 1.0` (Tier 4 strict check).

---

## Code Layout (Exclusive Write Ownership)

```text
neon-blender-mcp-lab/
├── PROJECT.md                           # Project Orchestrator only
├── TEST_INFRA.md                        # E2E Testing Track only
├── TEST_READY.md                        # E2E Testing Track only
├── .gitignore                           # M1
├── pyproject.toml                       # M1 (M7 may add playwright dev dep only if needed)
├── README.md                            # M5 (updated by M6 after final metrics)
├── configs/
│   └── mcp_config.example.json          # M1
├── scripts/
│   ├── install_blender.sh               # M1 (executed by M7)
│   └── build_and_render_via_mcp.py      # M11
├── blender_addon/                       # M1 (M6 Tier 5 hardening: weak_sandbox.py, execute_blocking.py)
├── mcp_server/                          # M1 (M6 Tier 5 hardening: server.py)
├── scene_builder/
│   ├── __init__.py                      # M8/M9
│   ├── config.py                        # M8
│   ├── textures.py                      # M8
│   ├── materials.py                     # M8
│   ├── bench.py                         # M8
│   ├── bunsen_burner.py                 # M8
│   ├── discharge_tube.py                # M8 (read-only/shared)
│   ├── power_supply.py                  # M8
│   ├── vfx.py                           # M9 (look-dev tuning in M11)
│   ├── animation.py                     # M9 (look-dev tuning in M11)
│   ├── compositor.py                    # M9 (look-dev tuning in M11)
│   ├── assemble.py                      # M9 (look-dev tuning in M11)
│   ├── end_card.py                      # M9
│   └── audio_synth.py                   # M9
├── workbench_api/                       # M4 (M6 Tier 5 hardening: app.py, supervisor.py)
├── web/                                 # M10 exclusive (Vite + React + TS + Three.js, web/dist/)
├── artifacts/                           # M11 canonical outputs (1080p hero PNGs, .blend, animated .glb, HD 35s .mp4)
└── tests/
    ├── unit/                            # M8 updates test_scene_textures.py
    ├── integration/                     # M8 updates test_scene_geometry.py; M11 updates test_vfx_renders.py
    └── e2e/                             # Tiers 1–4 locked (M6 Phase 1 executes); M6 Phase 2 adds test_tier5_adversarial_hardening.py
```

---

## Runtime & Hardware Constraints

- **Host VM (Verified by Survey 1)**: Ubuntu 24.04.5 LTS, **`2` vCPUs (`Intel Xeon @ 2.30GHz`, AVX2/FMA)**, **`7.8 GiB` RAM** (`6.8 GiB` available), **`85 GiB` free disk**, **NO hardware GPU (`/dev/dri` absent)**, `Xvfb :99` active, passwordless `sudo`, `/usr/bin/google-chrome` (`158.0`) & `/opt/ms-playwright` pre-populated, `/lib/x86_64-linux-gnu/libfreetype.so.6` present.
- **Final 1080p GPU Rendering & Verification Summary (NVIDIA L4 23 GB OptiX + GPU OIDN)**:
  - **All 9 Hero Stills (`S02`, `S04`, `S08`, `S12`, `S14`, `S16`, `S18`, `S19`, `S20`)**: Rendered on Colab **NVIDIA L4 (Cycles `OPTIX` + GPU `OPENIMAGEDENOISE` + `AgX - Punchy` + Blender 5.2 `Fog Glow`)** at full **`1920×1080 @ 96 spp`**, visually inspected frame-by-frame via `view_file`, passing all spectral/composition checks.
  - **Full 35.0s, 24.0 fps, 840-Frame Film (`artifacts/gemini_elements_3d_reproduction.mp4`)**: Rendered on Colab **NVIDIA L4 (`OPTIX` + GPU OIDN)** across all `715` 3D frames at full **`1920×1080 @ 36 spp`** (`crf=17`, `x264 slow`, `yuv420p`, `+faststart`) + `125` `1920×1080` geometric Manrope `Gemini 4 Neon` end-card frames + physical-acoustics 48 kHz stereo AAC audio (`peak_abs = 0.735 <= 0.85`, WAV SHA-256 `9206710cd5a3be0a2c03b9e6a39d1e7c385ddccb7c99675d6f04204096330d1f`; final MP4 `11,637,056 bytes`, SHA-256 `7baf785600b4c60cb6003e27ca61c0aea060a70f2cfe6a82bd23d8763b82c842`).
  - **Canonical Scene & WebGL Archives**: `artifacts/neon_elements_lab.blend` (`~3.99 MB`, `scene.cycles.device = 'CPU'`, `volume_biased = True` for 490× faster CPU preview rendering, `27` packed images); `artifacts/neon_elements_lab.glb` (`~6.77 MB`, exported at `f640` steady state with `temporary_gltf_vfx_proxies` cool+warm HDR `emissiveFactor` + `emissiveTexture` + `export_animations=True`).
  - **M6 Security Hardening Closures (`tests/e2e/test_tier5_adversarial_hardening.py`, 7/7 PASS)**:
    1. `WeakSandboxForLLM` blocks `os._exit`, `os.kill`, `signal.raise_signal`, and all `bpy.ops.script.*` operators with guaranteed hook restoration.
    2. `POST /api/scene/build` acquires the single-flight `supervisor._active_job` lock atomically (zero-await, HTTP `409` on contention).
    3. MCP `configure_element_station` enforces `0.0 <= intensity <= 3.0` aligned with `scene_builder/vfx.py` and `workbench_api/models.py`.
    4. `render_preview` / `render_final` validate `width/height/samples/frame` pre-`mkdir` (zero orphan directories on invalid params).
    5. `MaxBodySizeMiddleware` enforces `16 MiB` limit (`HTTP 413 REQUEST_TOO_LARGE`) on both `Content-Length` and chunked/streamed requests.
    6. `BridgeServer` caps concurrent TCP clients (`max_clients = 64`), cleanly closing excess sockets while preserving active clients.
  - **Final Verified Test Matrix**: Unit `1,017/1,017` PASS · Integration `85/85` PASS · E2E Tier 1 `124/124` PASS · E2E Tier 2 `120/120` PASS · E2E Tier 3 `32/32` PASS · E2E Tier 4 `14/14` PASS · E2E Tier 5 `7/7` PASS (**Total `1,399 / 1,399` PASS, 0 skips**; Blender 5.2 extension manifest valid; `web/dist` TypeScript & Vite build 0 errors).

