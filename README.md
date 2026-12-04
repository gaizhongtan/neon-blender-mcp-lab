# Gemini Elements 3D: Gemini 4 Neon — Blender MCP 实验台

> **Interactive 3D Blender MCP Laboratory Workbench & Procedural Film Reproduction**  
> 完整复现 Google 官方发布短片 **"Gemini Elements 3D: Gemini 4 Neon"**（[YouTube `xW3OcKd1G5E`](https://www.youtube.com/watch?v=xW3OcKd1G5E)，35.0 s · 1920×1080 · 24.0 fps · 840 frames · 48 kHz Stereo AAC）的开源四层工程系统：真实 **Blender 5.2.5 LTS** 双模扩展桥接、标准 **MCP Python SDK v2** 服务端、由 MCP 驱动的 4 工位暗室化学实验台程序化 3D 场景与 20 镜头成片管线，以及 **Three.js + React + TypeScript** 交互式 3D Web 实验台。

---

## Overview / 四层架构总览

This repository unites four genuine, end-to-end integrated layers:

1. **Real Blender 5.2.5 LTS Engine & Dual-Mode Bridge Extension (`blender_addon/`)** — Pure-stdlib + `bpy` Blender 5.1+/5.2 extension (`blender_manifest.toml`) supporting both headless `--background` blocking `select` daemon execution (`execute_blocking.py`) and interactive GUI `bpy.app.timers` execution (`execute_interactive.py`) over loopback TCP `127.0.0.1:9876` (`\0`-delimited UTF-8 JSON, 10 MiB max frame, optional HMAC-SHA256 authentication, runtime `WeakSandboxForLLM`).
2. **Standards-Compliant MCP Server (`mcp_server/`)** — Python 3.12 + official `mcp>=2.0,<3` (`from mcp.server import MCPServer`) supporting both **`stdio`** (strictly zero non-protocol bytes on `stdout`, logs routed to `stderr`) and **Streamable HTTP** (`/mcp` guarded by `OriginValidationMiddleware`), exposing **13 MCP tools**, **5 `blender://` resources**, and **3 workflow prompts**, protected by deny-by-default AST `safe_mode.py` (`BLENDER_MCP_SAFE_MODE=1`) and canonical `realpath` `path_jail.py` (`artifacts/`).
3. **Procedural Photorealistic Lab Scene, VFX, 20-Shot Film & Stereo Audio Pipeline (`scene_builder/` + `scripts/build_and_render_via_mcp.py`)** — Driven **through our own MCP server** to assemble the exact 4-station dark chemistry bench (`Argon`, `Carbon (CH₄)`, `Hydrogen`, `Neon`), save `.blend`, export glTF 2.0 `.glb`, render Cycles CPU (`OIDN` + `AgX - Punchy` + Blender 5.2 CPU Compositor `Fog Glow`) hero stills, and produce the 35.0 s 24 fps 840-frame reproduction film with 48 kHz stereo physics-synced sound design.
4. **Interactive 3D Web Workbench (`workbench_api/` + `web/`)** — FastAPI/Starlette supervisor (`127.0.0.1:8765`) mounting `/mcp`, REST `/api/*`, WebSocket `/ws/events`, single-flight headless Blender render lock, and jailed `/artifacts/*`, paired with a Vite + React + TypeScript + Three.js interactive dark-lab UI featuring a live 3D GLB/procedural viewport (`ACESFilmicToneMapping` + `UnrealBloomPass`), Cycles Render Plate split comparator, 20-shot MP4 storyboard player, 4-station elemental console, and live MCP Tool Inspector.

### 4-Layer System Architecture

```text
MCP Clients (Antigravity / Claude / Codex / CLI)         Browser Clients (Desktop 1280×800 & Mobile 375×812)
   ├── stdio (JSON-RPC 2.0, clean stdout)                   └── Web UI (web/dist/ — React + TS + Three.js)
   └── Streamable HTTP POST /mcp (Origin-checked)                ├── REST /api/*  &  /artifacts/*
                     │                                           └── WS   /ws/events (dynamic window.location)
                     │                                                               │
                     ▼                                                               ▼
   ┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
   │  [workbench_api/] FastAPI / Starlette (default 127.0.0.1:8765)                                  │
   │  Mounts /mcp · REST /api/* · WS /ws/events · Single-Flight Blender Supervisor · Jailed /artifacts │
   └─────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                     │
                                                     ▼
   ┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
   │  [mcp_server/] Python 3.12 · mcp>=2.0 MCPServer · AST safe_mode · realpath path_jail · Origin    │
   │  ├── \0-delimited TCP JSON (127.0.0.1:9876 + optional HMAC-SHA256)                              │
   │  └── Ephemeral CLI runner (blender --background --factory-startup, stdin=DEVNULL)               │
   └─────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                     │
                                                     ▼
   ┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
   │  [blender_addon/] + [scene_builder/] Blender 5.2.5 LTS (bundled Py 3.13, Cycles CPU + OIDN)     │
   │  ├── artifacts/neon_elements_lab.blend                  (Full Blender archive)                  │
   │  ├── artifacts/neon_elements_lab.glb                    (glTF 2.0 real-time 3D scene)           │
   │  ├── artifacts/renders/*.png                            (9 Cycles CPU hero plates S02..S20)     │
   │  └── artifacts/gemini_elements_3d_reproduction.mp4      (35.0s, 24fps, 840 frames, 48kHz AAC)   │
   └─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4-Station Elemental Lab Bench Physics, Apparatus & Metric Layout

Canonical Blender Z-up metric coordinates (`+X` right, `+Y` back, `+Z` up, benchtop surface at `Z = 0.0 m`):

- **Benchtop & Studio**: Satin-matte charcoal epoxy slab (`2.20 m × 0.80 m × 0.06 m`, `X ∈ [-1.10, +1.10]`, `Y ∈ [-0.30, +0.50]`, `0.008 m` chamfered front edge) with micro-roughness smudges & clearcoat catching 4-color specular reflections; rear matte backsplash curb (`Y = +0.46 m`, `H = 0.12 m`); recessed dark vertical-paneled back wall (`Y = +1.35 m`, 24 deep-reveal slats); rim-lit background amber & red-stoppered bokeh glassware (`X ≈ -1.14, -0.68, +0.69, +1.15 m, Y ∈ [0.62, 0.66] m`).
- **Front Row — Hand-Torn Crepe Masking Tape Labels**: `Y = -0.155 m, Z ∈ [0.0002, 0.0020] m` (`ny=28` multi-octave fBM hand-torn jagged paper edges with OpenGL tangent-space crepe normal map; `Carbon` features stacked double strips `Carbon` + `(CH₄)` at `Y = -0.195 m`).
- **Outer Flanking Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV Power Supplies**:
  - **Left (Argon)**: `X = -0.84 m, Y = +0.06 m`, inward yaw `+12°`, TrueType FreeType-rendered anodized aluminum front plaque (`[⚡] DANGER [⚡]`, `5,000 V AC · HIGH VOLTAGE`, `CH. 1 — ARGON (Ar) TUBE · 4.2 Torr`, `18 mA RMS`, `CENTRAL SCIENTIFIC CO. · CHICAGO, USA · LUMINOUS SPECTRUM SUPPLY`, `MODEL G-5000 · 60 Hz`, `DISCONNECT BEFORE SERVICING`, `S/N 54-0017`), diamond-faceted amethyst pilot jewel (`IOR 1.65`) with chrome reflector cup & internal micro point light, outer shorter white 3–4 shed porcelain insulator (`-X`), inner taller maroon 5–6 shed insulator (`+X`), arched HV leads.
  - **Right (Neon)**: `X = +0.84 m, Y = +0.06 m`, inward yaw `-12°`, front plaque (`CH. 4 — NEON (Ne) TUBE · 5.5 Torr`, `S/N 54-0024`), diamond-faceted ruby pilot jewel (`IOR 1.76`), **horizontally mirrored** top insulators (inner taller maroon `-X`, outer shorter white `+X`), arched HV leads.
- **Rear Row — 4 Brushed-Brass `GAS` Turret Valves**: `Y = +0.34 m`, `X ∈ {-0.54, -0.18, +0.18, +0.54}` with navy-blue enamel `GAS` medallions and 90° CCW tapered levers. Clamped matte-black rubber hoses feed **Carbon** and **Hydrogen** burners; **Argon** and **Neon** rear valves remain closed and unconnected.

| Station | Coordinates `(X, Y, Z)` | Tape Label | Apparatus & Verbatim Inscriptions | Spectral Physics & Palette | Valve / PSU State |
|---|---|---|---|---|---|
| **1. Argon (`Ar`)** | `(-0.54, 0.00, 0.00)` | `Argon` | Tirrill stand + machined brass HV socket + double-walled borosilicate (`IOR 1.47`) Plücker discharge tube + Left `MODEL G-5000` (`CH. 1 · 4.2 Torr`) | `415–470 nm` per-frame fractal forked breakdown lightning → pure Cycles volumetric striated royal blue-violet/lavender plasma (`#6A4CFF`–`#D8CCFF`) | Left HV toggle UP, amethyst jewel lit; rear `GAS` valve closed/unconnected |
| **2. Carbon (`CH₄`)** | `(-0.18, 0.00, 0.00)` | `Carbon` + `(CH₄)` | Cast-iron hex `H-4000 / TIRRILL USA` burnished-relief Bunsen burner, diamond-knurled brass needle wheel, **partially closed** air collar, desaturated heat-tempered barrel, slotted crown | 5-frame ignition latency → pure Cycles volumetric electric cyan C₂ Swan cone (`473/516 nm`, `#19E6E0`) + tall 4D turbulent golden-orange blackbody soot plume + wispy blue-gray smoke | Rear `GAS` turret 90° CCW open + clamped rubber hose |
| **3. Hydrogen (`H₂`)** | `(+0.18, 0.00, 0.00)` | `Hydrogen` | Cast-iron hex `H-4000 / TIRRILL USA` Bunsen burner, **fully OPEN** air collar exposing internal brass spud jet, heat-tempered barrel, slotted crown | Pure Cycles volumetric buoyant toroidal starting vortex ring (`S13 f405`) → slender low-luminosity pale sapphire/cobalt-blue flame (`434/486 nm`, `#3B6CFF`–`#B8D8FF`) | Rear `GAS` turret 90° CCW open + clamped rubber hose |
| **4. Neon (`Ne`)** | `(+0.54, 0.00, 0.00)` | `Neon` | Tirrill stand + brass HV socket + borosilicate Plücker discharge tube + Right `MODEL G-5000` (`CH. 4 · 5.5 Torr`, mirrored insulators) | Unlit clear glass (`S14`) → per-frame fractal jagged white-peach vertical breakdown arc → pure Cycles volumetric fiery crimson/vermilion striated plasma (`585–640 nm`, `#FF2A18`–`#FFB088`) | Right HV toggle UP, ruby jewel lit; rear `GAS` valve closed/unconnected |

---

## 20-Shot Storyboard Summary (`24.0 fps`, `840 Frames`, `35.00 s`)

The showcase film unfolds in 5 acts (`f000–f839`), accompanied by **9 Canonical `1920×1080 @ 96 spp` Cycles OptiX + OIDN Hero Stills**: **`S02`**, **`S04`**, **`S08`**, **`S12`**, **`S14`**, **`S16`**, **`S18`**, **`S19`**, and **`S20`**.

| Shot | Act | Frames | Time (s) | Dur (s) | Camera / Framing | Visual Action | Audio Cue |
|---|---|---|---|---|---|---|---|
| `S01` | Act 1: Argon | `f000–f040` | `00.00–01.71` | `1.71` | Macro low-angle shallow DOF | Hand-torn `Argon` masking tape strip in crisp focus | Dark ambient harmonic drone |
| **`S02`** ★ | Act 1: Argon | `f041–f074` | `01.71–03.12` | `1.42` | Tight 3/4 macro Left G-5000 PSU (`CH. 1`) | Chrome toggle flips UP (`ON`); amethyst jewel lights lavender-white | Metal toggle CLACK + 60 Hz hum |
| `S03` | Act 1: Argon | `f075–f113` | `03.12–04.75` | `1.62` | Extreme macro Argon HV socket & cathode | White-violet breakdown arcs (`f078–f085`) → striated blue-violet plasma | HV ZAP / CRACKLE → 60 Hz hum |
| **`S04`** ★ | Act 1: Argon | `f114–f148` | `04.75–06.21` | `1.46` | Medium reveal (Argon + unlit Carbon) | Full glowing Argon Plücker tube + Left PSU + bokeh glassware | Steady 60 Hz HV hum |
| `S05` | Act 2: Carbon | `f149–f184` | `06.21–07.71` | `1.50` | Macro low-angle shallow DOF | Stacked double tape `Carbon` + `(CH₄)` in sharp focus | Quiet bed + distant hum |
| `S06` | Act 2: Carbon | `f185–f212` | `07.71–08.88` | `1.17` | Macro high 3/4 Carbon rear `GAS` valve | Brass lever rotates 90° CCW (closed → open) inline with clamped hose | Brass valve turn + gas HISS |
| `S07` | Act 2: Carbon | `f213–f241` | `08.88–10.08` | `1.21` | Macro Tirrill base (`H-4000 / TIRRILL USA`) | Diamond-knurled needle-valve knob rotates ~35° CCW; half-closed air collar | Fine brass turn + rising hiss |
| **`S08`** ★ | Act 2: Carbon | `f242–f266` | `10.08–11.12` | `1.04` | Macro Carbon slotted crown & blued barrel | ~5-frame unlit pause (`f242–f246`) → cyan C₂ Swan cone + tall golden soot plume | Bunsen ignition WHOOSH + roar |
| `S09` | Act 2: Carbon | `f267–f308` | `11.12–12.88` | `1.75` | Medium-wide 3-station reveal | Argon (violet) + Carbon (cyan/orange + smoke wisp) + unlit Hydrogen | Layered flame roar + HV hum |
| `S10` | Act 3: Hydrogen | `f309–f344` | `12.88–14.38` | `1.50` | Macro low-angle shallow DOF | Hand-torn `Hydrogen` tape strip sharp in foreground | Quiet bed |
| `S11` | Act 3: Hydrogen | `f345–f369` | `14.38–15.42` | `1.04` | Macro top-front Hydrogen rear `GAS` valve | Brass lever rotates 90° CCW inline with clamped black hose | Brass valve turn + crisp H₂ hiss |
| **`S12`** ★ | Act 3: Hydrogen | `f370–f399` | `15.42–16.67` | `1.25` | Medium-close portrait Hydrogen Tirrill burner | Fully OPEN air collar exposing conical brass spud jet + rainbow heat bluing | Rising pressurized H₂ jet hiss |
| `S13` | Act 3: Hydrogen | `f400–f423` | `16.67–17.67` | `1.00` | Macro Hydrogen stabilizer crown | Buoyant pale-blue starting vortex puff (`f405`) → slender pale sapphire flame | Crisp H₂ ignition WHOOSH + jet hiss |
| **`S14`** ★ | Act 3: Hydrogen | `f424–f464` | `17.67–19.38` | `1.71` | Medium-wide 3-station triptych | Carbon (orange) + Hydrogen (pale blue) + **UNLIT** clear glass Neon tube | Combined dual-flame roar + hiss |
| `S15` | Act 4: Neon | `f465–f499` | `19.38–20.83` | `1.46` | Macro low-angle shallow DOF | Hand-torn `Neon` tape strip sharp in foreground | Quiet bed |
| **`S16`** ★ | Act 4: Neon | `f500–f530` | `20.83–22.12` | `1.29` | Tight 3/4 macro Right G-5000 PSU (`CH. 4`) | Chrome toggle flips UP (`ON`); ruby jewel lights warm orange-amber | Metal toggle CLACK + buzz |
| `S17` | Act 4: Neon | `f531–f571` | `22.12–23.83` | `1.71` | Extreme macro Neon HV socket & cathode | Jagged white-peach vertical breakdown arc (`f536–f545`) → fiery crimson plasma | Sharp HV arc ZAP → 60 Hz hum |
| **`S18`** ★ | Act 4: Neon | `f572–f603` | `23.83–25.17` | `1.33` | Medium reveal (Hydrogen + Neon + Right PSU) | Hydrogen (pale blue) + Neon (fiery crimson) + Right PSU + bokeh glassware | Flames + dual HV hum |
| **`S19`** ★ | Act 5: Finale | `f604–f714` | `25.17–29.79` | `4.62` | Wide symmetrical slow dolly-out + fade `f696–f714` | All 4 elements active + mirrored G-5000 PSUs + 4-color epoxy reflections | Full 4-element symphony → fade |
| **`S20`** ★ | End Card | `f715–f839` | `29.79–35.00` | `5.21` | 2D motion-graphics brand card + fade-out | Radiant royal-blue gradient, 4-color sparkle (`✦`) + `Gemini 4 Neon` wordmark | Resonant chord swell → silence |

*(★ denotes the 9 canonical 1280×720 Cycles CPU Hero Plates.)*

---

## Installation & Setup

### 1. Blender 5.2.5 LTS & FFmpeg (Linux x64)

Run the idempotent bootstrap script to download official `blender-5.2.5-linux-x64.tar.xz` (SHA-256 verified), install it to `/opt/blender-5.2.5` (symlinked to `/usr/local/bin/blender`), install `ffmpeg`, and run a live Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.2 CPU `Fog Glow` + glTF 2.0 self-test:

```bash
bash scripts/install_blender.sh
```

Validate the Blender 5.1+/5.2 bridge extension manifest:

```bash
blender --background --command extension validate blender_addon </dev/null
```

### 2. Python 3.12 Environment (`uv` / `.venv`)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . --group dev
```

*(Alternatively, `uv sync --dev` if using a `uv.lock` workflow.)*

### 3. Web Workbench UI (`web/`, Node 22+)

Because `web/dist/` is gitignored, build the production frontend bundle after cloning (or whenever editing `web/src/`):

```bash
npm --prefix web ci
npm --prefix web run typecheck
npm --prefix web run build
```

This generates a self-contained, zero-sourcemap production bundle in `web/dist/` with strictly relative API/artifact URLs and dynamic WebSocket origin derivation.

---

## MCP Server Usage (`stdio` & Streamable HTTP)

### Starting the Blender Bridge

**Headless Daemon Mode (Recommended for CI, servers & automation)** — uses blocking `select` because `bpy.app.timers` does not fire under `--background`:

```bash
blender --background --factory-startup --disable-autoexec \
  --python blender_addon/headless_daemon.py -- \
  --host 127.0.0.1 --port 9876
```

*(Optional flags: `--token-file /path/to/0600_token`, `--ready-file /tmp/ready.json`, `--log`. Extension CLI alternative: `--command neon_blender_mcp`.)*

**Interactive Blender GUI Mode** — install/enable `blender_addon/` (`neon_blender_mcp_bridge`, `blender_manifest.toml`) inside Blender 5.2 GUI to run the non-blocking `bpy.app.timers` listener (`execute_interactive.py`) while orbiting live in the Blender viewport.

### Running the MCP Server

**`stdio` Transport** (default — strictly clean `stdout`, all diagnostics written to `stderr`):

```bash
.venv/bin/neon-blender-mcp --transport stdio
# or:
.venv/bin/python -m mcp_server --transport stdio
```

**Standalone Streamable HTTP Transport** (`/mcp` with `Origin` validation):

```bash
.venv/bin/neon-blender-mcp --transport streamable-http --host 127.0.0.1 --port 8766 --path /mcp
```

### MCP Client Configuration (`configs/mcp_config.example.json`)

Copy and adjust paths from `configs/mcp_config.example.json` for Antigravity, Claude Desktop/Code, Codex, or any MCP `2025-11-25` / `2026-07-28` client:

```json
{
  "mcpServers": {
    "neon-blender-mcp-stdio": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/neon-blender-mcp-lab",
        "run",
        "neon-blender-mcp",
        "--transport",
        "stdio"
      ],
      "env": {
        "BLENDER_MCP_HOST": "127.0.0.1",
        "BLENDER_MCP_PORT": "9876",
        "BLENDER_MCP_SAFE_MODE": "1",
        "BLENDER_MCP_ARTIFACTS_DIR": "/path/to/neon-blender-mcp-lab/artifacts",
        "BLENDER_BIN": "/usr/local/bin/blender"
      }
    },
    "neon-blender-mcp-http": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8766/mcp"
    },
    "neon-blender-workbench-http": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

### MCP Tools (13), Resources (5) & Prompts (3)

| # | Tool | Required Args | Key Optional Args | Annotations (`R/D/I/O`)* |
|---|---|---|---|---|
| 1 | `blender_health` | *(none)* | *(none)* | `R=T, D=F, I=T, O=F` |
| 2 | `get_scene_info` | *(none)* | `query?`, `collection?`, `include_materials=false`, `limit=50` | `R=T, D=F, I=T, O=F` |
| 3 | `get_object_info` | `name` | *(none)* | `R=T, D=F, I=T, O=F` |
| 4 | `build_elements_lab` | *(none)* | `preset="full_lit"`, `stations?`, `reset_scene=true` | `R=F, D=T, I=F, O=F` |
| 5 | `configure_element_station` | `element`, `enabled` | `intensity=1.0`, `flame_turbulence=1.0`, `voltage_kv=5.0` | `R=F, D=F, I=T, O=F` |
| 6 | `set_camera_view` | *(none)* | `preset?` (`hero_wide`..`S19`), `location?`, `target?`, `lens_mm?`, `dof_fstop?` | `R=F, D=F, I=T, O=F` |
| 7 | `create_or_update_object` | `name`, `primitive`, `location` | `rotation?`, `scale?`, `collection?` | `R=F, D=F, I=T, O=F` |
| 8 | `set_material` | `object_name`, `material_name` | `base_color?`, `metallic?`, `roughness?`, `ior?`, `transmission?`, `emission_color?`, `emission_strength?` | `R=F, D=F, I=T, O=F` |
| 9 | `render_preview` | *(none)* | `camera?`, `frame?`, `width=640`, `height=360`, `samples=24`, `engine="CYCLES"`, `denoise=true`, `glare=true`, `output_name?`, `return_image=true` | `R=T, D=F, I=T, O=F` |
| 10 | `render_final` | *(none)* | `camera?`, `frame?`, `width=1280`, `height=720`, `samples=64`, `denoise=true`, `glare=true`, `output_name?`, `return_image=false` | `R=T, D=F, I=T, O=F` |
| 11 | `export_scene` | `format`, `output_name` | `apply_modifiers=true`, `draco=false` (`glb\|gltf\|blend\|obj\|stl`) | `R=F, D=F, I=T, O=F` |
| 12 | `execute_blender_code` | `code` | `timeout_sec=60.0` (AST-guarded when `BLENDER_MCP_SAFE_MODE!=0`) | `R=F, D=T, I=F, O=F` |
| 13 | `inspect_bpy_api` | `symbol` | *(root must be `bpy\|bmesh\|mathutils\|gpu`, no dunders)* | `R=T, D=F, I=T, O=F` |

*\*Annotations: `R`=`readOnlyHint`, `D`=`destructiveHint`, `I`=`idempotentHint`, `O`=`openWorldHint`.*

- **Resources (5)**: `blender://scene/summary`, `blender://scene/elements`, `blender://artifacts/list`, `blender://object/{name}`, `blender://material/{name}`.
- **Prompts (3)**: `reconstruct_gemini_elements_lab`, `visual_critique_loop`, `blender_5_2_api_guardrails`.

### Environment Variables

| Variable | Default | Component | Description |
|---|---|---|---|
| `BLENDER_BIN` | `which blender` or `/usr/local/bin/blender` | MCP / CLI | Path to Blender 5.2.5 LTS executable |
| `BLENDER_MCP_HOST` | `127.0.0.1` | Addon / MCP | Loopback TCP bridge host |
| `BLENDER_MCP_PORT` | `9876` | Addon / MCP | Loopback TCP bridge port |
| `BLENDER_MCP_SAFE_MODE` | `1` (enabled) | MCP | Deny-by-default AST validator on `execute_blender_code` (`0`/`false` disables) |
| `BLENDER_MCP_ARTIFACTS_DIR` | `<repo_root>/artifacts` | MCP / Jail | Canonical `realpath` jail root for all renders and exports |
| `BLENDER_MCP_REPO_ROOT` | auto-detected repo root | Addon / MCP | Repository root injected onto `sys.path` |
| `BLENDER_MCP_TOKEN` | *(unset)* | Addon / MCP | Optional shared secret for HMAC-SHA256 bridge authentication |
| `BLENDER_MCP_TOKEN_FILE` | *(unset)* | Addon / MCP | Optional mode-`0600` file containing HMAC-SHA256 shared secret |
| `BLENDER_MCP_TIMEOUT_SEC` | `300.0` | MCP | TCP bridge & CLI runner timeout in seconds |
| `BLENDER_MCP_ALLOWED_ORIGINS` | *(loopback only)* | MCP HTTP | Comma-separated additional HTTP `Origin` values allowed on `/mcp` |
| `BLENDER_MCP_ALLOWED_HOSTS` | *(loopback only)* | MCP HTTP | Comma-separated additional HTTP `Host` values allowed on `/mcp` |
| `BLENDER_MCP_CLI_FALLBACK` | `0` (disabled) | MCP | If `1`, falls back to ephemeral headless CLI subprocess when bridge is offline |
| `BLENDER_MCP_LOG_LEVEL` | `WARNING` | MCP | Logging verbosity emitted strictly to `stderr` |
| `WORKBENCH_HOST` | `127.0.0.1` | Workbench API | FastAPI bind host |
| `WORKBENCH_PORT` | `8765` | Workbench API | FastAPI bind port |

---

## Security Architecture & Tier 5 Hardening

- **AST Safe Mode (`mcp_server/safe_mode.py`, `BLENDER_MCP_SAFE_MODE=1` default)**: Pre-bridge deny-by-default AST validator (`200,000 bytes (200 KB)` / `20,000` node / depth-`24` caps) with strict module allowlists (`math`, `json`, `random`, `colorsys`, `itertools`, `functools`, `collections`, `typing`, `bpy`, `bmesh`, `mathutils`). Rejects `os`, `subprocess`, `socket`, `eval`, `exec`, dunder escapes, format-string attribute traversal, copybuffer file escapes (jointly enforced with `blender_addon/command_registry.py`), and destructive operators with exact line diagnostics (`SANDBOX_VIOLATION`) before touching Blender.
- **Runtime `WeakSandboxForLLM` (`blender_addon/weak_sandbox.py`)**: Enforces `--disable-autoexec` (`use_scripts_auto_execute=False`), intercepts `bpy.ops.wm.open_mainfile` (rejecting `use_scripts=True` and forcing `use_scripts=False`), blocks `sys.exit`/`exit`/`quit`, **`os._exit`/`os.kill`/`signal.raise_signal`**, **ALL `bpy.ops.script.*` operators** (via both `_op_create_function` and direct attribute patching with guaranteed `__exit__` hook restoration), and blocks the 8 destructive `bpy.ops.wm.*` operators inside the Blender process.
- **Canonical Path Jail & Pre-`mkdir` Validation (`mcp_server/path_jail.py`, `mcp_server/server.py`, `blender_addon/command_registry.py`)**: `os.path.realpath` + `os.path.commonpath` restricts all render outputs, exports, and `/artifacts/*` reads strictly inside `artifacts/`, rejecting `..`, backslashes, NUL/CR/LF, symlinks, and disallowed extensions (`PATH_VIOLATION`); `render_preview` and `render_final` validate `width`, `height`, `samples`, and `frame` **before** calling `path_jail.resolve(..., create_parents=True)` (zero orphan directories on invalid parameters); `configure_element_station` strictly bounds `intensity ∈ [0.0, 3.0]`.
- **Streamable HTTP Origin Guard, 16 MiB Body Cap, Single-Flight Lock & TCP Connection Cap**: `OriginValidationMiddleware` rejects external, `null`, malformed, or duplicate `Origin` headers on `/mcp` with HTTP `403 Forbidden`; `MaxBodySizeMiddleware` enforces a `16 MiB` request body ceiling (`HTTP 413 REQUEST_TOO_LARGE`) on both declared `Content-Length` and chunked/streamed bodies; `POST /api/scene/build` and `POST /api/render` share an atomic zero-await single-flight `supervisor` lock (`HTTP 409 RENDER_IN_PROGRESS` on contention); `BridgeServer` caps concurrent TCP clients (`max_clients = 64`) on the `\0`-delimited loopback bridge with optional per-request HMAC-SHA256 nonced auth (`BLENDER_MCP_TOKEN` / `0600` `BLENDER_MCP_TOKEN_FILE`).

---

## Interactive 3D Web Workbench ("Blender MCP 实验台")

### Production Mode (Unified FastAPI + Built `web/dist/`)

```bash
# Ensure frontend bundle is built once:
npm --prefix web ci && npm --prefix web run build

# Start unified Workbench API + MCP HTTP + Static UI on http://127.0.0.1:8765
.venv/bin/python -m workbench_api
```

### Development Mode (Hot-Reload Vite + Live API Proxy)

Run the backend and Vite dev server in two terminals (`web/vite.config.ts` proxies `/api`, `/artifacts`, `/mcp`, and `/ws` to `http://127.0.0.1:8765`):

```bash
# Terminal 1 — Backend API & Blender Supervisor
.venv/bin/python -m workbench_api

# Terminal 2 — Vite Hot-Reload Dev Server (http://127.0.0.1:5173)
npm --prefix web run dev
```

### Workbench Panels & Offline Resilience

1. **`LabViewport3D`**: Real-time Three.js `WebGLRenderer` (`ACESFilmicToneMapping`, `SRGBColorSpace`, `OrbitControls`, hardware-GPU `PMREMGenerator` darkroom IBL + `EffectComposer`/`UnrealBloomPass`/`OutputPass`, adaptive software-WebGL SwiftShader scheduling). Automatically loads animated `/artifacts/neon_elements_lab.glb` when present and drives canonical emissive cores, transient breakdown arc bursts, flames, needle knob, faceted pilot jewels, toggles, valves, and 4 station `PointLight`s at 60 fps. Seamlessly renders a full procedural 4-station dark-lab Three.js scene when `.glb` is not yet built, and degrades cleanly to an interactive 2D SVG dark-lab schematic when WebGL is disabled (zero `console.error` / `pageerror`).
2. **`ElementControls`**: Scene preset selector (`full_lit`, `triptych_unlit_neon`, `argon_solo`, `all_off`, `animated_20shot`), Build Scene, Render Preview/Hero (graceful HTTP `409` busy handling), Export `.GLB`/`.BLEND`, 26 camera presets (`hero_wide`..`overhead`, `S01`–`S19`, aligned 1:1 with `scene_builder/animation.py`), and 4 tactile station cards (`Argon`, `Carbon`, `Hydrogen`, `Neon`) with switches, intensity sliders, `voltage_kv`, and `flame_turbulence`.
3. **`RenderGallery` & Split Comparator**: Displays all 9 `1920×1080` Hero Cycles Plates (`S02`..`S20`) plus session renders, paired with a stage mode switcher (**WebGL 3D ↔ Split Compare ↔ Cycles Plate**) featuring a pointer- and keyboard-accessible drag comparator.
4. **`FilmPlayer`**: Streams `/artifacts/gemini_elements_3d_reproduction.mp4` (`1920×1080`, `24.0 fps`, 48 kHz stereo AAC) when rendered, paired with a 24 fps timecode readout and an interactive 20-shot `S01–S20` storyboard jump strip synced to both `<video>` seek position and 3D viewport camera presets.
5. **`McpInspector`**: Hydrates from `GET /api/mcp/tools` (falling back to a read-only reference schema catalog when offline — never faking execution), validates JSON arguments client-side, executes `POST /api/mcp/call` with explicit `role="alert"` error banners on `isError: true`, renders inline `ImageContent` PNG previews, and streams live `WS /ws/events` + `GET /api/mcp/logs` audit traces.
6. **Backend Offline / Demo Preview Mode**: When opened statically (`npm --prefix web run preview`) or when `/api/health` is unreachable (`503`), the UI cleanly displays a non-blocking **Backend Offline / Demo Preview** banner with a manual **Reconnect** action while keeping the procedural 3D bench, station sliders, camera presets, and 20-shot storyboard fully interactive.

### REST, WebSocket & MCP Endpoints (`workbench_api/`)

| Method & Path | Purpose |
|---|---|
| `POST /mcp` | Mounted MCP Streamable HTTP endpoint (`Origin` validated) |
| `GET /api/health` | Bridge connectivity, Blender version, OIDN status, active job |
| `GET /api/scene` | Built status, 4 stations, active camera, `glb_url`, `blend_url`, `film_url`, `renders[]`, `storyboard_shots[]` |
| `POST /api/scene/build` | Build lab preset via MCP + export `.glb` under single-flight lock (`409` if busy), broadcasts `scene_updated` |
| `PATCH /api/stations/{element}` | Update `argon\|carbon\|hydrogen\|neon` (`enabled`, `intensity`, `voltage_kv`, `flame_turbulence`) |
| `POST /api/camera` | Switch camera preset (`hero_wide`..`S19`) or explicit location/target/lens |
| `POST /api/render` | Trigger Cycles CPU preview/hero render under single-flight lock (`409` if busy) |
| `POST /api/export` | Export `.glb` or `.blend` into jailed `artifacts/` with byte size & SHA-256 |
| `GET /api/mcp/tools` | List live MCP tool schemas and `ToolAnnotations` |
| `POST /api/mcp/call` | Execute any MCP tool, append audit log, emit `mcp_call` WS event |
| `GET /api/mcp/logs?limit=100` | Fetch recent MCP call audit history |
| `WS /ws/events` | Real-time JSON event stream (`mcp_call`, `render_progress`, `render_complete`, `scene_updated`, `bridge_status`) |
| `GET /artifacts/{filepath}` | Path-jailed static serving of `.glb`, `.blend`, `.png`, and `.mp4` artifacts (HTTP `206` range supported) |

---

## Reproducible MCP Film Pipeline (`scripts/build_and_render_via_mcp.py`)

Build the complete scene, export `.blend` & animated `.glb`, render all 9 Cycles hero plates, synthesize physical-acoustics 48 kHz stereo audio, and render + mux the 35.0 s 24 fps 840-frame showcase film **strictly through our own MCP server**:

```bash
# Default CPU-optimized reproduction profile (2-vCPU friendly, volume_biased=True)
.venv/bin/python scripts/build_and_render_via_mcp.py --device CPU

# Full 1920×1080 Cycles GPU/workstation profile (auto selects OPTIX/CUDA if available, else CPU)
.venv/bin/python scripts/build_and_render_via_mcp.py --profile 1080p-cycles --device auto
```

Canonical verified artifacts inside `artifacts/`:
- `artifacts/neon_elements_lab.blend` — Complete Blender 5.2 scene archive (`~3.99 MB`, `27` packed images, `CPU` / `volume_biased=True`)
- `artifacts/neon_elements_lab.glb` — Animated glTF 2.0 interactive web viewport export (`~6.77 MB`, `f640` steady state with cool+warm HDR emissive proxies)
- `artifacts/renders/*.png` — 9 **`1920×1080 @ 96 spp`** Cycles OptiX + GPU OIDN + `AgX - Punchy` + `Fog Glow` hero plates (`S02`, `S04`, `S08`, `S12`, `S14`, `S16`, `S18`, `S19`, `S20`)
- `artifacts/gemini_elements_3d_reproduction.mp4` — **`1920×1080`**, `35.0 s`, `24.0 fps`, `840-frame` H.264 High (`crf=17`, `+faststart`) + 48 kHz stereo AAC film (`11.6 MB`, rendered on NVIDIA L4 OptiX @ `36 spp`)

---

## Project Layout & Verification Commands

```text
neon-blender-mcp-lab/
├── README.md
├── PROJECT.md
├── pyproject.toml
├── configs/
│   └── mcp_config.example.json
├── scripts/
│   ├── install_blender.sh
│   ├── build_and_render_via_mcp.py
│   ├── colab_blender_runner.py
│   └── colab_gpu_worker.py
├── blender_addon/               # Blender 5.2 dual-mode bridge extension (\0 TCP, WeakSandboxForLLM)
├── mcp_server/                  # MCP Python SDK v2 server (stdio + Streamable HTTP, AST safe_mode, path_jail)
├── scene_builder/               # Procedural 4-station dark lab geometry, textures, volumetric VFX, 20-shot anim & stereo audio
├── workbench_api/               # FastAPI/Starlette server (/mcp, /api/*, /ws/events, single-flight supervisor, 16MiB cap)
├── web/                         # Vite + React + TS + Three.js interactive 3D workbench UI
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── api/client.ts
│       ├── data/{storyboard,cameras,mcpCatalog}.ts
│       ├── scene/buildProceduralLab.ts
│       ├── styles/index.css
│       └── components/{LabViewport3D,ElementControls,RenderGallery,FilmPlayer,McpInspector,Icons}.tsx
├── artifacts/                   # Canonical .blend, animated .glb, 9× 1080p Cycles hero stills, and 1080p 35.0s MP4
└── tests/
    ├── unit/                    # 1,017 unit tests
    ├── integration/             # 85 live Blender/MCP/Workbench integration tests
    └── e2e/                     # 290 opaque-box E2E Tiers 1–4 + 7 Tier 5 adversarial hardening tests
```

### Verification Commands (`1,399 / 1,399` Verified PASS, 0 Skips)

```bash
# 1. Validate Blender 5.2 extension manifest
blender --background --command extension validate blender_addon </dev/null

# 2. Run Python unit, integration & Tier 5 security hardening suites
.venv/bin/pytest tests/unit/ tests/e2e/test_tier5_adversarial_hardening.py
.venv/bin/pytest tests/integration/

# 3. Run full E2E Tiers 1–4 sequentially (290 tests)
.venv/bin/pytest tests/e2e/ -m tier1
.venv/bin/pytest tests/e2e/ -m tier2
.venv/bin/pytest tests/e2e/ -m tier3
.venv/bin/pytest tests/e2e/ -m tier4

# 4. Typecheck & build Web Workbench production bundle
npm --prefix web run typecheck
npm --prefix web run build
```
