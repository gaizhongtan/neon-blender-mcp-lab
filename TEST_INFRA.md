# Test Infrastructure & Opaque-Box E2E Specification (`TEST_INFRA.md`)

**Project**: `neon-blender-mcp-lab` (`Gemini Elements 3D: Gemini 4 Neon` — Blender MCP Lab Bench)  
**Original Request**: `完全复现这个： Blender MCP 实验台：https://www.youtube.com/watch?v=xW3OcKd1G5E`  
**Authoritative Spec Sources**: `.agents/teamwork/ORIGINAL_REQUEST.md`, `PROJECT.md`, `.agents/teamwork/spec_miner_survey_2/handoff.md`, `.agents/teamwork/spec_miner_survey_3/handoff.md`, `.agents/teamwork/explorer_survey_1/handoff.md`, `.agents/teamwork/sub_orch_e2e/SCOPE.md`

---

## Executive Summary & Target Counts

This document defines the complete opaque-box End-to-End (E2E) test architecture, public harness contracts (`tests/e2e/conftest.py` and `tests/e2e/helpers.py`), feature traceability matrix (**100% of Features F01–F21**), anti-brittleness invariants, and execution budgets for `neon-blender-mcp-lab`.

| Tier | Scope | Modules | Threshold | Planned Total | Min per Feature |
|---|---|---|---:|---:|---:|
| **Tier 1** | Isolated happy-path feature coverage (`@pytest.mark.tier1`) | 5 modules (`E2E-2`) | >= 105 | **124** | 5–6 each (`F01–F21`) |
| **Tier 2** | Boundary, edge, negative & security coverage (`@pytest.mark.tier2`) | 5 modules (`E2E-3`) | >= 105 | **120** | 5–6 each (`F01–F21`) |
| **Tier 3** | Pairwise cross-feature combinations (`@pytest.mark.tier3`) | 2 modules (`E2E-4`) | >= 25 | **32** | Covers all `F01–F21` |
| **Tier 4** | Real-world end-to-end acceptance workloads (`@pytest.mark.tier4`) | 2 modules (`E2E-4`) | >= 12 | **14** | Full user journeys |
| **Total** | **Opaque-Box E2E Suite (Tiers 1–4)** | **14 test modules + 3 harness files + `TEST_INFRA.md`** | **>= 247** | **290** | **100% `F01–F21`** |

---

## Section 1 — Test Philosophy & Opaque-Box Principles

1. **Strictly Opaque-Box (Specification-Driven)**:
   - Every test, fixture, protocol client, and assertion is derived solely from `ORIGINAL_REQUEST.md`, `PROJECT.md`, and the Step 0 survey handoffs (`spec_miner_survey_2`, `spec_miner_survey_3`, `explorer_survey_1`).
   - **Zero internal SUT imports**: `tests/e2e/` MUST NEVER import `blender_addon`, `mcp_server`, `scene_builder`, or `workbench_api`.
2. **Zero SUT Mocks/Stubs & Zero Vacuous `pytest.skip()`**:
   - Every E2E test exercises real installed executables (`blender`, `ffmpeg`, `ffprobe`, `google-chrome`), real `\0`-delimited TCP bridge daemons, real MCP `stdio` and Streamable HTTP `/mcp` servers, real FastAPI/Starlette Web Workbench REST/WS servers, real built Vite/React/Three.js `web/dist` bundles, and real `.blend`/`.glb`/`.png`/`.mp4` artifacts.
   - Missing binaries, unimplemented endpoints, failing processes, or missing canonical artifacts MUST fail explicitly via `pytest.fail(diagnostic, pytrace=False)` or assertion failure — NEVER via `pytest.skip(...)` or `pytest.xfail(...)`.
3. **Progressive Testability**:
   - Verify each feature through the simplest deterministic observable channel first: CLI exit code → raw `\0` TCP frame → MCP JSON-RPC → HTTP/WebSocket → binary file header / GLB JSON / pixel ROI spectral analysis / `ffprobe` & PCM RMS envelope → headless Chrome SwiftShader WebGL.
4. **Pure-Stdlib Collection Safety & Single Module Identity**:
   - Top-level imports in `tests/e2e/helpers.py` are **100% Python 3.12 stdlib only** (no `import pytest`, no third-party wheels).
   - Top-level imports in `tests/e2e/conftest.py` and all `tests/e2e/test_*.py` modules are restricted strictly to Python 3.12 stdlib + `pytest` + **package-relative imports** (`from .helpers import ...`).
   - This guarantees `pytest --strict-markers --collect-only tests/e2e` succeeds cleanly even in an isolated pipx pytest virtualenv (`/opt/pipx/bin/pytest`) AND preserves a single `helpers` module identity across all pytest import modes.
   - Optional analysis libraries (`PIL`, `numpy`, `av`, `playwright`) are imported lazily inside execution functions with pure-stdlib fallbacks (`compute_pcm_rms_envelope` runs pure stdlib `array("f")` + `math` when `numpy` is absent) or actionable `RuntimeError` diagnostics.
5. **Ephemeral Isolation & Canonical Artifact Protection**:
   - Every dynamically spawned daemon/server binds `127.0.0.1:0` (ephemeral OS-allocated TCP port) in an isolated POSIX process group (`start_new_session=True`), with background pipe drain threads (`RingBufferDrain`) preventing 64 KiB pipe deadlocks and deterministic teardown (`EOF → SIGTERM → SIGKILL` process group).
   - All temporary test files inside `artifacts/` use the per-test prefix `_e2e_tmp_<uuid8>_*` issued by `temp_artifact_name`, which unlinks ONLY files/directories strictly matching that prefix on teardown (including Blender `.blend1`/`.bin`/`.mtl` companions) and can never touch canonical production artifacts (`neon_elements_lab.blend`, `neon_elements_lab.glb`, `gemini_elements_3d_reproduction.mp4`, `artifacts/renders/*.png`).
6. **Deterministic Naming & Traceability**:
   - Tier 1: `test_t1_f{NN}_{slug}` (`@pytest.mark.tier1`)
   - Tier 2: `test_t2_f{NN}_{slug}` (`@pytest.mark.tier2`)
   - Tier 3: `test_t3_{pair_slug}` (`@pytest.mark.tier3`, docstring declares `Features: Fxx + Fyy`)
   - Tier 4: `test_t4_{workload_slug}` (`@pytest.mark.tier4`, docstring declares `Features: Fxx..Fyy`)

---

## Section 2 — Complete Feature Inventory Traceability Matrix (`F01–F21` + `F22` Note)

> **Note on F22**: `PROJECT.md` Feature **F22** (*End-to-End Integration, E2E Tiers 1–4 Pass & Tier 5 Adversarial Hardening*, Milestone M6) is the integration/verification meta-feature that executes this Tiers 1–4 suite sequentially (`TEST_READY.md`) and layers Tier 5 Challenger-led adversarial hardening on top. All 21 functional and infrastructure features (**F01–F21**) have 100% traceability across Tiers 1–4 below.

| Feature | Title | Milestone | Simplest Verification Channel | Tier 1 Module | T1 | Tier 2 Module | T2 | Tier 3 Coverage | Tier 4 Coverage |
|---|---|---:|---|---|---:|---|---:|---|---|
| **F01** | Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap | M1 | CLI exit code, `blender --version`, `ffmpeg -version`, `bash -n` | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f03_f18` | `t4_cold_start`, `t4_script_e2e`, `t4_cli_parity` |
| **F02** | Dual-Mode Blender 5.2 Bridge Extension (`\0` TCP) | M1 | `tomllib` manifest + raw `\0` TCP socket + HMAC-SHA256 | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f02_f04_*`, `t3_f02_f06`, `t3_f02_f20` | `t4_cold_start`, `t4_wb_journey`, `t4_security`, `t4_dual_mcp`, `t4_contention`, `t4_fault_recovery`, `t4_cli_parity` |
| **F03** | Ephemeral Headless CLI Subprocess Fallback | M1 | `blender --background --factory-startup` (`stdin=DEVNULL`) | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f03_f18` | `t4_cli_parity`, `t4_archival_blend` |
| **F04** | MCP Server Dual Transport (`stdio` + Streamable HTTP) | M1 | Newline JSON-RPC 2.0 `stdio` + HTTP POST `/mcp` (`Origin`) | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f02_f04_*`, `t3_f06_f18`, `t3_f04_f20` | `t4_cold_start`, `t4_wb_journey`, `t4_security`, `t4_dual_mcp`, `t4_fault_recovery`, `t4_script_e2e` |
| **F05** | MCP Tools, Resources, Prompts & Live `bpy` Introspection | M1 | MCP `tools/*`, `resources/*`, `prompts/*`, `ImageContent` | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f05_*` (7 tests) | `t4_cold_start`, `t4_wb_journey`, `t4_dual_mcp`, `t4_script_e2e`, `t4_cli_parity` |
| **F06** | Security Guardrails (AST Safe Mode & Path Jail) | M1 | MCP `execute_blender_code`/`export_scene` + TCP `WeakSandbox` | `test_tier1_runtime_bridge_mcp.py` | 6 | `test_tier2_runtime_bridge_mcp.py` | 6 | `t3_f02_f06`, `t3_f05_f06`, `t3_f06_f18`, `t3_f06_f20` | `t4_security` |
| **F07** | Dark Lab Benchtop, Architecture & Bokeh Glassware | M2 | MCP scene/object/bbox/shader introspection | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 5 | `t3_f07_f13_f16` | `t4_cold_start`, `t4_hero_stills`, `t4_archival_blend`, `t4_glb_parity` |
| **F08** | 4-Station Symmetrical Grid & Rear Brass `GAS` Valves + Hoses | M2 | MCP coordinate grid, collection & hose connectivity | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 5 | `t3_f05_f08_f11`, `t3_f08_f09_f14`, `t3_f08_f09_f15` | `t4_cold_start`, `t4_hero_stills`, `t4_archival_blend`, `t4_glb_parity` |
| **F09** | Hero Tirrill Bunsen Burners (`H-4000 / TIRRILL USA`) | M2 | MCP object/mesh/material/texture inspection | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 6 | `t3_f08_f09_f14`, `t3_f08_f09_f15` | `t4_cold_start`, `t4_hero_stills` (`S12`), `t4_archival_blend`, `t4_glb_parity` |
| **F10** | Plücker/Geissler Glass Discharge Tubes & Brass HV Sockets | M2 | MCP mesh radial profile, double-wall & IOR 1.47 shader | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 5 | `t3_f05_f08_f11`, `t3_f10_f11_f13`, `t3_f10_f11_f16` | `t4_cold_start`, `t4_hero_stills` (`S04`/`S14`/`S18`), `t4_archival_blend`, `t4_glb_parity` |
| **F11** | Dual Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV PSUs | M2 | MCP symmetric position/yaw, insulator mirroring & plaques | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 6 | `t3_f05_f08_f11`, `t3_f05_f13_f16`, `t3_f10_f11_*` | `t4_cold_start`, `t4_hero_stills` (`S02`/`S16`), `t4_archival_blend`, `t4_glb_parity` |
| **F12** | Hand-Torn Crinkled Crepe Masking Tape Bench Labels | M2 | MCP tape alignment, stacked `(CH₄)`, torn edges & textures | `test_tier1_scene_props.py` | 6 | `test_tier2_scene_props.py` | 5 | `t3_f05_f17` | `t4_cold_start`, `t4_hero_stills`, `t4_archival_blend`, `t4_glb_parity` |
| **F13** | Argon (`Ar`) Breakdown Arcs & Striated Blue-Violet Plasma VFX | M3 | MCP shader/frame state + fast Cycles ROI spectral check | `test_tier1_vfx_animation.py` | 5 | `test_tier2_vfx_animation.py` | 5 | `t3_f05_f13_f16`, `t3_f07_f13_f16`, `t3_f10_f11_f13`, `t3_f13_f16_f20` | `t4_cold_start`, `t4_hero_stills` (`S04`/`S19`), `t4_mp4_film`, `t4_archival_blend` |
| **F14** | Carbon (`CH₄`) Ignition Latency, C₂ Swan Cone & Soot Flame VFX | M3 | MCP dual-zone shader, `f244→f258` latency + Cycles ROI | `test_tier1_vfx_animation.py` | 6 | `test_tier2_vfx_animation.py` | 6 | `t3_f05_f14_f15`, `t3_f08_f09_f14` | `t4_cold_start`, `t4_hero_stills` (`S08`/`S14`/`S19`), `t4_mp4_film`, `t4_archival_blend` |
| **F15** | Hydrogen (`H₂`) Starting Vortex Ring & Pale Blue Flame VFX | M3 | MCP geometry width vs Carbon, `f405` vortex + Cycles ROI | `test_tier1_vfx_animation.py` | 5 | `test_tier2_vfx_animation.py` | 6 | `t3_f05_f14_f15`, `t3_f08_f09_f15` | `t4_cold_start`, `t4_hero_stills` (`S14`/`S18`/`S19`), `t4_mp4_film`, `t4_archival_blend` |
| **F16** | Neon (`Ne`) Unlit Glass → Breakdown Arc → Fiery Crimson Plasma | M3 | MCP unlit/lit toggle, `f540` arc + crimson vs unlit ROI | `test_tier1_vfx_animation.py` | 6 | `test_tier2_vfx_animation.py` | 6 | `t3_f05_f08_f11`, `t3_f05_f13_f16`, `t3_f07_f13_f16`, `t3_f10_f11_f16`, `t3_f13_f16_f20` | `t4_cold_start`, `t4_hero_stills` (`S14`/`S18`/`S19`), `t4_mp4_film`, `t4_archival_blend` |
| **F17** | 20-Shot Choreography (`S01–S20`), Actuation & `Gemini 4 Neon` Card | M3 | MCP `animated_20shot` timeline/camera/actuation + `S20` | `test_tier1_vfx_animation.py` | 6 | `test_tier2_vfx_animation.py` | 5 | `t3_f08_f09_*`, `t3_f10_f11_*`, `t3_f05_f17`, `t3_f17_f20`, `t3_f19_f21` | `t4_hero_stills` (`S20`), `t4_mp4_film`, `t4_archival_blend` |
| **F18** | Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.x CPU Compositor & Exports | M3 | MCP render/compositor config + `.blend`/GLB v2/PNG headers | `test_tier1_render_audio_film.py` | 6 | `test_tier2_render_audio_film.py` | 6 | `t3_f03_f18`, `t3_f05_f18`, `t3_f06_f18`, `t3_f18_f20_*`, `t3_f18_f19`, `t3_f18_f21` | `t4_cold_start`, `t4_hero_stills`, `t4_archival_blend`, `t4_glb_parity`, `t4_script_e2e`, `t4_wb_journey`, `t4_contention`, `t4_cli_parity` |
| **F19** | 48 kHz Stereo Physics-Synced Soundscape & MCP Film Driver | M3 | `ffprobe`, decoded MP4 frames, 48 kHz stereo PCM RMS, CLI `--help` | `test_tier1_render_audio_film.py` | 6 | `test_tier2_render_audio_film.py` | 6 | `t3_f18_f19`, `t3_f19_f20_*`, `t3_f19_f21` | `t4_hero_stills`, `t4_mp4_film`, `t4_audio_rms`, `t4_script_e2e` |
| **F20** | Web Workbench Backend & Single-Flight Blender Supervisor | M4 | HTTP REST `/api/*`, RFC 6455 `WS /ws/events`, `/mcp`, `/artifacts/*` | `test_tier1_workbench_web.py` | 6 | `test_tier2_workbench_web.py` | 6 | `t3_f18_f20_*`, `t3_f13_f16_f20`, `t3_f17_f20`, `t3_f04_f20`, `t3_f05_f20`, `t3_f06_f20`, `t3_f19_f20_*`, `t3_f20_f21_*`, `t3_f02_f20` | `t4_wb_journey`, `t4_browser_ui`, `t4_security`, `t4_contention`, `t4_fault_recovery` |
| **F21** | Interactive 3D Web Workbench UI & Documentation | M5 | `tsc --noEmit`, `vite build`, headless Chrome SwiftShader WebGL, `README.md` | `test_tier1_workbench_web.py` | 6 | `test_tier2_workbench_web.py` | 6 | `t3_f18_f21`, `t3_f19_f20_mp4_byte_range*`, `t3_f20_f21_*`, `t3_f19_f21` | `t4_glb_parity`, `t4_browser_ui` |

---

## Section 3 — Tier 1, Tier 2 & Tier 3 Concrete Test Specifications

### 3.1 Tier 1 — Isolated Happy-Path Feature Coverage (`E2E-2`, 5 modules, 124 tests)

Every test carries `@pytest.mark.tier1`.

#### Module 1A: `tests/e2e/test_tier1_runtime_bridge_mcp.py` (`F01–F06`, 36 tests)
- **F01 (6)**:
  1. `test_t1_f01_blender_binary_resolves_version_5_2_lts` — `[blender_bin, "--version"]` exits 0 reporting `Blender 5.2.` (5.2.5 LTS).
  2. `test_t1_f01_blender_bundled_python_3_13_cycles_oidn` — Headless `--factory-startup` verifies bundled Python 3.13, `CYCLES`, `OPENIMAGEDENOISE`, and `bpy.ops.export_scene.gltf`.
  3. `test_t1_f01_ffmpeg_and_ffprobe_installed_with_h264_aac` — `ffmpeg -version`, `ffprobe -version`, and H.264/AAC encoders present.
  4. `test_t1_f01_install_script_exists_executable_and_valid_bash` — `scripts/install_blender.sh` exists, passes `bash -n`, references official Blender 5.2.5 LTS tarball.
  5. `test_t1_f01_install_script_idempotent_rerun_keeps_repo_clean` — Re-running `bash scripts/install_blender.sh` exits 0 (`<= 60s`) with zero tarballs/binaries written inside repo.
  6. `test_t1_f01_blender_installed_outside_git_repo_and_symlinked` — `realpath(blender_bin)` lies outside `project_root` (e.g. `/opt/blender-5.2.5`).
- **F02 (6)**:
  1. `test_t1_f02_extension_manifest_valid_blender_5_1_plus` — `tomllib` parses `blender_addon/blender_manifest.toml`; `type == "add-on"`, `blender_version_min >= 5.1.0`.
  2. `test_t1_f02_headless_daemon_ping_handshake` — Raw `\0` TCP `{"type":"ping"}\0` → `status=="ok"`, `pong is True`, `blender_version` `5.2.x`, `background is True`, `oidn_available` bool, non-empty `commands`.
  3. `test_t1_f02_structured_command_dispatch_get_scene_info` — `{"type":"command","command":"get_scene_info","params":{}}\0` → `status=="ok"`, integer `duration_ms >= 0`, scene payload.
  4. `test_t1_f02_execute_mode_returns_result_and_captured_stdout` — `{"type":"execute","code":"...","strict_json":true}\0` returns `result` dict + captured `stdout`.
  5. `test_t1_f02_execute_strict_json_false_repr_fallback` — Non-JSON-serializable `bpy.context.scene` in `result` with `strict_json=false` falls back cleanly to `repr`.
  6. `test_t1_f02_optional_hmac_sha256_authenticated_session` — Ephemeral daemon via `spawn_blender_daemon` with `0600` `BLENDER_MCP_TOKEN_FILE` accepts validly HMAC-SHA256 signed `ping`.
- **F03 (6)**:
  1. `test_t1_f03_headless_cli_factory_startup_exits_cleanly_with_devnull_stdin` — `run_blender_background` with `--factory-startup --python-expr ...` exits 0 without hanging.
  2. `test_t1_f03_mcp_cli_fallback_when_daemon_absent_health_check` — MCP server pointed at closed ephemeral port still handles `blender_health` / CLI fallback cleanly.
  3. `test_t1_f03_cli_fallback_execute_or_create_saves_blend_with_sha256` — Ephemeral CLI saves `.blend` inside `artifacts/`; valid `.blend` magic + matching SHA-256 receipt.
  4. `test_t1_f03_cli_fallback_process_isolation_across_invocations` — Sequential `--factory-startup` CLI runs share zero in-memory datablocks unless saved.
  5. `test_t1_f03_cli_fallback_captures_stdout_and_stderr_separately` — Both `stdout` and `stderr` captured distinctly from headless Blender CLI.
  6. `test_t1_f03_cli_fallback_render_preview_with_write_still` — Headless `--factory-startup` Cycles CPU 160×90 4-sample render with `write_still=True` writes valid PNG verified by `parse_png_header`.
- **F04 (6)**:
  1. `test_t1_f04_stdio_initialize_and_clean_stdout` — `mcp_stdio_client` handshake + `list_tools()`; `assert_clean_stdout()` passes with zero non-JSON-RPC bytes.
  2. `test_t1_f04_stdio_protocol_2025_11_25_and_2026_07_28_handshake` — Both `2025-11-25` and `2026-07-28` client `initialize` handshakes succeed over `stdio`.
  3. `test_t1_f04_stdio_clean_eof_shutdown` — Closing `stdin` terminates `stdio` MCP server cleanly with exit code 0 within 10s.
  4. `test_t1_f04_streamable_http_initialize_and_tools_list` — Standalone `mcp_http_server` serves valid `initialize` + `tools/list` with localhost `Origin`.
  5. `test_t1_f04_streamable_http_notification_returns_202` — POST `notifications/initialized` (no `"id"`) returns HTTP `202` (or `200`/`204`).
  6. `test_t1_f04_mcp_config_example_valid_json_structure` — `configs/mcp_config.example.json` parses as valid JSON configuring the MCP server entrypoint.
- **F05 (6)**:
  1. `test_t1_f05_tools_list_exposes_all_13_canonical_tools_with_annotations` — All 13 `MCP_TOOL_NAMES` present with `inputSchema` and `MCP_TOOL_ANNOTATIONS`.
  2. `test_t1_f05_core_crud_tools_create_material_inspect_camera` — `create_or_update_object`, `set_material`, `get_object_info`, `get_scene_info`, `set_camera_view` roundtrip.
  3. `test_t1_f05_render_preview_returns_image_content_png` — `render_preview(width=320, height=180, samples=8, return_image=True)` returns `TextContent` + decodable 320×180 PNG `ImageContent`.
  4. `test_t1_f05_resources_list_and_read_all_5_blender_uris` — Read all 5 `MCP_RESOURCE_URIS` (`summary`, `elements`, `object/{name}`, `material/{name}`, `artifacts/list`).
  5. `test_t1_f05_prompts_list_and_get_all_3_workflow_prompts` — `list_prompts` & `get_prompt` for all 3 `MCP_PROMPT_NAMES`.
  6. `test_t1_f05_inspect_bpy_api_live_blender_5_2_introspection` — `inspect_bpy_api("bpy.types.CompositorNodeGlare")` & `inspect_bpy_api("bpy.ops.export_scene.gltf")` return runtime signatures/properties.
- **F06 (6)**:
  1. `test_t1_f06_safe_mode_allows_legitimate_bpy_and_math_code` — Default `BLENDER_MCP_SAFE_MODE=1` permits safe `bpy`/`math`/`mathutils` introspection script.
  2. `test_t1_f06_safe_mode_enabled_by_default_blocks_os_import` — Default env rejects `import os` with `is_mcp_error_result(res)` and line diagnostic before touching Blender.
  3. `test_t1_f06_path_jail_allows_valid_relative_paths_inside_artifacts` — Relative path from `temp_artifact_name("ok.blend")` succeeds strictly inside `realpath(artifacts/)`.
  4. `test_t1_f06_path_jail_blocks_parent_traversal_before_blender` — `../../e2e_escape.blend` rejected (`is_mcp_error_result(res)`) with zero file created outside `artifacts/`.
  5. `test_t1_f06_bridge_binds_loopback_only_by_default` — Bridge binds loopback `127.0.0.1` (verified via socket peername & default host contract).
  6. `test_t1_f06_script_autorun_disabled_on_blender_daemon` — `bpy.context.preferences.filepaths.use_scripts_auto_execute is False`.

#### Module 1B: `tests/e2e/test_tier1_scene_props.py` (`F07–F12`, 36 tests)
*(Uses zero-redundancy `built_lab_scene` for fast deterministic read-only inspection.)*
- **F07 (6)**: `test_t1_f07_bench_environment_collection_and_canonical_objects`, `test_t1_f07_benchtop_dimensions_chamfer_and_z_zero_surface`, `test_t1_f07_benchtop_satin_matte_dark_epoxy_shader_and_roughness_variation`, `test_t1_f07_rear_backsplash_curb_position_and_height`, `test_t1_f07_dark_vertical_paneled_back_wall`, `test_t1_f07_background_bokeh_glassware_left_and_right`.
- **F08 (6)**: `test_t1_f08_four_station_collections_and_canonical_x_grid`, `test_t1_f08_four_rear_brass_gas_turret_valves_row`, `test_t1_f08_valve_handles_carbon_and_hydrogen_named_and_rotatable`, `test_t1_f08_gas_medallion_navy_enamel_material_present`, `test_t1_f08_clamped_rubber_hoses_feed_carbon_and_hydrogen_only`, `test_t1_f08_argon_and_neon_rear_valves_closed_state`.
- **F09 (6)**: `test_t1_f09_carbon_and_hydrogen_burner_bases_and_needle_knobs_exist`, `test_t1_f09_cast_iron_hex_base_and_h4000_tirrill_embossing`, `test_t1_f09_brass_manifold_and_knurled_needle_valve_wheel`, `test_t1_f09_rotary_air_collar_configuration_carbon_vs_hydrogen`, `test_t1_f09_heat_tempered_steel_barrel_with_rainbow_oxidation`, `test_t1_f09_slotted_flame_stabilizer_crown_at_nozzle_top`.
- **F10 (6)**: `test_t1_f10_argon_and_neon_tube_glass_and_plasma_cores_exist`, `test_t1_f10_borosilicate_glass_shader_ior_1_47_and_transmission`, `test_t1_f10_double_walled_constricted_capillary_plucker_profile`, `test_t1_f10_machined_brass_hv_socket_adapter_on_tirrill_stand`, `test_t1_f10_internal_dark_cathode_anode_electrode_cups`, `test_t1_f10_rubber_booted_top_hv_clip_and_arched_hv_leads`.
- **F11 (6)**: `test_t1_f11_hv_power_supplies_collection_and_canonical_objects`, `test_t1_f11_symmetric_flanking_positions_and_inward_yaw`, `test_t1_f11_horizontally_mirrored_porcelain_insulators`, `test_t1_f11_g5000_front_plaques_distinct_argon_ch1_and_neon_ch4`, `test_t1_f11_toggle_switches_and_faceted_jewel_pilot_lamps`, `test_t1_f11_charcoal_chassis_cooling_louvers_and_bakelite_dial`.
- **F12 (6)**: `test_t1_f12_all_five_canonical_tape_objects_exist`, `test_t1_f12_tape_front_row_alignment_and_bench_surface_contact`, `test_t1_f12_carbon_stacked_double_strip_ch4_sublabel_positioning`, `test_t1_f12_hand_torn_irregular_silhouette_not_plain_4vert_quad`, `test_t1_f12_crepe_paper_offwhite_beige_and_bump_microtexture`, `test_t1_f12_five_distinct_handwritten_label_textures_high_contrast`.

#### Module 1C: `tests/e2e/test_tier1_vfx_animation.py` (`F13–F17`, 28 tests)
- **F13 (5)**: `test_t1_f13_argon_plasma_core_blue_violet_spectral_shader`, `test_t1_f13_argon_horizontal_striation_wave_modulation`, `test_t1_f13_argon_breakdown_spark_active_during_s03_f080`, `test_t1_f13_argon_configure_station_toggle_and_intensity`, `test_t1_f13_argon_closeup_cycles_preview_shows_violet_plasma_and_bench_spill`.
- **F14 (6)**: `test_t1_f14_carbon_flame_cone_and_plume_canonical_objects_present`, `test_t1_f14_carbon_c2_swan_cone_cyan_turquoise_emission`, `test_t1_f14_carbon_luminous_soot_plume_warm_orange_yellow_emission`, `test_t1_f14_carbon_ignition_latency_unlit_f244_then_lit_f258`, `test_t1_f14_carbon_configure_station_intensity_and_turbulence`, `test_t1_f14_carbon_closeup_cycles_preview_shows_cyan_cone_and_amber_plume`.
- **F15 (5)**: `test_t1_f15_hydrogen_flame_vortex_and_plume_canonical_objects`, `test_t1_f15_hydrogen_pale_sapphire_blue_low_luminosity_shader`, `test_t1_f15_hydrogen_slender_geometry_narrower_than_carbon`, `test_t1_f15_hydrogen_starting_vortex_ring_active_at_s13_f405`, `test_t1_f15_hydrogen_closeup_cycles_preview_shows_pale_blue_flame`.
- **F16 (6)**: `test_t1_f16_neon_unlit_preset_triptych_disables_plasma_keeps_glass`, `test_t1_f16_neon_lit_crimson_vermilion_spectral_shader`, `test_t1_f16_neon_horizontal_striations_present`, `test_t1_f16_neon_breakdown_arc_filament_at_s17_f540`, `test_t1_f16_neon_configure_station_voltage_and_toggle`, `test_t1_f16_neon_closeup_cycles_preview_shows_crimson_glow`.
- **F17 (6)**: `test_t1_f17_timeline_24fps_840_frames_35_0s_configured`, `test_t1_f17_all_19_3d_shot_cameras_and_presets_selectable`, `test_t1_f17_psu_toggles_and_jewels_actuate_at_s02_and_s16`, `test_t1_f17_gas_valves_90deg_and_carbon_needle_knob_35deg_actuation`, `test_t1_f17_continuous_camera_motion_and_s19_slow_dolly_out`, `test_t1_f17_s20_end_card_hero_still_royal_blue_gemini_4_neon`.

#### Module 1D: `tests/e2e/test_tier1_render_audio_film.py` (`F18–F19`, 12 tests)
- **F18 (6)**: `test_t1_f18_cycles_cpu_adaptive_oidn_and_agx_punchy_configured`, `test_t1_f18_blender_5x_cpu_compositor_node_group_with_fog_glow`, `test_t1_f18_export_blend_archive_valid_and_reloadable`, `test_t1_f18_export_glb_valid_binary_gltf2_with_meshes_and_emissive`, `test_t1_f18_render_final_cycles_png_with_sha256_and_metadata`, `test_t1_f18_canonical_artifacts_blend_and_glb_exist_and_valid`.
- **F19 (6)**: `test_t1_f19_build_and_render_via_mcp_script_exists_and_cli_help`, `test_t1_f19_canonical_hero_stills_exist_for_all_9_key_shots`, `test_t1_f19_canonical_mp4_video_stream_35s_24fps_840frames_h264`, `test_t1_f19_canonical_mp4_audio_stream_48khz_stereo_aac`, `test_t1_f19_mp4_audio_non_silent_and_unclipped_with_cue_dynamics`, `test_t1_f19_mp4_frames_show_real_visual_progression_across_acts`.

#### Module 1E: `tests/e2e/test_tier1_workbench_web.py` (`F20–F21`, 12 tests)
- **F20 (6)**: `test_t1_f20_api_health_reports_connected_blender_and_artifacts_dir`, `test_t1_f20_api_scene_and_build_endpoint`, `test_t1_f20_api_station_patch_and_camera_post`, `test_t1_f20_api_render_export_and_jailed_artifacts_serving`, `test_t1_f20_api_mcp_tools_call_logs_and_mounted_mcp_endpoint` (`/api/mcp/tools`, `/api/mcp/call`, `/api/mcp/logs`, `/mcp`), `test_t1_f20_websocket_events_streams_live_mcp_and_scene_updates`.
- **F21 (6)**: `test_t1_f21_web_package_manifest_declares_react_vite_ts_three`, `test_t1_f21_typescript_typecheck_passes_zero_errors`, `test_t1_f21_vite_production_build_succeeds_and_emits_dist_assets`, `test_t1_f21_headless_chrome_loads_ui_zero_console_errors_with_canvas`, `test_t1_f21_ui_displays_four_elements_controls_gallery_film_and_mcp_inspector`, `test_t1_f21_readme_documents_setup_mcp_workbench_and_reproduction`.

---

### 3.2 Tier 2 — Boundary, Edge, Negative & Security Cases (`E2E-3`, 5 modules, 120 tests)

Every test carries `@pytest.mark.tier2` and applies boundary-value analysis, category partitioning, and adversarial security probing.

#### Module 2A: `tests/e2e/test_tier2_runtime_bridge_mcp.py` (`F01–F06`, 36 tests)
- **F01 (6)**: `test_t2_f01_blender_nonexistent_blend_file_returns_nonzero_or_error`, `test_t2_f01_blender_invalid_python_syntax_exits_nonzero`, `test_t2_f01_blender_5x_rejects_legacy_eevee_next_enum`, `test_t2_f01_blender_5x_rejects_unprefixed_agx_look_name`, `test_t2_f01_ffmpeg_missing_input_fails_gracefully`, `test_t2_f01_blender_background_mode_does_not_fire_app_timers`.
- **F02 (6)**: `test_t2_f02_malformed_json_returns_invalid_json_error_and_recovers`, `test_t2_f02_empty_nul_frame_returns_error_and_recovers`, `test_t2_f02_missing_nul_terminator_eof_and_timeout_recovery`, `test_t2_f02_oversized_frame_gt_10mib_rejected_and_daemon_survives`, `test_t2_f02_unknown_command_and_missing_type_return_structured_error`, `test_t2_f02_hmac_missing_wrong_tampered_auth_rejected`.
- **F03 (6)**: `test_t2_f03_cli_nonzero_python_exception_captured_cleanly`, `test_t2_f03_cli_strict_timeout_kills_runaway_process`, `test_t2_f03_cli_large_stdout_output_capped_or_bounded`, `test_t2_f03_cli_corrupt_blend_file_rejected_cleanly`, `test_t2_f03_cli_does_not_block_on_stdin_read`, `test_t2_f03_cli_dead_bridge_port_reports_actionable_error`.
- **F04 (6)**: `test_t2_f04_stdio_malformed_json_returns_parse_error_minus_32700`, `test_t2_f04_stdio_unknown_jsonrpc_method_returns_minus_32601`, `test_t2_f04_streamable_http_evil_origin_returns_403`, `test_t2_f04_streamable_http_spoofed_localhost_prefix_origin_returns_403`, `test_t2_f04_streamable_http_malformed_json_body_returns_400`, `test_t2_f04_streamable_http_get_or_wrong_method_handled_cleanly`.
- **F05 (6)**: `test_t2_f05_unknown_tool_name_returns_error`, `test_t2_f05_unknown_resource_uri_returns_error`, `test_t2_f05_unknown_prompt_name_returns_error`, `test_t2_f05_get_object_info_missing_object_returns_is_error`, `test_t2_f05_invalid_primitive_and_wrong_param_types_rejected`, `test_t2_f05_inspect_bpy_api_unknown_and_empty_symbol_handled`.
- **F06 (6)**: `test_t2_f06_ast_blocks_os_subprocess_socket_imports_and_aliases`, `test_t2_f06_ast_blocks_eval_exec_compile_open_builtins`, `test_t2_f06_ast_blocks_getattr_and_dunder_subclasses_sandbox_escapes`, `test_t2_f06_ast_blocks_bpy_ops_script_and_wm_append_operators`, `test_t2_f06_weak_sandbox_blocks_sys_exit_and_wm_quit_blender`, `test_t2_f06_path_jail_blocks_dotdot_absolute_nullbyte_and_symlink_escapes`.

#### Module 2B: `tests/e2e/test_tier2_scene_props.py` (`F07–F12`, 32 tests)
- **F07 (5)**: `test_t2_f07_bench_reset_scene_idempotency_no_duplicate_objects`, `test_t2_f07_benchtop_not_pure_mirror_and_not_pure_matte`, `test_t2_f07_no_station_base_penetrates_below_bench_surface`, `test_t2_f07_background_wall_and_bokeh_behind_backsplash`, `test_t2_f07_world_background_dark_studio_low_ambient`.
- **F08 (5)**: `test_t2_f08_invalid_station_preset_name_rejected`, `test_t2_f08_no_horizontal_bbox_overlap_between_adjacent_stations`, `test_t2_f08_rear_valves_strictly_behind_apparatus_and_in_front_of_backsplash`, `test_t2_f08_argon_and_neon_valves_never_open_during_animation`, `test_t2_f08_carbon_and_hydrogen_hoses_stay_above_benchtop`.
- **F09 (6)**: `test_t2_f09_carbon_and_hydrogen_burners_distinct_air_collar_states`, `test_t2_f09_burner_bases_non_zero_scale_and_valid_normals_no_nan`, `test_t2_f09_carbon_needle_knob_closed_vs_open_angle_bounds`, `test_t2_f09_tirrill_stands_present_under_argon_and_neon_tubes_too`, `test_t2_f09_burner_barrels_preserve_heat_bluing_across_all_4_stands`, `test_t2_f09_set_material_on_missing_burner_object_returns_is_error`.
- **F10 (5)**: `test_t2_f10_unlit_neon_tube_remains_clear_refractive_glass_not_opaque_black`, `test_t2_f10_plasma_core_contained_strictly_inside_glass_tube_bounds`, `test_t2_f10_discharge_tube_glass_no_degenerate_zero_thickness`, `test_t2_f10_hv_cables_do_not_cross_between_left_and_right_stations`, `test_t2_f10_unlit_argon_and_neon_zero_emission_in_all_off_preset`.
- **F11 (6)**: `test_t2_f11_insulator_mirroring_prevents_crossed_hv_leads`, `test_t2_f11_psu_off_state_dark_jewel_and_toggle_down`, `test_t2_f11_triptych_unlit_neon_keeps_neon_psu_off_while_argon_psu_on`, `test_t2_f11_argon_solo_preset_keeps_right_psu_and_burners_off`, `test_t2_f11_psu_plaques_not_identical_copy_pasted_texture`, `test_t2_f11_psu_flanks_do_not_collide_with_outer_discharge_tubes`.
- **F12 (5)**: `test_t2_f12_tape_labels_no_z_fighting_below_benchtop`, `test_t2_f12_carbon_and_ch4_tapes_do_not_overlap_each_other`, `test_t2_f12_tape_labels_remain_inside_front_bench_edge`, `test_t2_f12_tape_textures_all_five_distinct_non_blank`, `test_t2_f12_tape_strips_do_not_clip_into_hex_bases`.

#### Module 2C: `tests/e2e/test_tier2_vfx_animation.py` (`F13–F17`, 28 tests)
- **F13 (5)**: `test_t2_f13_argon_intensity_zero_turns_off_emission`, `test_t2_f13_argon_negative_intensity_rejected_or_clamped`, `test_t2_f13_argon_intensity_above_3_0_rejected_or_clamped`, `test_t2_f13_argon_invalid_voltage_negative_rejected`, `test_t2_f13_argon_unlit_vs_lit_render_violet_contrast`.
- **F14 (6)**: `test_t2_f14_carbon_intensity_zero_and_disabled_extinguishes_both_cone_and_plume`, `test_t2_f14_carbon_negative_intensity_and_negative_turbulence_rejected`, `test_t2_f14_carbon_extreme_intensity_over_3_0_rejected`, `test_t2_f14_carbon_flame_not_pure_monochrome_orange_must_retain_cyan_cone`, `test_t2_f14_carbon_pre_ignition_frames_f000_to_f246_stay_extinguished`, `test_t2_f14_carbon_intensity_boundary_max_3_0_succeeds_without_nan`.
- **F15 (6)**: `test_t2_f15_hydrogen_dimmer_and_slimmer_than_carbon_in_same_render`, `test_t2_f15_hydrogen_intensity_zero_and_disabled_extinguishes_plume_and_vortex`, `test_t2_f15_hydrogen_negative_and_excessive_intensity_rejected`, `test_t2_f15_hydrogen_vortex_dissipates_after_ignition_steady_state`, `test_t2_f15_hydrogen_not_yellow_orange_soot_color`, `test_t2_f15_hydrogen_pre_ignition_frames_stay_extinguished`.
- **F16 (6)**: `test_t2_f16_unlit_neon_clear_glass_vs_lit_crimson_render_contrast`, `test_t2_f16_neon_hue_is_fiery_crimson_not_cyberpunk_magenta`, `test_t2_f16_invalid_element_name_rejected_by_configure_station`, `test_t2_f16_neon_intensity_negative_and_above_3_0_rejected`, `test_t2_f16_neon_remains_unlit_through_acts_1_2_3`, `test_t2_f16_neon_intensity_zero_extinguishes_plasma_keeps_glass`.
- **F17 (5)**: `test_t2_f17_invalid_camera_preset_name_rejected`, `test_t2_f17_invalid_camera_lens_and_dof_extremes_rejected`, `test_t2_f17_degenerate_camera_location_equals_target_handled`, `test_t2_f17_out_of_range_frame_number_in_render_preview_handled`, `test_t2_f17_s19_fade_to_black_and_s20_end_fade_in_mp4`.

#### Module 2D: `tests/e2e/test_tier2_render_audio_film.py` (`F18–F19`, 12 tests)
- **F18 (6)**: `test_t2_f18_render_preview_missing_camera_name_returns_is_error`, `test_t2_f18_render_preview_zero_negative_dimensions_and_samples_rejected`, `test_t2_f18_render_preview_invalid_engine_legacy_eevee_next_rejected`, `test_t2_f18_export_scene_unsupported_format_and_empty_filename_rejected`, `test_t2_f18_render_preview_return_image_false_omits_base64_blob`, `test_t2_f18_render_glare_false_vs_glare_true_both_succeed_without_compositor_crash`.
- **F19 (6)**: `test_t2_f19_mp4_zero_corrupt_or_frozen_frames_across_all_20_shots`, `test_t2_f19_mp4_audio_no_dc_offset_and_no_hard_clipping`, `test_t2_f19_mp4_audio_video_duration_drift_within_bounds`, `test_t2_f19_mp4_audio_ends_with_clean_silence_decay`, `test_t2_f19_hero_stills_zero_corrupt_or_all_black_images`, `test_t2_f19_build_and_render_script_rejects_unknown_cli_flag`.

#### Module 2E: `tests/e2e/test_tier2_workbench_web.py` (`F20–F21`, 12 tests)
- **F20 (6)**: `test_t2_f20_artifacts_path_traversal_raw_dotdot_encoded_and_symlink_blocked`, `test_t2_f20_mounted_mcp_rejects_evil_origin_with_403`, `test_t2_f20_invalid_rest_payloads_return_400_or_422`, `test_t2_f20_single_flight_render_lock_concurrent_requests`, `test_t2_f20_websocket_malformed_frames_and_abrupt_disconnect_handled`, `test_t2_f20_api_mcp_call_blocks_ast_safe_mode_and_logs_error_in_audit`.
- **F21 (6)**: `test_t2_f21_nonexistent_frontend_asset_returns_404_not_500`, `test_t2_f21_ui_handles_backend_unavailable_gracefully_no_blank_crash`, `test_t2_f21_ui_handles_mcp_tool_error_banner_gracefully`, `test_t2_f21_mobile_and_narrow_viewport_no_horizontal_overflow_crash`, `test_t2_f21_glb_served_to_browser_has_valid_binary_content_type_and_loads`, `test_t2_f21_web_build_produces_no_source_map_secret_leak_or_dev_localhost_hardcode`.

---

### 3.3 Tier 3 — Cross-Feature Pairwise Combinations (`E2E-4`, 2 modules, 32 tests)

Every test carries `@pytest.mark.tier3`.

#### Module 3A: `tests/e2e/test_tier3_protocol_scene_vfx.py` (16 tests)
1. `test_t3_f02_f04_stdio_mcp_drives_live_tcp_daemon_scene_build` (`F02 + F04 + F05`)
2. `test_t3_f02_f04_streamable_http_mcp_drives_live_tcp_daemon` (`F02 + F04 + F05`)
3. `test_t3_f02_f06_hmac_auth_bridge_combined_with_ast_safe_mode` (`F02 + F06`)
4. `test_t3_f03_f18_cli_fallback_exports_blend_and_renders_cycles_still` (`F01 + F03 + F18`)
5. `test_t3_f05_f08_f11_build_preset_triptych_unlit_neon_cross_station_state` (`F05 + F08 + F10 + F11 + F16`)
6. `test_t3_f05_f13_f16_toggle_argon_and_neon_independently_no_crosstalk` (`F05 + F11 + F13 + F16`)
7. `test_t3_f05_f14_f15_toggle_carbon_and_hydrogen_flames_with_render_diff` (`F05 + F14 + F15 + F18`)
8. `test_t3_f07_f13_f16_dark_bench_captures_distinct_violet_and_crimson_reflections` (`F07 + F13 + F16 + F18`)
9. `test_t3_f08_f09_f14_carbon_valve_knob_and_flame_coupled_in_act2` (`F08 + F09 + F14 + F17`)
10. `test_t3_f08_f09_f15_hydrogen_valve_collar_vortex_and_flame_coupled_in_act3` (`F08 + F09 + F15 + F17`)
11. `test_t3_f10_f11_f13_argon_psu_toggle_jewel_breakdown_and_plasma_act1` (`F10 + F11 + F13 + F17`)
12. `test_t3_f10_f11_f16_neon_psu_toggle_jewel_arc_and_crimson_plasma_act4` (`F10 + F11 + F16 + F17`)
13. `test_t3_f05_f17_camera_presets_and_shot_framing_across_all_4_acts` (`F05 + F12 + F17`)
14. `test_t3_f05_f06_resources_reflect_live_mcp_mutations_and_exports` (`F05 + F06 + F18`)
15. `test_t3_f05_f18_create_object_set_material_and_render_preview_roundtrip` (`F05 + F18`)
16. `test_t3_f06_f18_path_jail_and_safe_mode_enforced_identically_over_stdio_and_http` (`F04 + F06 + F18`)

#### Module 3B: `tests/e2e/test_tier3_render_workbench_e2e.py` (16 tests)
1. `test_t3_f18_f20_workbench_build_exports_glb_and_serves_valid_binary` (`F18 + F20`)
2. `test_t3_f13_f16_f20_workbench_station_patch_updates_blender_and_cycles_render` (`F13 + F16 + F18 + F20`)
3. `test_t3_f17_f20_workbench_camera_post_changes_rendered_viewpoint` (`F17 + F18 + F20`)
4. `test_t3_f04_f20_workbench_mounted_mcp_shares_live_state_with_rest_api` (`F04 + F05 + F20`)
5. `test_t3_f05_f20_workbench_mcp_call_triggers_ws_event_and_audit_log` (`F05 + F20`)
6. `test_t3_f18_f20_workbench_render_emits_ws_progress_or_complete_event` (`F18 + F20`)
7. `test_t3_f18_f20_workbench_export_blend_and_glb_downloadable_with_sha256` (`F18 + F20`)
8. `test_t3_f06_f20_workbench_security_headers_and_path_jail_unified` (`F06 + F20`)
9. `test_t3_f18_f19_canonical_blend_reproduces_cycles_render_and_matches_stills` (`F18 + F19`)
10. `test_t3_f18_f21_canonical_glb_compatible_with_threejs_pbr_extensions` (`F18 + F21`)
11. `test_t3_f19_f20_workbench_scene_manifest_serves_hero_renders_and_film_mp4` (`F19 + F20`)
12. `test_t3_f19_f20_mp4_byte_range_streaming_supported_for_web_player` (`F19 + F20 + F21`)
13. `test_t3_f20_f21_browser_loads_live_workbench_and_fetches_scene_and_tools` (`F20 + F21`)
14. `test_t3_f20_f21_browser_station_toggle_dispatches_patch_and_updates_ui` (`F20 + F21`)
15. `test_t3_f19_f21_storyboard_shots_in_api_match_20_shot_film_timeline` (`F17 + F19 + F20 + F21`)
16. `test_t3_f02_f20_workbench_recovers_health_across_sequential_render_and_export` (`F02 + F18 + F20`)

---

## Section 4 — Test Architecture, Fixture & Helper Contracts (`tests/e2e/conftest.py` & `tests/e2e/helpers.py`)

> **Downstream Contract Guarantee**: `E2E-2`, `E2E-3`, and `E2E-4` test modules MUST import symbols strictly via package-relative imports (`from .helpers import ...`) and request fixtures strictly by the exact names listed below.

### 4.1 `tests/e2e/conftest.py` — Complete Fixture & Hook Roster

| Hook / Fixture | Scope | Return / Yield Type | Behavior & Failure Semantics |
|---|---|---|---|
| `pytest_configure(config)` | hook | `None` | Programmatically registers `tier1`, `tier2`, `tier3`, `tier4` markers for `--strict-markers`. |
| `project_root` | `session` | `Path` | Repository root (`Path(__file__).resolve().parents[2]`). |
| `artifacts_dir` | `session` | `Path` | `project_root / "artifacts"`. |
| `sut_python` | `session` | `Path` | `resolve_sut_python(project_root)` (`E2E_SUT_PYTHON` → `.venv/bin/python` → non-pipx `sys.executable` → `python3`). |
| `blender_bin` | `session` | `Path` | Real Blender 5.2.5 LTS binary (`pytest.fail` citing M1/F01 if missing). |
| `ffmpeg_bin` | `session` | `Path` | Real `ffmpeg` binary (`pytest.fail` citing M1/F01 if missing). |
| `ffprobe_bin` | `session` | `Path` | Real `ffprobe` binary (`pytest.fail` citing M1/F01 if missing). |
| `canonical_artifacts` | `session` | `CanonicalArtifacts` | Read-only descriptor (`blend_path`, `glb_path`, `mp4_path`, `renders_dir`, `require_*()`, `find_hero_render()`, `find_all_hero_renders()`). |
| `free_tcp_port` | `function` | `int` | Ephemeral loopback TCP port allocated via `allocate_free_port("127.0.0.1")`. |
| `temp_artifact_name` | `function` | `TempArtifactManager` | Callable generating jailed `_e2e_tmp_<uuid8>_<suffix>` names (strictly validates `token` against `^[A-Za-z0-9_-]+$` and rejects leading `/`, `\`, or `..` in `subdir`); teardown unlinks ONLY matching prefix files/dirs (catching `.blend1`/`.bin`/`.mtl`) and never touches canonical artifacts. |
| `blender_daemon` | `session` | `BlenderDaemonHandle` | Shared headless Blender 5.2 `\0` TCP daemon on ephemeral port, ping-verified; process-group terminated on teardown. |
| `blender_client` | `function` | `BlenderTcpClient` | Fresh `\0` TCP client targeting `blender_daemon`; marks `_lab_scene_state.dirty = True` on teardown when neither `built_lab_scene` nor `animated_lab_scene` is requested. |
| `spawn_blender_daemon` | `function` | `Callable[..., BlenderDaemonHandle]` | Factory for isolated headless Blender daemon(s) (`token`, `token_file`, `blend_file`, `extra_env`); auto-stopped on teardown. |
| `spawn_mcp_stdio` | `function` | `Callable[..., McpStdioClient]` | Factory for isolated `python -m mcp_server` stdio clients (`host`, `port`, `safe_mode`, `token`, `token_file`, `protocol_version`, `auto_initialize`, `extra_env`); EOF→SIGTERM→SIGKILL on teardown; marks `_lab_scene_state.dirty = True` when targeting `blender_daemon.port` without `built_lab_scene`/`animated_lab_scene`. |
| `mcp_stdio_client` | `function` | `McpStdioClient` | Pre-initialized (`2026-07-28`) `stdio` MCP client connected to `blender_daemon` with `BLENDER_MCP_SAFE_MODE=1`; marks `_lab_scene_state.dirty = True` on teardown when neither `built_lab_scene` nor `animated_lab_scene` is requested. |
| `mcp_http_server` | `session` | `McpHttpServerHandle` | Standalone `python -m mcp_server --transport streamable-http` on ephemeral port connected to `blender_daemon`. |
| `mcp_http_client` | `function` | `McpStreamableHttpClient` | Pre-initialized (`2026-07-28`) Streamable HTTP client targeting `mcp_http_server`; deletes session on teardown (catching `OSError`/`HTTPException`/`ProtocolError`) and marks `_lab_scene_state.dirty = True` when neither `built_lab_scene` nor `animated_lab_scene` is requested. |
| `spawn_mcp_http` | `function` | `Callable[..., McpHttpServerHandle]` | Factory for isolated Streamable HTTP MCP server(s); auto-stopped on teardown; marks `_lab_scene_state.dirty = True` when targeting `blender_daemon.port` without `built_lab_scene`/`animated_lab_scene`. |
| `workbench_server` | `session` | `WorkbenchServerHandle` | Shared `python -m workbench_api` on ephemeral port connected to `blender_daemon`, readiness-verified on `GET /api/health`. |
| `workbench_client` | `function` | `WorkbenchClient` | Thread-safe REST/WS client targeting `workbench_server`; unconditionally marks `_lab_scene_state.dirty = True` on teardown. |
| `spawn_workbench` | `function` | `Callable[..., WorkbenchServerHandle]` | Factory for isolated Web Workbench server(s) (`token`, `token_file`, `extra_env`); auto-stopped on teardown; unconditionally marks `_lab_scene_state.dirty = True` when targeting `blender_daemon.port`. |
| `web_preview_server` | `session` | `WebPreviewHandle` | Auto-detects if `workbench_server` serves built HTML at `/` (catching `OSError`/`HTTPException`/`ProtocolError`); otherwise wraps `web/dist` behind `StaticProxyServer` proxying `/api/*`, `/mcp`, `/artifacts/*`, `/ws/*`. |
| `built_lab_scene` | `function` | `BuiltLabSceneHandle` | Zero-redundancy cached `"full_lit"` scene on `blender_daemon`; marks cache dirty immediately before rebuilding and rebuilds ONLY if unbuilt, preset changed, or marked dirty. |
| `animated_lab_scene` | `function` | `BuiltLabSceneHandle` | Zero-redundancy cached `"animated_20shot"` scene on `blender_daemon`; marks cache dirty immediately before rebuilding and rebuilds ONLY if preset differs or marked dirty. |
| `mutable_lab_scene` | `function` | `BuiltLabSceneHandle` | Depends on `built_lab_scene`; marks session cache dirty in `finally` so subsequent read-only tests get a pristine rebuild. |

### 4.2 `tests/e2e/helpers.py` — Complete Exported Symbol Reference (Pure Stdlib Top-Level)

#### A. Exceptions
- `SubprocessStartError(RuntimeError)`
- `ProtocolError(RuntimeError)` (attribute `.partial_data: bytes`)
- `BridgeTimeoutError(TimeoutError)`
- `McpProtocolError(ProtocolError)`
- `WebSocketError(ProtocolError)` (attributes `.status: int | None`, `.headers: dict[str, str]`)
- `WebSocketClosedError(WebSocketError)` (attributes `.code: int | None`, `.reason: str`)

#### B. Canonical Specification Constants
- `PROJECT_ROOT`, `BRIDGE_MAX_FRAME_BYTES` (`10_485_760`), `SUPPORTED_MCP_VERSIONS` (`("2026-07-28", "2025-11-25")`), `BLEND_INSPECT_SENTINEL` (`"E2E_BLEND_INSPECT_JSON::"`)
- `CANONICAL_COLLECTIONS` (10), `CANONICAL_OBJECTS` (27)
- `STATION_ORDER`, `STATION_SPACING_M` (`0.36`), `STATION_X`, `STATION_POSITIONS`, `VALVE_POSITIONS`, `CONNECTED_VALVE_STATIONS`, `UNCONNECTED_VALVE_STATIONS`, `TAPE_POSITIONS`, `PSU_POSITIONS`, `PSU_SPECS`, `BENCH_BOUNDS`
- `FILM_FPS` (`24.0`), `FILM_START_FRAME` (`0`), `FILM_END_FRAME` (`839`), `FILM_FRAME_COUNT` (`840`), `FILM_DURATION_SEC` (`35.0`), `AUDIO_SAMPLE_RATE` (`48_000`), `AUDIO_CHANNELS` (`2`)
- `SIGNATURE_HERO_SHOTS` (9), `STORYBOARD_SHOTS` (`S01..S20`), `KEY_ANIMATION_FRAMES`, `AUDIO_CUE_WINDOWS`
- `MCP_TOOL_NAMES` (13), `MCP_TOOL_ANNOTATIONS`, `MCP_RESOURCE_URIS` (5), `MCP_STATIC_RESOURCE_URIS` (3), `MCP_RESOURCE_TEMPLATE_URIS` (2), `MCP_PROMPT_NAMES` (3)
- `BRIDGE_ERROR_CODES` (8), `LAB_PRESETS` (5), `CAMERA_NAMED_PRESETS` (7), `CAMERA_SHOT_PRESETS` (`S01..S19`)
- `CANONICAL_ARTIFACT_NAMES`, `PROTECTED_CANONICAL_ARTIFACTS`, `VERBATIM_INSCRIPTIONS`, `AST_BYPASS_VECTORS`

#### C. Process, Environment, Port & UI Proxy Utilities
- `allocate_free_port(host="127.0.0.1") -> int`
- `resolve_sut_python(project_root: Path) -> Path`
- `build_sut_env(project_root: Path, overrides=None) -> dict[str, str]`
- `build_blender_env(overrides=None, *, clear_auth=True) -> dict[str, str]`
- `resolve_blender_bin() -> Path | None`, `resolve_tool_bin(name, env_var=None) -> Path | None`, `resolve_chrome_bin() -> Path | None`
- `sha256_bytes(data: bytes) -> str`, `sha256_file(path: Path | str) -> str`
- `RingBufferDrain`, `ManagedProcess`, `terminate_process(...)`, `run_subprocess_capture(...)`, `run_blender_background(...)`
- `CanonicalArtifacts`, `TempArtifactManager`
- `BlenderDaemonHandle`, `McpHttpServerHandle`, `WorkbenchServerHandle`, `BuiltLabSceneHandle`, `WebPreviewHandle`
- `start_blender_daemon(...)`, `start_mcp_stdio(...)`, `start_mcp_http_server(...)`, `start_workbench_server(...)`
- `StaticProxyServer(dist_dir, api_host, api_port, *, host="127.0.0.1", port=0)` (static file jail + `/api/*`, `/mcp`, `/artifacts/*` HTTP proxy + `/ws/*` WebSocket TCP tunnel)
- `run_chrome_ui_probe(url, *, viewport=(1440, 900), actions=None, block_api=False, wait_after_load_ms=1500, timeout_ms=30000) -> dict[str, Any]`

#### D. Protocol Clients & MCP Result Extractors
- `canonical_json(payload) -> str`, `compute_bridge_hmac(payload_without_auth, nonce, token) -> str`, `attach_bridge_auth(payload, token, nonce=None) -> dict`
- `BlenderTcpConnection`, `BlenderTcpClient`:
  - `open_connection`, `send_raw`, `recv_raw_until_nul`, `send_malformed`, `request`, `ping`, `command`, `execute`
- `McpStdioClient`:
  - Attributes: `raw_stdout_lines`, `stdout_pollution`, `notifications`, `negotiated_version`, `server_info`, `server_capabilities`
  - Methods: `send_raw_line`, `read_raw_line`, `read_message`, `assert_clean_stdout`, `notify`, `request`, `initialize`, `ping`, `list_tools`, `call_tool`, `call_tool_raw`, `list_resources`, `list_resource_templates`, `read_resource`, `list_prompts`, `get_prompt`, `stderr_tail`, `close`
- `McpHttpResponse`, `parse_sse_stream(raw_bytes) -> list[dict[str, str]]`, `McpStreamableHttpClient`:
  - Methods: `post_raw`, `delete_session`, `notify`, `initialize`, `request`, `list_tools`, `call_tool`, `call_tool_raw`, `list_resources`, `list_resource_templates`, `read_resource`, `list_prompts`, `get_prompt`
- `HttpResponse`, `WorkbenchClient`:
  - Methods: `request_raw` (auto-routes un-normalized paths containing `..`, `\`, `\x00`, or `raw_socket=True` over raw TCP with zero URL normalization), `get`, `post`, `patch`, `delete`, `connect_ws(path="/ws/events") -> WebSocketClient`, `mcp_client(path="/mcp") -> McpStreamableHttpClient`
- `WebSocketClient` (pure-stdlib RFC 6455):
  - Methods: `connect`, `send_raw_bytes`, `send_text`, `send_bytes`, `send_json`, `send_ping`, `recv`, `recv_text`, `recv_json`, `recv_until`, `close(code=1000, reason="", abrupt=False)`
- MCP result extractors: `is_mcp_error_result(call_result)`, `extract_mcp_tool_text(call_result)`, `extract_mcp_tool_json(call_result)`, `extract_mcp_images(call_result)`

#### E. Binary, `.blend`, Visual/Spectral, MP4 & Audio Analyzers
- `parse_glb(path_or_bytes) -> dict[str, Any]` (raises `ValueError` on bad magic/version/length/alignment/JSON/missing BIN; safely handles null/non-dict extensions and classifies `emissive_materials` iff `(any(emissiveFactor > 0) or emissiveTexture) and emissiveStrength > 0.0`)
- `parse_png_header(path_or_bytes) -> dict[str, Any]` (raises `ValueError` on bad signature/IHDR/CRC32, corrupted `IDAT` CRC32, `IEND` before `IDAT`, trailing chunks/bytes after `IEND`, or missing `IDAT`/`IEND`)
- `verify_blend_magic(path_or_bytes) -> dict[str, Any]` (`{"valid": bool, "format": "uncompressed"|"zstd"|"gzip"|"unknown", ...}` supporting both Blender 5.0+ 17-byte `BLENDER17-...` and legacy 12-byte uncompressed `.blend` headers plus zstd/gzip, rejecting malformed `BLENDER` payloads)
- `inspect_blend_file(blender_bin, blend_path, *, project_root=None, sample_frames=None, sample_objects=None, timeout=120.0) -> dict[str, Any]` (strict `--background --disable-autoexec <blend_path> --python-expr ...`, Blender 5.2 compositor Glare `strength` + optional `mix`, `ShaderNodeVolumePrincipled` & linked-emission `emission_linked` detection, and slotted/layered action traversal)
- `decode_image_rgb(path_or_bytes)` (lazy `PIL.Image` + `numpy`), `frame_mad(rgb_a, rgb_b) -> float`
- `find_hero_render(renders_dir, shot_id) -> Path | None` (digit-boundary regex preventing `S02` matching `S20`/`S020`, excluding `_e2e_tmp_*` files/dirs with deterministic `str(p).lower()` tie-breaking), `find_all_hero_renders(renders_dir, shots=SIGNATURE_HERO_SHOTS)`
- `compute_roi_stats(rgb, x0_frac=0.0, y0_frac=0.0, x1_frac=1.0, y1_frac=1.0, *, bright_luma_threshold=40.0) -> dict[str, Any]` (raises `ValueError` on 0×0 inputs; AgX-aware BT.709 + channel-max mask, 5–95% span + `mean_luminous_row_width_frac`, `white_bright_mean_luma`, `color_ratios` for `cyan`, `blue`, `violet`, `orange`, `crimson`, `magenta`, `royal_blue`, `white_bright`, plus centroids & anti-magenta red-dominant `B`/`G` metrics)
- Structured spectral predicates returning `{"passed": bool, "reason": str, "metrics": dict[str, Any]}`:
  - `check_argon_spectral` (enforces `luma_std >= 3.0`)
  - `check_carbon_spectral`
  - `check_hydrogen_spectral` (enforces `luma_std >= 3.0`)
  - `check_hydrogen_vs_carbon` (enforces presence floors on both Carbon orange & Hydrogen blue/brightness in addition to dimmer/narrower ordering)
  - `check_neon_unlit`
  - `check_neon_lit_spectral` (strict anti-magenta guard + `luma_std >= 3.0`)
  - `check_neon_unlit_vs_lit`
  - `check_s19_wide_hero` (includes secondary anti-magenta `red_dom_mean_b` guard on Neon column)
  - `check_s20_end_card` (uses `white_bright_mean_luma - full["mean_luma"] >= 90.0` and `max_luma - full["mean_luma"] >= 100.0`)
- MP4 & Audio analyzers:
  - `probe_media_container(mp4_path, ffprobe_bin="ffprobe", *, allow_av_fallback=True) -> dict[str, Any]` (safely handles `"N/A"`/empty numeric metadata)
  - `extract_video_frame_rgb(mp4_path, frame_idx, ffmpeg_bin="ffmpeg")`
  - `extract_video_frames_rgb(mp4_path, frame_indices, ffmpeg_bin="ffmpeg")`
  - `compute_pcm_rms_envelope(pcm_f32le_bytes, sample_rate, channels, *, window_sec=0.5, force_stdlib=False) -> dict[str, Any]` (pure-stdlib `array("f")` + `math` fallback when `numpy` unavailable; exposes `max_abs_dc_offset`, `signed_mean_dc_offset`, and sets `dc_offset = max_abs_dc_offset`)
  - `analyze_audio_rms_envelope(mp4_path, window_sec=0.5, ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe") -> dict[str, Any]`
  - `max_rms_in_window(envelope, t_start, t_end) -> float`, `mean_rms_in_window(envelope, t_start, t_end) -> float`
  - `max_dbfs_in_window(envelope, t_start, t_end) -> float`, `mean_dbfs_in_window(envelope, t_start, t_end) -> float`

---

## Section 5 — Tier 4 Real-World End-to-End Acceptance Workloads (`E2E-4`, 2 modules, 14 workloads)

Every workload carries `@pytest.mark.tier4`.

### Module 4A: `tests/e2e/test_tier4_film_reproduction.py` (7 workloads)
1. **`test_t4_cold_start_mcp_full_lab_build_export_and_preview_workload`**: Fresh ephemeral daemon + fresh `stdio` MCP client → `blender_health` → `build_elements_lab("full_lit")` → verify 10 collections & 27 canonical objects → `set_camera_view("hero_wide")` → `render_preview(640×360, 16 spp, return_image=True)` (4-element spectral verification on decoded PNG) → `configure_element_station("neon", enabled=False)` → second preview (crimson gone) → `export_scene("blend")` & `export_scene("glb")` → `blender://artifacts/list` → clean EOF exit 0.
2. **`test_t4_visual_spectral_and_composition_fidelity_all_9_hero_stills`**: Full pixel/ROI/spectral audit across all 9 canonical Cycles CPU HD hero stills (`S02, S04, S08, S12, S14, S16, S18, S19, S20`, `>= 1280×720`, 16:9): PSU plaques & jewels (`S02`/`S16`), Argon violet (`S04`), Carbon cyan `C₂` cone + yellow-orange soot plume (`S08`), Hydrogen macro burner contrast (`S12`), triptych Carbon vs dimmer/slimmer Hydrogen vs unlit Neon glass (`S14`), Hydrogen + lit crimson Neon (`S18`), symmetrical 4-element `S19` with bench reflections, and royal-blue `Gemini 4 Neon` end card (`S20`).
3. **`test_t4_35s_24fps_840frame_mp4_container_and_act_choreography_workload`**: Forensic container + frame-sequence verification of `artifacts/gemini_elements_3d_reproduction.mp4`: H.264 `yuv420p`, 16:9 (`>= 640×360`), `24.0 fps`, `840 ± 2` frames, `34.8–35.3s`; decodes keyframes across Acts 1–5 verifying Argon breakdown→steady (`f080`/`f130`), Carbon pre-ignition→eruption (`f244`/`f258`), Hydrogen ignition→triptych (`f405`/`f440`), Neon breakdown→steady (`f540`/`f585`), `S19` 4-element lit→fade-to-black (`f640`→`f714`), `S20` blue end card→fade-to-black (`f768`→`f839`), plus continuous intra-shot camera motion (`frame_mad > 0`).
4. **`test_t4_48khz_stereo_audio_rms_cue_envelope_sync_workload`**: Decodes 48 kHz stereo AAC audio of `gemini_elements_3d_reproduction.mp4` into float32 PCM; verifies 48,000 Hz, 2 channels, unclipped, negligible DC bias, A/V duration alignment (`<= 0.25s`), quiet opening ambient bed `[0.0–1.5s]`, elevated acoustic energy in all 4 elemental ignition windows (`Argon [3.0–5.0s]`, `Carbon [9.8–12.0s]`, `Hydrogen [16.4–18.5s]`, `Neon [22.0–24.2s]`), active finale `[25.5–28.8s]`, end-card chord swell `[30.0–33.8s]`, and clean silence decay at `[34.5–35.0s]`.
5. **`test_t4_archival_blend_reopen_and_physics_audit_workload`**: Opens canonical `artifacts/neon_elements_lab.blend` in standalone `blender --background` via `inspect_blend_file`; verifies all 10 collections, 27 canonical objects, metric layout (`-0.54/-0.18/+0.18/+0.54`), mirrored PSU insulators, Cycles CPU + `AgX - Punchy` + Blender 5.x CPU Compositor `Fog Glow`, 24 fps 840-frame timeline, and live verification render from the `.blend`.
6. **`test_t4_webgl_glb_fidelity_and_threejs_render_parity_workload`**: Binary glTF 2.0 audit of `artifacts/neon_elements_lab.glb` via `parse_glb` (meshes, nodes, emissive & transmissive materials, valid BIN buffer) plus headless Chrome SwiftShader WebGL load via `web_preview_server` + `run_chrome_ui_probe` verifying non-blank rendered `<canvas>`.
7. **`test_t4_mcp_driven_reproduction_script_end_to_end_verification`**: Audits `scripts/build_and_render_via_mcp.py` CLI contract (`--help`, `--profile` flag) and cross-checks canonical artifacts' existence, integrity, SHA-256 digests, and live exposure via MCP `blender://artifacts/list`.

### Module 4B: `tests/e2e/test_tier4_workbench_security.py` (7 workloads)
1. **`test_t4_full_web_workbench_live_user_journey_api_ws_mcp`**: End-to-end REST + WS + `/mcp` + `/artifacts/*` workflow: `/api/health` → `WS /ws/events` → `POST /api/scene/build` (`scene_updated`) → `GET /api/scene` → `PATCH /api/stations/neon` (OFF→ON) → `POST /api/camera` → `POST /api/render` (`render_complete` + PNG SHA-256 fetch) → `POST /api/export` (`glb` fetch + `parse_glb`) → `POST /api/mcp/call` (`mcp_call` + `/api/mcp/logs` audit).
2. **`test_t4_headless_browser_interactive_workbench_ui_e2e`**: Production `web/dist` UI loaded via `run_chrome_ui_probe` against `web_preview_server`: non-blank Three.js `<canvas>`, all 4 element labels/controls, Cycles Render Plate gallery images (`naturalWidth > 0`), 20-shot MP4 `<video>` metadata, MCP Tool Inspector listing 13 tools, zero uncaught page/console errors.
3. **`test_t4_comprehensive_security_penetration_and_isolation_workload`**: Multi-layer security gauntlet: (1) `/mcp` `Origin` `403` DNS-rebinding tests; (2) raw TCP `/artifacts/*` `..`, `%2e%2e`, symlink escapes → `400`/`403`/`404`; (3) MCP path jail escapes → `is_mcp_error_result`; (4) all `AST_BYPASS_VECTORS` across `stdio`, `/mcp`, `/api/mcp/call`; (5) TCP HMAC invalid/tampered auth + Blender `WeakSandboxForLLM` (`sys.exit`, `wm.quit_blender`); verifies zero escapes and uninterrupted daemon health.
4. **`test_t4_dual_transport_mcp_interop_2025_and_2026_clients_workload`**: Concurrent MCP `stdio` client (`2025-11-25`) + Streamable HTTP `/mcp` client (`2026-07-28`) driving the same live Blender daemon: interleaved tool/resource/prompt/render calls with coherent shared state and `assert_clean_stdout()`.
5. **`test_t4_single_flight_render_contention_and_recovery_workload`**: 3 overlapping `POST /api/render` calls via thread-safe `WorkbenchClient` while monitoring `/api/health` and `WS /ws/events`; verifies zero `500`s, clean `409`/queued/serialized protection, and full post-contention recovery.
6. **`test_t4_daemon_fault_tolerance_and_malformed_traffic_recovery_workload`**: Sustained malformed traffic storm (broken `\0` JSON, empty NUL, `>10 MiB` frame, abrupt TCP EOF, broken WS frames via `send_raw_bytes`, invalid REST `422` payloads) followed immediately by a full healthy build → patch → render → export cycle.
7. **`test_t4_cli_fallback_vs_live_daemon_parity_workload`**: Compares scene inspection and Cycles CPU preview rendering between live `\0` TCP daemon and isolated ephemeral `blender --background --factory-startup` CLI execution on the same saved `.blend`, verifying identical 4-station inventory, `AgX - Punchy` / `Fog Glow` config, and valid PNG outputs.

---

## Section 6 — Contract Flexibilities & Anti-Brittleness Invariants Ledger

To prevent false-negative failures when compliant M1–M5 implementations exercise legitimate design freedom under `PROJECT.md`, every E2E test enforces the **contract invariant** rather than incidental implementation details:

| # | Contract Area | Valid SUT Variation | Required Invariant Assertion |
|---:|---|---|---|
| 1 | **Single-flight render lock (`POST /api/render`)** | `PROJECT.md §5` specifies `409` if busy; `survey_3 §5.6` also allows queued (`202`) or lock serialization | Zero `5xx` errors, daemon stays healthy, active render returns `200`, contending request returns `409` or `202` (or serialized `200` with valid PNG and non-crashing `active_job` lock). |
| 2 | **`GET /artifacts/*` path traversal** | FastAPI/Starlette/custom jail may answer `400`, `403`, or `404` | Assert `status in (400, 403, 404)` (NEVER `200`) AND body leaks zero out-of-jail content; send un-normalized paths via `WorkbenchClient.request_raw(...)` raw TCP mode. |
| 3 | **Invalid REST payloads & unknown station element** | Pydantic emits `422`; manual validation emits `400`; missing path param emits `404` | Assert `status in (400, 422)` for invalid JSON/schema payloads; `status in (400, 404, 422)` for invalid `{element}`; strictly `403` for invalid `/mcp` `Origin`. |
| 4 | **MCP tool/resource/prompt error envelope** | `mcp>=2.0` emits `CallToolResult(isError=True)` for tool errors, while schema/resource/prompt misses may emit JSON-RPC `{"error": ...}` | `is_mcp_error_result()` accepts EITHER `isError=True` OR JSON-RPC `"error"` object (never silent success). |
| 5 | **MCP Streamable HTTP response format** | Server may answer `/mcp` with `application/json` OR `text/event-stream` (SSE), and may or may not emit `Mcp-Session-Id` (`2025-11-25` vs stateless `2026-07-28`) | `McpStreamableHttpClient` parses BOTH JSON and multi-line SSE `data:` streams and propagates `Mcp-Session-Id` only when issued; notifications accept `202` (or `200`/`204`). |
| 6 | **Oversized TCP frame (`>10 MiB`) & missing `\0`** | Bridge may emit `REQUEST_TOO_LARGE`/`TIMEOUT` JSON before closing OR immediately drop/reset TCP socket | Accept structured error response OR clean EOF/reset without crashing daemon (always verified by subsequent healthy `ping()`). |
| 7 | **HMAC canonical payload encoding** | `ensure_ascii=True` vs `False` could differ on non-ASCII strings | Use pure ASCII payloads (e.g. `{"type": "ping"}`) for HMAC sign/verify tests so `canonical_json` is byte-identical across implementations. |
| 8 | **3D spatial coordinates & rotation tolerances** | Bevel/mesh padding or pivot conventions around canonical metric coordinates | Station X: `±0.03 m` + strict monotonic order `X_Ar < X_C < X_H < X_Ne` + spacing `0.36 ± 0.03 m`; benchtop `Z_top = 0.0 ± 0.005 m`; bounds `±0.05 m`; valve rotation `90° ± 20°`; needle knob `35° ± 15°`. |
| 9 | **Sub-component object naming** | `PROJECT.md §4` freezes 10 collection names and 27 canonical object names, NOT internal sub-part names | Assert exact names ONLY for `CANONICAL_COLLECTIONS` (10) & `CANONICAL_OBJECTS` (27); inspect sub-parts via collection membership, spatial bbox, material properties, and case-insensitive keyword search. |
| 10 | **`.blend` compression format** | Blender 5.x supports uncompressed (`BLENDER`), Zstandard (`28 B5 2F FD`), and gzip (`1F 8B`) saves | `verify_blend_magic()` accepts all 3 formats AND `inspect_blend_file()` confirms real loadability in headless Blender 5.2. |
| 11 | **Hero still filenames (`S02..S20`)** | `PROJECT.md` specifies `artifacts/renders/*.png` matching `S02..S20` without fixing filename suffixes | `find_hero_render(renders_dir, shot_id)` uses digit-boundary regex `(?<![A-Za-z0-9]){shot_id}(?![0-9])` (so `S02` never matches `S20`/`S020`), requiring `>= 1280×720` 16:9 PNG. |
| 12 | **MP4 resolution profile (CPU-only 2-vCPU VM)** | `PROJECT.md` allows Cycles CPU `640×360`/`854×480` OR `BLENDER_EEVEE` `1280×720`/`1920×1080` for the 840-frame film | Strictly enforce H.264 `yuv420p`, 16:9 (`abs(w/h - 16/9) < 0.03`), `w >= 640`, `h >= 360`, `24.0 ± 0.05 fps`, `840 ± 2` frames, `34.8–35.3s`, `48000 Hz` 2-ch AAC. |
| 13 | **Visual spectral & audio RMS thresholds** | Cycles exposure/noise or audio mix gain can vary by a few stops/dB | Enforce relative & spectral-ratio invariants via `check_*` predicates (Argon blue-violet dominance, Carbon dual cyan+orange stratification, Hydrogen dimmer & narrower than Carbon, Neon fiery crimson with anti-magenta guard, audio ignition windows elevated above ambient intro + clean tail silence decay). |
| 14 | **Web UI serving topology & headless Chrome** | `workbench_api` may or may not mount `web/dist` at `/`; VM ships system `google-chrome` (`resolve_chrome_bin()`) rather than Playwright's bundled browser | `web_preview_server` auto-detects `GET /` else mounts `StaticProxyServer(web/dist → workbench_server)`; `run_chrome_ui_probe` passes `executable_path=resolve_chrome_bin()` + SwiftShader WebGL flags (`--use-gl=angle --use-angle=swiftshader --enable-webgl --ignore-gpu-blocklist --no-sandbox`). |

---

## Section 7 — Coverage Thresholds, Execution Budgets & Invocation Commands

### 7.1 Coverage & Integrity Gates
- **Feature Coverage**: 100% of `F01–F21` covered in BOTH Tier 1 (`>= 5` tests/feature; planned 124) and Tier 2 (`>= 5` tests/feature; planned 120), plus Tier 3 (`>= 25`; planned 32) and Tier 4 (`>= 12`; planned 14) = **290 planned tests**.
- **Zero-Defect Pass Gate**: 100% pass rate (0 failures, 0 errors, 0 vacuous skips) across Tiers 1 → 2 → 3 → 4 during M6 Phase 1 before Tier 5 adversarial hardening begins.
- **Static Hygiene Gates**:
  - `python3 -m py_compile tests/e2e/*.py` → exit `0`
  - `pytest --strict-markers --collect-only -q tests/e2e` → collects cleanly with zero warnings and zero third-party/SUT top-level imports
  - Opaque-box import audit: `rg -n "^\s*(from|import)\s+(blender_addon|mcp_server|scene_builder|workbench_api)\b" tests/e2e` → zero matches
  - Zero-skip audit: `rg -n "pytest\.skip|@pytest\.mark\.skip|pytest\.xfail" tests/e2e` → zero matches

### 7.2 2-vCPU VM Runtime Budgets
- **Tier 1 (124 tests)**: ~2–4 minutes (session `blender_daemon` + zero-redundancy `built_lab_scene` / `animated_lab_scene` + `workbench_server`; preview renders stay at `160×90`–`320×180`, 4–8 samples).
- **Tier 2 (120 tests)**: ~3–5 minutes (single 10s `\0` read-timeout stall test; fast low-res contrast previews; concurrent lock probe uses `640×360` 24 samples).
- **Tier 3 (32 tests)**: ~3–5 minutes (reuses session daemon & workbench server).
- **Tier 4 (14 workloads)**: ~4–7 minutes (audits pre-built canonical hero stills, `.blend`, `.glb`, and 840-frame `.mp4` directly, plus 1 live cold-start MCP build+preview+export workload and live Workbench/Chrome/security gauntlets — never triggers an 840-frame film re-render inside pytest).

### 7.3 Exact `pytest` CLI Invocation Commands

```bash
# 1. Pure collection & strict marker verification (works in any Python 3.12+ env)
pytest --strict-markers --collect-only -q tests/e2e

# 2. Bytecode syntax check across the entire E2E package
python3 -m py_compile tests/e2e/*.py

# 3. Sequential Tier Execution (M6 Phase 1 Gate Order; prefer `uv run pytest` once .venv exists)
pytest --strict-markers -m tier1 -v tests/e2e
pytest --strict-markers -m tier2 -v tests/e2e
pytest --strict-markers -m tier3 -v tests/e2e
pytest --strict-markers -m tier4 -v tests/e2e

# 4. Per-module targeted execution
pytest --strict-markers -v tests/e2e/test_tier1_runtime_bridge_mcp.py
pytest --strict-markers -v tests/e2e/test_tier2_workbench_web.py

# 5. Per-feature targeted debugging (e.g., F06 Security Guardrails or F16 Neon)
pytest --strict-markers -k "_f06_" -v tests/e2e
pytest --strict-markers -k "_f16_" -v tests/e2e

# 6. Full Tiers 1-4 Suite
pytest --strict-markers -m "tier1 or tier2 or tier3 or tier4" -v tests/e2e
```
