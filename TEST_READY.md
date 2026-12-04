# E2E Testing Track Ready Sign-Off (`TEST_READY.md`)

**Project**: `neon-blender-mcp-lab` (`Gemini Elements 3D: Gemini 4 Neon` — Blender MCP Lab Bench)  
**Original Request**: `完全复现这个： Blender MCP 实验台：https://www.youtube.com/watch?v=xW3OcKd1G5E`  
**Status**: **READY FOR M6 PHASE 1 SEQUENTIAL E2E EXECUTION (TIERS 1 -> 2 -> 3 -> 4)**  
**Published UTC**: `2026-12-03T19:55:00Z`  
**Specification**: [`TEST_INFRA.md`](TEST_INFRA.md)  
**Whole-Track Gate Verdict**: **5 / 5 UNANIMOUS PASS** (`Auditor = CLEAN`, `Primary Reviewer = APPROVE`, `Secondary Reviewer = APPROVE`, `Challenger 1 = PASS`, `Challenger 2 = PASS`)

---

## 1. Executive Summary & Tier Breakdown (Exact 290 Opaque-Box E2E Tests)

The specification-driven, strictly opaque-box End-to-End (E2E) test suite under `tests/e2e/` is complete, locked, and verified across all **18 E2E track files** (`TEST_INFRA.md` + 3 harness modules + 14 test modules) totaling **290 tests** (`2,339` assertions inside `def test_*`, `2,419` direct module assertions) covering **100% of functional and infrastructure features `F01–F21`** across Tiers 1–4.

| Tier | Marker | Modules | Files | Exact Tests | Direct Asserts (In-Test / Total) | Scope |
|---|---|---:|---|---:|---:|---|
| **Tier 1** | `@pytest.mark.tier1` | 5 (`1A–1E`) | `test_tier1_*.py` | **124** | `825` / `847` | Isolated happy-path feature coverage (`F01–F21`, 5–6 tests/feature) |
| **Tier 2** | `@pytest.mark.tier2` | 5 (`2A–2E`) | `test_tier2_*.py` | **120** | `691` / `704` | Boundary, edge, negative & security coverage (`F01–F21`, 5–6 tests/feature) |
| **Tier 3** | `@pytest.mark.tier3` | 2 (`3A–3B`) | `test_tier3_*.py` | **32** | `464` / `494` | Pairwise cross-feature integration combinations (`21/21` `F01–F21`) |
| **Tier 4** | `@pytest.mark.tier4` | 2 (`4A–4B`) | `test_tier4_*.py` | **14** | `359` / `374` | Full real-world end-to-end acceptance workloads (`21/21` `F01–F21`) |
| **Total** | **`tier1..tier4`** | **14** | **`tests/e2e/` (17 `.py`) + `TEST_INFRA.md`** | **290** | **`2,339` / `2,419`** | **100% of `F01–F21` (`0` unassigned; `F22` = M6 meta-feature)** |

---

## 2. Complete Feature Traceability Matrix (`F01–F21`, 100% Coverage Across All 4 Tiers)

| Feature | Title | Milestone | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---:|---:|---:|---:|---:|
| **F01** | Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap | M1 | 6 | 6 | 1 | 3 |
| **F02** | Dual-Mode Blender 5.2 Bridge Extension (`\0` TCP) | M1 | 6 | 6 | 4 | 7 |
| **F03** | Ephemeral Headless CLI Subprocess Fallback | M1 | 6 | 6 | 1 | 2 |
| **F04** | MCP Server Dual Transport (`stdio` + Streamable HTTP) | M1 | 6 | 6 | 4 | 6 |
| **F05** | MCP Tools, Resources, Prompts & Live `bpy` Introspection | M1 | 6 | 6 | 10 | 5 |
| **F06** | Security Guardrails (AST Safe Mode & Path Jail) | M1 | 6 | 6 | 4 | 1 |
| **F07** | Dark Lab Benchtop, Architecture & Bokeh Glassware | M2 | 6 | 5 | 1 | 4 |
| **F08** | 4-Station Symmetrical Grid & Rear Brass `GAS` Valves + Hoses | M2 | 6 | 5 | 3 | 4 |
| **F09** | Hero Tirrill Bunsen Burners (`H-4000 / TIRRILL USA`) | M2 | 6 | 6 | 2 | 4 |
| **F10** | Plücker/Geissler Glass Discharge Tubes & Brass HV Sockets | M2 | 6 | 5 | 3 | 4 |
| **F11** | Dual Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV PSUs | M2 | 6 | 6 | 4 | 4 |
| **F12** | Hand-Torn Crinkled Crepe Masking Tape Bench Labels | M2 | 6 | 5 | 1 | 4 |
| **F13** | Argon (`Ar`) Breakdown Arcs & Striated Blue-Violet Plasma VFX | M3 | 5 | 5 | 4 | 4 |
| **F14** | Carbon (`CH₄`) Ignition Latency, C₂ Swan Cone & Soot Flame VFX | M3 | 6 | 6 | 2 | 4 |
| **F15** | Hydrogen (`H₂`) Starting Vortex Ring & Pale Blue Flame VFX | M3 | 5 | 6 | 2 | 4 |
| **F16** | Neon (`Ne`) Unlit Glass → Breakdown Arc → Fiery Crimson Plasma | M3 | 6 | 6 | 5 | 4 |
| **F17** | 20-Shot Choreography (`S01–S20`), Actuation & `Gemini 4 Neon` Card | M3 | 6 | 5 | 7 | 3 |
| **F18** | Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.x CPU Compositor & Exports | M3 | 6 | 6 | 14 | 9 |
| **F19** | 48 kHz Stereo Physics-Synced Soundscape & MCP Film Driver | M3 | 6 | 6 | 4 | 4 |
| **F20** | Web Workbench Backend & Single-Flight Blender Supervisor | M4 | 6 | 6 | 14 | 5 |
| **F21** | Interactive 3D Web Workbench UI & Documentation | M5 | 6 | 6 | 5 | 2 |
| **Totals** | **21 / 21 Functional & Infrastructure Features (`0` Unassigned)** | **M1–M5** | **124** | **120** | **32** | **14** |

> **F22 Note**: `PROJECT.md` Feature **F22** (*End-to-End Integration, E2E Tiers 1–4 Pass & Tier 5 Adversarial Hardening*, Milestone M6) executes this Tiers 1–4 suite sequentially in M6 Phase 1 (requiring 100% pass, 0 skips) and then adds Challenger-led Tier 5 adversarial hardening in M6 Phase 2.

---

## 3. Exact `pytest` CLI Invocation Commands (M6 Phase 1 Gate Order)

```bash
# 1. Static bytecode syntax check (all 17 Python files in tests/e2e/)
python3 -m py_compile tests/e2e/*.py

# 2. Strict collection & marker verification (0 warnings, exact 290 tests)
.venv/bin/pytest --strict-markers --collect-only -W error -q tests/e2e

# 3. Pure-stdlib isolated collection check (verifies zero third-party/SUT top-level imports)
/opt/pipx/bin/pytest --strict-markers --collect-only -q tests/e2e

# 4. Sequential M6 Phase 1 Execution Order (Tiers 1 -> 2 -> 3 -> 4; zero-defect pass required at each tier)
.venv/bin/pytest --strict-markers -W error -m tier1 -v tests/e2e
.venv/bin/pytest --strict-markers -W error -m tier2 -v tests/e2e
.venv/bin/pytest --strict-markers -W error -m tier3 -v tests/e2e
.venv/bin/pytest --strict-markers -W error -m tier4 -v tests/e2e

# 5. Full Tiers 1–4 Suite (all 290 tests)
.venv/bin/pytest --strict-markers -W error -m "tier1 or tier2 or tier3 or tier4" -v tests/e2e

# 6. Targeted M1-only smoke subset (already verified 79/79 LIVE PASS against locked M1)
.venv/bin/pytest --strict-markers -W error -v \
  tests/e2e/test_tier1_runtime_bridge_mcp.py \
  tests/e2e/test_tier2_runtime_bridge_mcp.py \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f02_f04_stdio_mcp_drives_live_tcp_daemon_scene_build \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f02_f04_streamable_http_mcp_drives_live_tcp_daemon \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f02_f06_hmac_auth_bridge_combined_with_ast_safe_mode \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f03_f18_cli_fallback_exports_blend_and_renders_cycles_still \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f05_f06_resources_reflect_live_mcp_mutations_and_exports \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f05_f18_create_object_set_material_and_render_preview_roundtrip \
  tests/e2e/test_tier3_protocol_scene_vfx.py::test_t3_f06_f18_path_jail_and_safe_mode_enforced_identically_over_stdio_and_http

# 7. Per-feature debugging (e.g., F06 Security Guardrails or F16 Neon)
.venv/bin/pytest --strict-markers -k "_f06_" -v tests/e2e
.venv/bin/pytest --strict-markers -k "_f16_" -v tests/e2e
```

---

## 4. Locked 18-File SHA-256 Manifest

All 18 E2E track deliverables were independently SHA-256 verified bit-for-bit across all 5 Whole-Track Stage C Iteration 2 verifiers (both pre- and post-execution):

| # | Track | File | Tests | Locked SHA-256 |
|---:|---|---|---:|---|
| 1 | E2E-1 | `TEST_INFRA.md` | spec | `47397cfe4395ea7e2c5d8e5c73a9d4184ec7a976e4b29f45d79971aa3be11426` |
| 2 | E2E-1 | `tests/e2e/__init__.py` | pkg | `b8a3c3af6305d9a36991b62c7bde69d0bc0e7887a4cb60676766c79152080485` |
| 3 | E2E-1 | `tests/e2e/conftest.py` | 25 fixtures | `11ca344550a13dd91ee3199050aa7471cea27a38594a0671398571b6543bf55a` |
| 4 | E2E-1 | `tests/e2e/helpers.py` | harness | `c692be9bc0412d869a6985596fe79b7bb4234ff33c2724ebd85a4620f04d19bd` |
| 5 | E2E-2 | `tests/e2e/test_tier1_runtime_bridge_mcp.py` | 36 | `35d57e9c7dd5808c88bad2d76a62961a3a8b57938f8991a3b8eaf518496baf79` |
| 6 | E2E-2 | `tests/e2e/test_tier1_scene_props.py` | 36 | `5c2d9197eacaef19978b12f9991693823f6a32726075cc878bd29eb7a9e9c6b4` |
| 7 | E2E-2 | `tests/e2e/test_tier1_vfx_animation.py` | 28 | `bc3b79469ee6deaad3da5131ecd7d8fe7f38a143bd203f09bf85921351cdfa67` |
| 8 | E2E-2 | `tests/e2e/test_tier1_render_audio_film.py` | 12 | `1c2fa20a32e4f66d1798ab0ef0703dee99af20c72e01fb32f661e7f353e1cbd3` |
| 9 | E2E-2 | `tests/e2e/test_tier1_workbench_web.py` | 12 | `3aa5975a2606109ee9e7ed9e7dc67dc3e8f0e45fdf3aa52eda97c0454c51d4a1` |
| 10 | E2E-3 | `tests/e2e/test_tier2_runtime_bridge_mcp.py` | 36 | `5b64a9ab7638b1fea42d4940f5450b05bb09b9d71bc6b0e9e470f1e8b53f9b96` |
| 11 | E2E-3 | `tests/e2e/test_tier2_scene_props.py` | 32 | `cdedfbbd9b4b0c80988301c466f5e715ad8cea04c582625eb12b589dabad5702` |
| 12 | E2E-3 | `tests/e2e/test_tier2_vfx_animation.py` | 28 | `355a102e9d9c25ba95bb7e51c8faebbdd79ce5eee96c216c48482ba4bc109633` |
| 13 | E2E-3 | `tests/e2e/test_tier2_render_audio_film.py` | 12 | `e3aa3c8098f2c382e907413f5c99028f61460e2adc4cfc8d5c3395d46adf79c1` |
| 14 | E2E-3 | `tests/e2e/test_tier2_workbench_web.py` | 12 | `2805eed4dc821ee9c90b6fcc13624838a5327365656a23a3c7f021597247e0b9` |
| 15 | E2E-4 | `tests/e2e/test_tier3_protocol_scene_vfx.py` | 16 | `0d8fd87b5278f41633c8e1c6a4cdb3c66f175eb518fe8aec0ce2521e9dddec67` |
| 16 | E2E-4 | `tests/e2e/test_tier3_render_workbench_e2e.py` | 16 | `4c45f425f39a0d0b872ff470114f7deb8039f3ecd56199a301433644bd74ee07` |
| 17 | E2E-4 | `tests/e2e/test_tier4_film_reproduction.py` | 7 | `4dfd4d257a6558c109dfe23085a96fa47cb1b971e04efdcbc0da01a289eac515` |
| 18 | E2E-4 | `tests/e2e/test_tier4_workbench_security.py` | 7 | `ecdd320a8fd12d2db724d901a931cbff794367f40914a879fe5853ae8b89abd5` |

---

## 5. Whole-Track 5-Way Verification Gate Sign-Off Summary (Stage C Iteration 2)

| Verifier Role | Agent Folder | Verdict | Key Independently Verified Evidence |
|---|---|---|---|
| **Forensic Integrity Auditor** (*INTERMEDIATE TRACK AUDIT*) | `.agents/teamwork/e2e_whole_r6_iter2_auditor_1/handoff.md` | **`CLEAN`** | `18/18` E2E & `24/24` M1 SHA-256 exact pre&post; `0` SUT imports, `0` skips/xfails/mocks/tautologies, `0` stray root EXRs/media, `0` `_e2e_tmp_*`; `2,339` in-test / `2,419` total asserts; `118/118` positive Safe Mode PASS + `36/36` negative blocked; `39/39` `helpers.py` + `10/10` real Cycles 5.2.5 LTS EXR + `5/5` escaping-symlink broken-SUT rejection proofs |
| **Primary Reviewer** (*Sole Live M1 Pytest Owner*) | `.agents/teamwork/e2e_whole_r6_iter2_rev_1/handoff.md` | **`APPROVE`** | `18/18` SHA-256 pre&post; `py_compile` `rc=0`; `290/290` `.venv -W error` (`0` warnings) & `/opt/pipx/bin/pytest`; **`79 / 79` LIVE M1 E2E PASSED** (`36/36` Tier 1 + `36/36` Tier 2 + `7/7` M1-only Tier 3, `0` warnings, `0` `_e2e_tmp_*`) |
| **Secondary Reviewer** (*Roster, Traceability & Contract Audit*) | `.agents/teamwork/e2e_whole_r6_iter2_rev_2/handoff.md` | **`APPROVE`** | `18/18` SHA-256 pre&post; `14/14` modules exact name & declaration order vs `TEST_INFRA.md`; `21/21` `F01–F21` across all 4 tiers; `642/642` fixture params; `1,470` `inspect.signature.bind` calls (`0` errors); `13/13` live MCP tool / `5/5` resource / `3/3` prompt parity; `0` unintentional drift |
| **Challenger 1** (*Whole-Suite Safe Mode, `WeakSandboxForLLM` & MCP Parity*) | `.agents/teamwork/e2e_whole_r6_iter2_chal_1/handoff.md` | **`PASS`** | `166/166` AST call sites audited; `158/158` positive MCP snippets (`117/117` unique) PASS static & live `BLENDER_MCP_SAFE_MODE=1` + `WeakSandboxForLLM(strict_json=True)` (`0` false positives; max `12,386/20,000` nodes, `18/24` depth); `122/122` (`26/26` unique) negative AST vectors + `13` TCP & `2` MCP `WeakSandbox` attacks blocked; `5/5` symlink-planting tests clean; `6/6` Tier 2A F06 live PASS |
| **Challenger 2** (*Harness Isolation, Artifact Safety & EXR Roundtrip*) | `.agents/teamwork/e2e_whole_r6_iter2_chal_2/handoff.md` | **`PASS`** | Strict `sys.meta_path` isolated stdlib-only `290/290` collection; `TempArtifactManager` & `find_hero_render` safety; `RingBufferDrain` + `killpg` (`0` orphan PIDs); `StaticProxyServer` + RFC 6455 `WebSocketClient`; live `--disable-autoexec`, HMAC TCP daemon, MCP `stdio`/HTTP (`Origin` `403`, JSON & SSE), Plan A-Host Cycles EXR roundtrip (`0` daemon mutation, `0` leftovers), binary/spectral/audio parity, and `TEST_INFRA.md §6` anti-brittleness audit |

---

## 6. Key Integration & Anti-Brittleness Notes for M2–M6

1. **Zero Opaque-Box Violations & Zero SUT Mocks**: Every test in `tests/e2e/` exercises real executables, real TCP/MCP/HTTP/WS protocols, real Blender 5.2.5 LTS Cycles CPU (`--disable-autoexec`), real `ffmpeg`/`ffprobe`, and real headless Chrome SwiftShader WebGL. Missing artifacts or unimplemented endpoints fail explicitly via `pytest.fail` / assertions — never `pytest.skip`.
2. **Real Cycles CPU 32-bit EXR VFX Oracle (`tests/e2e/test_tier1_vfx_animation.py`)**: VFX shader evaluation uses real Blender 5.2.5 LTS Cycles CPU 32-bit float `OPEN_EXR` renders on jailed temporary `.blend` snapshots (`export_scene("blend")` -> `run_blender_background(..., ["--disable-autoexec", ...])`), guaranteeing 100% Blender 5.2.5 LTS Cycles C++ SVM parity with zero mutation of the live daemon and full compliance with `BLENDER_MCP_SAFE_MODE=1`.
3. **M3 Boundary Contract Reminder**: Per `spec_miner_survey_3 §5.3` and `TEST_INFRA.md §3.2`, `configure_element_station.intensity` is specified on `[0.0, 3.0]` (M1 `mcp_server/server.py` applies a looser pre-bridge sanity cap `<= 5.0`); M3 `scene_builder/assemble.py` should enforce `[0.0, 3.0]` (rejecting or clamping values `> 3.0` as appropriate) so Tier 2 VFX boundary tests pass cleanly in M6 Phase 1.
4. **Canonical Artifact Safety**: All temporary E2E test outputs use `_e2e_tmp_<uuid8>_*` via `temp_artifact_name` and never modify or delete canonical deliverables (`artifacts/neon_elements_lab.blend`, `artifacts/neon_elements_lab.glb`, `artifacts/gemini_elements_3d_reproduction.mp4`, `artifacts/renders/*.png`).
