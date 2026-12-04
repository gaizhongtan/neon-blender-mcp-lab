"""Tier 3 Module 3B: Cross-feature pairwise E2E tests for Renders, Exports & Web Workbench.

STRICT OPAQUE-BOX INVARIANTS:
- Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
- Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
- Zero third-party top-level imports (`PIL`, `numpy`, `playwright` imported lazily only at runtime).
- Zero mocks/stubs/monkeypatches and ZERO vacuous test skips or expected-failure markers.
- All 16 tests carry `@pytest.mark.tier3` and trace `TEST_INFRA.md` §3.3 Module 3B verbatim.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import math
import re
import time
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AST_BYPASS_VECTORS,
    CANONICAL_COLLECTIONS,
    FILM_FPS,
    FILM_FRAME_COUNT,
    MCP_TOOL_NAMES,
    SIGNATURE_HERO_SHOTS,
    STATION_ORDER,
    STORYBOARD_SHOTS,
    BlenderTcpClient,
    CanonicalArtifacts,
    ProtocolError,
    TempArtifactManager,
    WebPreviewHandle,
    WorkbenchClient,
    check_s19_wide_hero,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    frame_mad,
    inspect_blend_file,
    is_mcp_error_result,
    parse_glb,
    parse_png_header,
    probe_media_container,
    resolve_chrome_bin,
    run_blender_background,
    run_chrome_ui_probe,
    sha256_bytes,
    sha256_file,
    verify_blend_magic,
)


THREEJS_STANDARD_EXTENSIONS: frozenset[str] = frozenset(
    {
        "KHR_materials_emissive_strength",
        "KHR_materials_transmission",
        "KHR_materials_ior",
        "KHR_materials_volume",
        "KHR_materials_specular",
        "KHR_materials_clearcoat",
        "KHR_materials_unlit",
        "KHR_materials_sheen",
        "KHR_materials_anisotropy",
        "KHR_materials_iridescence",
        "KHR_texture_transform",
        "KHR_lights_punctual",
        "KHR_mesh_quantization",
    }
)


# =============================================================================
# Module-Private Opaque-Box Utilities (100% Pure Stdlib Top-Level)
# =============================================================================


def _normalize_url_path(url: str) -> str:
    """Normalize a relative or loopback URL into a `/path(?query)` target for WorkbenchClient."""
    assert isinstance(url, str) and url.strip(), f"Expected non-empty URL string, got {url!r}"
    parts = urllib.parse.urlsplit(url.strip())
    if parts.netloc:
        assert parts.hostname in ("127.0.0.1", "localhost", "::1"), (
            f"Refusing non-loopback artifact URL returned by workbench: {url!r}"
        )
    path = parts.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    return f"{path}?{parts.query}" if parts.query else path


def _extract_station_enabled(data: Mapping[str, Any], element: str) -> bool | None:
    """Extract boolean enabled state for a station from `/api/scene` or `PATCH` payloads."""
    stations = data.get("stations")
    entry: Any = None
    if isinstance(stations, Mapping) and element in stations:
        entry = stations[element]
    elif element in data:
        entry = data[element]
    elif isinstance(data.get("station"), Mapping):
        entry = data["station"]
    elif "enabled" in data or "active" in data or "lit" in data:
        entry = data

    if isinstance(entry, bool):
        return entry
    if isinstance(entry, Mapping):
        for key in ("enabled", "active", "lit"):
            if isinstance(entry.get(key), bool):
                return bool(entry[key])
    return None


def _extract_list(payload: Any, candidate_keys: tuple[str, ...]) -> list[Any]:
    """Extract a list whether an API returns a raw JSON array or a keyed wrapper dict."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in candidate_keys:
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def _is_idle_job(active_job: Any) -> bool:
    """Accept canonical idle representations for `/api/health`'s `active_job` field."""
    if active_job is None or active_job == "" or active_job is False:
        return True
    if isinstance(active_job, str) and active_job.strip().lower() in ("idle", "none"):
        return True
    if isinstance(active_job, Mapping) and not active_job:
        return True
    return False


def _ensure_workbench_scene_built(
    workbench_client: WorkbenchClient,
    *,
    preset: str = "full_lit",
    export_glb: bool = False,
) -> dict[str, Any]:
    """Build the requested lab preset through `POST /api/scene/build` and assert HTTP 200/201."""
    resp = workbench_client.post(
        "/api/scene/build",
        json_body={"preset": preset, "export_glb": bool(export_glb)},
        timeout=180.0,
    )
    assert resp.status in (200, 201), (
        f"POST /api/scene/build(preset={preset!r}) failed: status={resp.status}, "
        f"body={resp.text[:1024]!r}"
    )
    data = resp.json()
    assert isinstance(data, dict), f"Expected JSON object from /api/scene/build, got {data!r}"
    return data


def _require_canonical(fn: Callable[[], Path], label: str) -> Path:
    """Resolve a canonical artifact or fail loudly via `pytest.fail` (never skip)."""
    try:
        return fn()
    except FileNotFoundError as exc:
        pytest.fail(f"{label} missing: {exc}", pytrace=False)


def _build_plasma_state_probe_code(obj_name: str) -> str:
    """Build an AST-safe Blender Python snippet evaluating live plasma emission (including linked striation math graphs)."""
    obj_lit = json.dumps(obj_name)
    return f"""
import bpy

def _eval_scalar_socket(sock, depth):
    if depth >= 8:
        return None, True
    try:
        if not sock.is_linked:
            return float(sock.default_value), False
    except (AttributeError, TypeError, ValueError):
        return 0.0, False
    try:
        if not sock.links:
            return float(sock.default_value), False
        src = sock.links[0].from_node
        bid = src.bl_idname
        if bid == "ShaderNodeValue":
            return float(src.outputs[0].default_value), True
        if bid == "ShaderNodeMath":
            op = src.operation
            v0, _ = _eval_scalar_socket(src.inputs[0], depth + 1)
            v1, _ = _eval_scalar_socket(src.inputs[1], depth + 1)
            if op == "MULTIPLY":
                if (v0 is not None and abs(v0) <= 1e-6) or (v1 is not None and abs(v1) <= 1e-6):
                    return 0.0, True
                if v0 is not None and v1 is not None:
                    return float(v0 * v1), True
            elif op == "ADD":
                if v0 is not None and v1 is not None:
                    return float(v0 + v1), True
            elif op == "MULTIPLY_ADD":
                v2, _ = _eval_scalar_socket(src.inputs[2], depth + 1)
                if (v0 is not None and abs(v0) <= 1e-6) or (v1 is not None and abs(v1) <= 1e-6):
                    prod = 0.0
                elif v0 is not None and v1 is not None:
                    prod = float(v0 * v1)
                else:
                    prod = None
                if prod is not None and v2 is not None:
                    return float(prod + v2), True
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    return None, True

obj = bpy.data.objects.get({obj_lit})
if obj is None:
    result = {{
        "exists": False,
        "hide_render": True,
        "max_emission": 0.0,
        "effective_emission": 0.0,
        "emission_linked": False,
        "emission_linked_zero": False,
        "scale_max": 0.0,
    }}
else:
    max_em = 0.0
    eff_em = 0.0
    em_linked = False
    linked_zero_count = 0
    linked_active_count = 0
    if obj.type == "MESH" and obj.data is not None:
        for mat in obj.data.materials:
            if mat and mat.use_nodes and mat.node_tree:
                for n in mat.node_tree.nodes:
                    sock = None
                    if n.bl_idname == "ShaderNodeEmission" and "Strength" in n.inputs:
                        sock = n.inputs["Strength"]
                    elif n.bl_idname in ("ShaderNodeBsdfPrincipled", "ShaderNodeVolumePrincipled") and "Emission Strength" in n.inputs:
                        sock = n.inputs["Emission Strength"]
                    if sock is None:
                        continue
                    val, linked = _eval_scalar_socket(sock, 0)
                    raw_val = float(sock.default_value)
                    if linked:
                        em_linked = True
                        if val is not None:
                            fval = float(val)
                            eff_em = max(eff_em, fval)
                            max_em = max(max_em, fval)
                            if fval <= 0.05:
                                linked_zero_count += 1
                            else:
                                linked_active_count += 1
                        else:
                            linked_active_count += 1
                            max_em = max(max_em, raw_val)
                    else:
                        max_em = max(max_em, raw_val)
                        eff_em = max(eff_em, raw_val)
    em_linked_zero = bool(
        em_linked and linked_zero_count > 0 and linked_active_count == 0 and eff_em <= 0.05
    )
    result = {{
        "exists": True,
        "hide_render": bool(obj.hide_render),
        "max_emission": float(max_em),
        "effective_emission": float(eff_em),
        "emission_linked": bool(em_linked),
        "emission_linked_zero": em_linked_zero,
        "scale_max": float(max(abs(s) for s in obj.scale)),
    }}
"""


def _inspect_live_plasma_state(
    blender_client: BlenderTcpClient, obj_name: str
) -> dict[str, Any]:
    """Inspect a live plasma/flame object directly on the Blender NUL-TCP bridge."""
    code = _build_plasma_state_probe_code(obj_name)
    resp = blender_client.execute(code, strict_json=True, timeout=30.0)
    assert resp.get("status") == "ok", f"Live Blender probe failed for {obj_name!r}: {resp!r}"
    return dict(resp["result"])


def _is_plasma_off(st: Mapping[str, Any]) -> bool:
    """Return True if a plasma datablock is disabled via hide_render, zero scale, or zero (unlinked or linked) emission."""
    if not st.get("exists"):
        return True
    if st.get("hide_render"):
        return True
    if float(st.get("scale_max", 1.0)) < 1e-4:
        return True
    if st.get("emission_linked_zero") is True:
        return True
    if not st.get("emission_linked") and float(st.get("max_emission", 0.0)) <= 0.05:
        return True
    return False


def _is_plasma_on(st: Mapping[str, Any]) -> bool:
    """Return True if a plasma datablock exists, is renderable, non-degenerate, and active."""
    return (
        bool(st.get("exists"))
        and not bool(st.get("hide_render"))
        and float(st.get("scale_max", 0.0)) >= 1e-4
        and not _is_plasma_off(st)
    )


_LIVE_CAMERA_PROBE_CODE = """
import bpy
bpy.context.view_layer.update()
cam = bpy.context.scene.camera
if cam is None:
    result = {"exists": False}
else:
    result = {
        "exists": True,
        "name": cam.name,
        "location": [float(v) for v in cam.matrix_world.translation],
        "lens_mm": float(cam.data.lens) if cam.data else None,
    }
"""


def _inspect_live_camera(blender_client: BlenderTcpClient) -> dict[str, Any]:
    """Read live active camera name, world location, and focal length from Blender daemon."""
    resp = blender_client.execute(_LIVE_CAMERA_PROBE_CODE, strict_json=True, timeout=30.0)
    assert resp.get("status") == "ok", f"Live Blender camera probe failed: {resp!r}"
    return dict(resp["result"])


def _exec_safe_bpy_mcp(mcp: Any, code: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """Execute AST-safe Blender Python introspection via mounted MCP `execute_blender_code`."""
    res = mcp.call_tool(
        "execute_blender_code",
        {"code": code, "timeout_sec": timeout},
        timeout=timeout + 15.0,
    )
    assert not is_mcp_error_result(res), (
        f"MCP execute_blender_code failed: {extract_mcp_tool_text(res) or res!r}"
    )
    payload = extract_mcp_tool_json(res)
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    assert isinstance(payload, dict), f"Unexpected execute_blender_code payload: {payload!r}"
    return payload


def _render_via_workbench(
    workbench_client: WorkbenchClient,
    payload: dict[str, Any],
    *,
    timeout: float = 180.0,
) -> tuple[dict[str, Any], bytes, Any]:
    """Call `POST /api/render`, download `image_url`, verify PNG & SHA-256, and decode RGB."""
    resp = workbench_client.post("/api/render", json_body=payload, timeout=timeout)
    assert resp.status == 200, (
        f"POST /api/render({payload!r}) failed: status={resp.status}, body={resp.text[:1024]!r}"
    )
    rdata = resp.json()
    assert isinstance(rdata, dict), f"Expected dict from /api/render, got {rdata!r}"
    img_url = rdata.get("image_url")
    assert isinstance(img_url, str) and img_url.strip(), f"Missing image_url in {rdata!r}"
    img_resp = workbench_client.get(_normalize_url_path(img_url), timeout=30.0)
    assert img_resp.status == 200, (
        f"GET {img_url!r} failed: status={img_resp.status}, body={img_resp.body[:256]!r}"
    )
    png = parse_png_header(img_resp.body)
    assert png["valid"] is True
    if "width" in payload:
        assert png["width"] == int(payload["width"])
    if "height" in payload:
        assert png["height"] == int(payload["height"])
    if isinstance(rdata.get("sha256"), str) and rdata["sha256"]:
        assert sha256_bytes(img_resp.body) == rdata["sha256"].lower()
    return rdata, img_resp.body, decode_image_rgb(img_resp.body)


def _probe_station_toggle_in_browser(
    url: str,
    element: str = "neon",
    *,
    timeout_ms: int = 30000,
) -> dict[str, Any]:
    """Launch headless Chrome via lazy Playwright, locate the station toggle, click it, and capture PATCH + UI delta."""
    chrome_bin = resolve_chrome_bin()
    if chrome_bin is None:
        raise RuntimeError(
            "Headless browser binary (google-chrome/chromium) not found in PATH or CHROME_BIN"
        )
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "playwright is required for interactive headless Chrome UI probes"
        ) from exc

    console_errors: list[str] = []
    page_errors: list[str] = []
    launch_args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--no-sandbox",
        "--disable-dev-shm-usage",
    ]
    el_lower = element.lower()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=str(chrome_bin),
            headless=True,
            args=launch_args,
        )
        try:
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.set_default_timeout(timeout_ms)
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(2500)

            # Discover and tag the exact station toggle control using 4 prioritized tiers,
            # strictly skipping camera/closeup/preset/view/shot/render/play controls and
            # handling CSS-hidden / Tailwind sr-only checkbox switches inside visible <label>s.
            toggle_discovery_js = """([elLower, tagDom]) => {
                const excludeRe = /\\b(camera|closeup|close-up|preset|view|render|shot|play|jump|hero|triptych|overhead|export|download|copy|inspect)\\b/i;
                const camContainerRe = /\\b(camera|cameras|preset|presets|shot|shots|viewpoint|viewpoints)\\b/i;
                const stationContainerRe = /\\b(station|stations|element|elements|control|controls|toggle|power)\\b/i;
                const toggleTextRe = /\\b(on|off|enabled|disabled|active|inactive|lit|unlit|ignite|extinguish|toggle|power|neon|argon|carbon|hydrogen)\\b/i;
                const otherElems = ['argon', 'carbon', 'hydrogen', 'neon'].filter(x => x !== elLower);

                const isVisible = (el) => {
                    if (!el) return false;
                    const st = window.getComputedStyle(el);
                    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 0 && r.height > 0;
                };

                const isHiddenOrTinyCheckbox = (cb) => {
                    if (!cb) return true;
                    const st = window.getComputedStyle(cb);
                    if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) === 0) return true;
                    const r = cb.getBoundingClientRect();
                    if (r.width <= 2 || r.height <= 2) return true;
                    if (st.clip && st.clip !== 'auto' && /rect\\(0(px)?,\\s*0(px)?,\\s*0(px)?,\\s*0(px)?\\)/.test(st.clip)) return true;
                    return false;
                };

                const resolveCheckboxTarget = (cb) => {
                    if (!cb) return null;
                    if (!isHiddenOrTinyCheckbox(cb)) return cb;
                    const encLabel = cb.closest('label');
                    if (encLabel && isVisible(encLabel)) return encLabel;
                    if (cb.id) {
                        for (const l of document.querySelectorAll('label')) {
                            if (l.htmlFor === cb.id && isVisible(l)) return l;
                        }
                    }
                    return null;
                };

                const labelOf = (el) => (
                    (el.getAttribute('aria-label') || '') + ' ' +
                    (el.getAttribute('title') || '') + ' ' +
                    (el.getAttribute('data-testid') || '') + ' ' +
                    (el.innerText || el.textContent || '')
                ).trim();

                const isInCameraContainer = (el) => {
                    let anc = el ? el.parentElement : null;
                    let depth = 0;
                    while (anc && depth < 5) {
                        if (anc.matches('nav, section, div, fieldset, header')) {
                            let meta = (
                                (anc.getAttribute('aria-label') || '') + ' ' +
                                (anc.getAttribute('data-testid') || '') + ' ' +
                                (anc.getAttribute('id') || '')
                            ).trim();
                            for (const child of anc.children) {
                                if (child.matches('h1, h2, h3, h4, h5, h6, legend, header')) {
                                    meta += ' ' + (child.innerText || child.textContent || '');
                                }
                            }
                            if (camContainerRe.test(meta) && !stationContainerRe.test(meta)) {
                                return true;
                            }
                            if (stationContainerRe.test(meta)) {
                                return false;
                            }
                        }
                        anc = anc.parentElement;
                        depth += 1;
                    }
                    return false;
                };

                const pickInnerToggle = (container) => {
                    if (!container) return null;
                    if (container.matches('input[type="checkbox"]')) {
                        return resolveCheckboxTarget(container);
                    }
                    if (container.matches('[role="switch"]')) {
                        return isVisible(container) ? container : null;
                    }
                    if (container.matches('label') && isVisible(container)) {
                        const lcb = container.querySelector('input[type="checkbox"]');
                        if (lcb) return resolveCheckboxTarget(lcb) || container;
                        const lsw = container.querySelector('[role="switch"]');
                        if (lsw && isVisible(lsw)) return lsw;
                    }
                    const cb = container.querySelector('input[type="checkbox"]');
                    if (cb) {
                        const cbTarget = resolveCheckboxTarget(cb);
                        if (cbTarget) return cbTarget;
                    }
                    const sw = container.querySelector('[role="switch"]');
                    if (sw && isVisible(sw)) return sw;
                    const btns = Array.from(container.querySelectorAll('button')).filter(
                        b => isVisible(b) && !isInCameraContainer(b)
                    );
                    for (const b of btns) {
                        const txt = labelOf(b);
                        if (!excludeRe.test(txt) && toggleTextRe.test(txt)) return b;
                    }
                    for (const b of btns) {
                        if (!excludeRe.test(labelOf(b))) return b;
                    }
                    if (
                        container.matches('button') &&
                        isVisible(container) &&
                        !excludeRe.test(labelOf(container)) &&
                        !isInCameraContainer(container)
                    ) {
                        return container;
                    }
                    return null;
                };

                const readState = (ctrl, card) => {
                    if (!ctrl) return null;
                    let innerCb = null;
                    if (ctrl.tagName === 'LABEL') {
                        innerCb = ctrl.querySelector('input[type="checkbox"]');
                        if (!innerCb && ctrl.htmlFor) {
                            const byId = document.getElementById(ctrl.htmlFor);
                            if (byId && byId.matches('input[type="checkbox"]')) innerCb = byId;
                        }
                    }
                    const checkedVal = innerCb && typeof innerCb.checked === 'boolean'
                        ? innerCb.checked
                        : (typeof ctrl.checked === 'boolean' ? ctrl.checked : null);
                    const ariaChecked = ctrl.getAttribute('aria-checked') !== null
                        ? ctrl.getAttribute('aria-checked')
                        : (innerCb ? innerCb.getAttribute('aria-checked') : null);
                    return {
                        tag: ctrl.tagName,
                        type: innerCb ? 'checkbox-label' : (ctrl.getAttribute('type') || ''),
                        text: (ctrl.innerText || ctrl.textContent || '').trim(),
                        ariaChecked,
                        ariaPressed: ctrl.getAttribute('aria-pressed'),
                        checked: checkedVal,
                        className: typeof ctrl.className === 'string' ? ctrl.className : '',
                        cardText: card ? (card.innerText || '').trim().slice(0, 400) : '',
                    };
                };

                // When not tagging (post-click), prefer the tagged control if still mounted.
                if (!tagDom) {
                    const taggedCtrl = document.querySelector('[data-e2e-target-toggle="1"]');
                    const taggedCard = document.querySelector('[data-e2e-target-card="1"]');
                    if (taggedCtrl) {
                        return {found: true, remounted: false, state: readState(taggedCtrl, taggedCard)};
                    }
                }

                let chosen = null;
                let chosenCard = null;
                let tier = null;

                // Tier 1: data-testid / data-station / data-element
                const t1Selectors = [
                    `[data-testid*="toggle" i][data-testid*="${elLower}" i]`,
                    `[data-testid*="station" i][data-testid*="${elLower}" i]`,
                    `[data-station="${elLower}" i]`,
                    `[data-element="${elLower}" i]`,
                ];
                for (const sel of t1Selectors) {
                    for (const node of document.querySelectorAll(sel)) {
                        if (!isVisible(node) && !node.matches('input[type="checkbox"]')) continue;
                        if (isInCameraContainer(node)) continue;
                        const candidate = pickInnerToggle(node);
                        if (candidate) {
                            chosen = candidate;
                            chosenCard = node.closest('section, article, li, fieldset, div') || node;
                            tier = 'tier1_data_attr';
                            break;
                        }
                    }
                    if (chosen) break;
                }

                // Tier 2: ARIA / title attributes on switch/checkbox/button
                if (!chosen) {
                    const t2Nodes = document.querySelectorAll(
                        `[role="switch"][aria-label*="${elLower}" i], ` +
                        `input[type="checkbox"][aria-label*="${elLower}" i], ` +
                        `button[aria-label*="${elLower}" i], ` +
                        `button[title*="${elLower}" i]`
                    );
                    for (const node of t2Nodes) {
                        if (excludeRe.test(labelOf(node))) continue;
                        if (isInCameraContainer(node)) continue;
                        let candidate = null;
                        if (node.matches('input[type="checkbox"]')) {
                            candidate = resolveCheckboxTarget(node);
                        } else if (isVisible(node)) {
                            candidate = node;
                        }
                        if (!candidate) continue;
                        chosen = candidate;
                        chosenCard = candidate.closest('section, article, li, fieldset, div') || candidate;
                        tier = 'tier2_aria';
                        break;
                    }
                }

                // Tier 3: <label> enclosing or targeting a checkbox/switch for this element
                if (!chosen) {
                    for (const lbl of document.querySelectorAll('label')) {
                        if (!isVisible(lbl)) continue;
                        if (isInCameraContainer(lbl)) continue;
                        const txt = (lbl.innerText || '').toLowerCase();
                        if (!txt.includes(elLower) || txt.includes('gemini 4')) continue;
                        if (otherElems.some(o => txt.includes(o))) continue;
                        let ctrl = lbl.querySelector('input[type="checkbox"], [role="switch"]');
                        if (!ctrl && lbl.htmlFor) ctrl = document.getElementById(lbl.htmlFor);
                        if (!ctrl) continue;
                        let candidate = null;
                        if (ctrl.matches('input[type="checkbox"]')) {
                            candidate = resolveCheckboxTarget(ctrl) || lbl;
                        } else if (isVisible(ctrl)) {
                            candidate = ctrl;
                        }
                        if (candidate) {
                            chosen = candidate;
                            chosenCard = lbl.closest('section, article, li, fieldset, div') || lbl;
                            tier = 'tier3_label';
                            break;
                        }
                    }
                }

                // Tier 4: smallest visible station card containing only this element
                if (!chosen) {
                    const containers = Array.from(
                        document.querySelectorAll('div, section, li, article, fieldset')
                    ).filter(c => isVisible(c) && !isInCameraContainer(c));
                    const scored = [];
                    for (const c of containers) {
                        const txt = (c.innerText || '').toLowerCase();
                        if (!txt.includes(elLower)) continue;
                        if (txt.includes('gemini 4')) continue;
                        if (otherElems.some(o => txt.includes(o))) continue;
                        if (txt.length > 500) continue;
                        const ctrl = pickInnerToggle(c);
                        if (ctrl) {
                            scored.push({area: txt.length, ctrl, card: c});
                        }
                    }
                    scored.sort((a, b) => a.area - b.area);
                    if (scored.length > 0) {
                        chosen = scored[0].ctrl;
                        chosenCard = scored[0].card;
                        tier = 'tier4_card_heuristic';
                    }
                }

                if (!chosen) {
                    return {
                        found: false,
                        state: null,
                        bodyPreview: (document.body ? document.body.innerText : '').slice(0, 1000),
                    };
                }

                if (tagDom) {
                    chosen.setAttribute('data-e2e-target-toggle', '1');
                    if (chosenCard) chosenCard.setAttribute('data-e2e-target-card', '1');
                }
                return {
                    found: true,
                    remounted: !tagDom,
                    tier,
                    state: readState(chosen, chosenCard),
                };
            }"""

            found = page.evaluate(toggle_discovery_js, [el_lower, True])

            if not found.get("found"):
                return {
                    "found": False,
                    "console_errors": console_errors,
                    "page_errors": page_errors,
                    "body_preview": found.get("bodyPreview", ""),
                }

            target_loc = page.locator('[data-e2e-target-toggle="1"]').first
            with page.expect_response(
                lambda r: f"/api/stations/{el_lower}" in r.url.lower()
                and r.request.method.upper() == "PATCH",
                timeout=15000,
            ) as resp_info:
                target_loc.click(timeout=10000)

            patch_resp = resp_info.value
            patch_status = int(patch_resp.status)
            patch_url = str(patch_resp.url)
            page.wait_for_timeout(800)

            post_probe = page.evaluate(toggle_discovery_js, [el_lower, False])
            post_state = post_probe.get("state") if post_probe.get("found") else None
            return {
                "found": True,
                "tier": found.get("tier"),
                "pre_state": found.get("state"),
                "post_state": post_state,
                "patch_status": patch_status,
                "patch_url": patch_url,
                "console_errors": console_errors,
                "page_errors": page_errors,
            }
        finally:
            browser.close()


# =============================================================================
# 16 Tier 3 Cross-Feature Pairwise Tests (Module 3B)
# =============================================================================


@pytest.mark.tier3
def test_t3_f18_f20_workbench_build_exports_glb_and_serves_valid_binary(
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F18 + F20 — POST /api/scene/build exports valid glTF 2.0 GLB, updates /api/scene manifest, emits WS scene_updated, and serves binary via /artifacts/*."""
    with workbench_client.connect_ws("/ws/events", timeout=15.0) as ws:
        build_data = _ensure_workbench_scene_built(
            workbench_client, preset="full_lit", export_glb=True
        )
        ev, _ = ws.recv_until(lambda e: e.get("type") == "scene_updated", timeout=15.0)
        assert ev["type"] == "scene_updated"
        assert "timestamp" in ev and isinstance(ev.get("payload"), dict)

    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200, f"GET /api/scene failed: {scene_resp.status} {scene_resp.text[:512]!r}"
    scene = scene_resp.json()
    assert scene.get("built") is True
    assert isinstance(scene.get("stations"), dict)
    for el in STATION_ORDER:
        assert el in scene["stations"], f"Missing station {el!r} in /api/scene"
        assert _extract_station_enabled(scene, el) is True, (
            f"Expected {el!r} enabled after full_lit build: {scene['stations'][el]!r}"
        )

    glb_url = scene.get("glb_url") or build_data.get("glb_url")
    assert isinstance(glb_url, str) and ".glb" in glb_url.lower(), (
        f"Missing glb_url in /api/scene or build response: scene={scene!r}, build={build_data!r}"
    )
    glb_path = _normalize_url_path(glb_url)
    assert glb_path.startswith("/artifacts/"), f"GLB URL not under /artifacts/: {glb_path!r}"

    dl = workbench_client.get(glb_path, timeout=60.0)
    assert dl.status == 200 and len(dl.body) > 1024
    assert "text/html" not in dl.headers.get("content-type", "").lower()

    glb = parse_glb(dl.body)
    assert glb["magic"] == "glTF" and glb["version"] == 2
    assert glb["has_bin_chunk"] is True and glb["bin_chunk_length"] > 0
    assert glb["mesh_count"] >= 10
    assert glb["material_count"] >= 4
    assert glb["total_vertex_count"] >= 500
    assert len(glb["emissive_materials"]) >= 1


@pytest.mark.tier3
def test_t3_f13_f16_f20_workbench_station_patch_updates_blender_and_cycles_render(
    workbench_client: WorkbenchClient,
    blender_client: BlenderTcpClient,
) -> None:
    """Features: F13 + F16 + F18 + F20 — PATCH /api/stations/{argon,neon} mutates live Blender plasma datablocks and produces measurable spectral changes in Cycles renders."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)
    cam_resp = workbench_client.post(
        "/api/camera", json_body={"preset": "hero_wide"}, timeout=30.0
    )
    assert cam_resp.status == 200

    # Render #1: All 4 stations lit
    _, _, rgb_lit = _render_via_workbench(
        workbench_client,
        {
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
    )
    ar_lit = compute_roi_stats(rgb_lit, 0.05, 0.08, 0.35, 0.75)
    ne_lit = compute_roi_stats(rgb_lit, 0.65, 0.08, 0.95, 0.75)
    assert ar_lit["color_ratios"]["violet"] + ar_lit["color_ratios"]["blue"] >= 0.005, (
        f"Baseline Argon violet/blue too weak: {ar_lit['color_ratios']!r}"
    )
    assert ne_lit["color_ratios"]["crimson"] >= 0.005, (
        f"Baseline Neon crimson too weak: {ne_lit['color_ratios']!r}"
    )

    # PATCH Neon OFF
    p1 = workbench_client.patch(
        "/api/stations/neon",
        json_body={"enabled": False, "intensity": 0.0},
        timeout=60.0,
    )
    assert p1.status == 200, f"PATCH neon OFF failed: {p1.status} {p1.text[:512]!r}"
    scene_1 = workbench_client.get("/api/scene", timeout=30.0).json()
    assert _extract_station_enabled(scene_1, "neon") is False
    assert _extract_station_enabled(scene_1, "argon") is True

    ne_st = _inspect_live_plasma_state(blender_client, "Neon_Plasma_Core")
    ar_st = _inspect_live_plasma_state(blender_client, "Argon_Plasma_Core")
    assert _is_plasma_off(ne_st), f"Live Neon_Plasma_Core still active after PATCH OFF: {ne_st!r}"
    assert _is_plasma_on(ar_st), f"Live Argon_Plasma_Core affected by Neon PATCH: {ar_st!r}"

    # Render #2: Neon OFF, Argon ON
    _, _, rgb_ne_off = _render_via_workbench(
        workbench_client,
        {
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
    )
    ne_off = compute_roi_stats(rgb_ne_off, 0.65, 0.08, 0.95, 0.75)
    ar_still = compute_roi_stats(rgb_ne_off, 0.05, 0.08, 0.35, 0.75)
    assert ne_off["color_ratios"]["crimson"] < ne_lit["color_ratios"]["crimson"] * 0.5
    assert ne_off["color_ratios"]["crimson"] < 0.008
    assert ar_still["color_ratios"]["violet"] + ar_still["color_ratios"]["blue"] >= 0.005

    # PATCH Argon OFF + Neon back ON
    p2 = workbench_client.patch(
        "/api/stations/argon",
        json_body={"enabled": False, "intensity": 0.0},
        timeout=60.0,
    )
    p3 = workbench_client.patch(
        "/api/stations/neon",
        json_body={"enabled": True, "intensity": 1.0},
        timeout=60.0,
    )
    assert p2.status == 200 and p3.status == 200
    ar_st2 = _inspect_live_plasma_state(blender_client, "Argon_Plasma_Core")
    ne_st2 = _inspect_live_plasma_state(blender_client, "Neon_Plasma_Core")
    assert _is_plasma_off(ar_st2), f"Live Argon_Plasma_Core still active after PATCH OFF: {ar_st2!r}"
    assert _is_plasma_on(ne_st2), f"Live Neon_Plasma_Core failed to re-ignite after PATCH ON: {ne_st2!r}"

    # Render #3: Argon OFF, Neon ON
    _, _, rgb_ar_off = _render_via_workbench(
        workbench_client,
        {
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
    )
    assert frame_mad(rgb_ne_off, rgb_ar_off) >= 1.5
    ne_restored = compute_roi_stats(rgb_ar_off, 0.65, 0.08, 0.95, 0.75)
    ar_off = compute_roi_stats(rgb_ar_off, 0.05, 0.08, 0.35, 0.75)
    assert ne_restored["color_ratios"]["crimson"] >= 0.005
    assert ar_off["color_ratios"]["violet"] < ar_lit["color_ratios"]["violet"] * 0.6 + 0.002


@pytest.mark.tier3
def test_t3_f17_f20_workbench_camera_post_changes_rendered_viewpoint(
    workbench_client: WorkbenchClient,
    blender_client: BlenderTcpClient,
) -> None:
    """Features: F17 + F18 + F20 — POST /api/camera updates live Blender active camera and visibly changes subsequent Cycles render viewpoint."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)

    r1 = workbench_client.post(
        "/api/camera", json_body={"preset": "argon_closeup"}, timeout=30.0
    )
    assert r1.status == 200, f"POST /api/camera(argon_closeup) failed: {r1.status}"
    cam1 = _inspect_live_camera(blender_client)
    assert cam1["exists"] is True
    scene1 = workbench_client.get("/api/scene", timeout=15.0).json()
    assert bool(scene1.get("active_camera"))

    _, _, rgb_ar = _render_via_workbench(
        workbench_client,
        {"preset": "preview", "width": 320, "height": 180, "samples": 8},
    )

    r2 = workbench_client.post(
        "/api/camera", json_body={"preset": "neon_closeup"}, timeout=30.0
    )
    assert r2.status == 200, f"POST /api/camera(neon_closeup) failed: {r2.status}"
    cam2 = _inspect_live_camera(blender_client)
    assert cam2["exists"] is True
    assert math.dist(cam1["location"], cam2["location"]) >= 0.15, (
        f"Camera position did not move significantly between argon and neon closeups: {cam1} vs {cam2}"
    )

    _, _, rgb_ne = _render_via_workbench(
        workbench_client,
        {"preset": "preview", "width": 320, "height": 180, "samples": 8},
    )
    assert frame_mad(rgb_ar, rgb_ne) >= 4.0
    s_ar = compute_roi_stats(rgb_ar)
    s_ne = compute_roi_stats(rgb_ne)
    assert (s_ar["color_ratios"]["violet"] + s_ar["color_ratios"]["blue"]) > s_ar[
        "color_ratios"
    ]["crimson"], f"Argon closeup not violet/blue dominant: {s_ar['color_ratios']!r}"
    assert s_ne["color_ratios"]["crimson"] > s_ne["color_ratios"]["violet"], (
        f"Neon closeup not crimson dominant: {s_ne['color_ratios']!r}"
    )

    r3 = workbench_client.post(
        "/api/camera",
        json_body={
            "location": [0.0, -1.8, 1.4],
            "target": [0.0, 0.0, 0.15],
            "lens_mm": 35.0,
        },
        timeout=30.0,
    )
    assert r3.status == 200
    cam3 = _inspect_live_camera(blender_client)
    assert cam3["exists"] is True
    assert math.dist(cam3["location"], [0.0, -1.8, 1.4]) <= 0.15
    assert cam3["lens_mm"] is not None and abs(float(cam3["lens_mm"]) - 35.0) <= 1.0


@pytest.mark.tier3
def test_t3_f04_f20_workbench_mounted_mcp_shares_live_state_with_rest_api(
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F04 + F05 + F20 — Mounted Streamable HTTP /mcp shares live Blender state bidirectionally with Workbench REST /api/* endpoints."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)
    mcp = workbench_client.mcp_client(path="/mcp")
    try:
        init_resp = mcp.initialize(protocol_version="2026-07-28")
        assert init_resp.status == 200
        assert init_resp.json_rpc is not None and "result" in init_resp.json_rpc

        mcp_tools = {t["name"] for t in mcp.list_tools()}
        assert set(MCP_TOOL_NAMES).issubset(mcp_tools)

        rest_tools_resp = workbench_client.get("/api/mcp/tools", timeout=30.0)
        assert rest_tools_resp.status == 200
        rest_tools = {
            t["name"]
            for t in _extract_list(rest_tools_resp.json(), ("tools", "items"))
            if isinstance(t, dict) and "name" in t
        }
        assert set(MCP_TOOL_NAMES).issubset(rest_tools)

        # Direction A: Mounted /mcp -> REST /api/*
        create_res = mcp.call_tool(
            "create_or_update_object",
            {
                "name": "_e2e_t3_shared_cube",
                "primitive": "CUBE",
                "location": [0.0, 0.25, 0.45],
                "scale": [0.04, 0.04, 0.04],
            },
        )
        assert not is_mcp_error_result(create_res)
        cfg_res = mcp.call_tool(
            "configure_element_station",
            {"element": "neon", "enabled": False, "intensity": 0.0},
            timeout=60.0,
        )
        assert not is_mcp_error_result(cfg_res)

        obj_resp = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "get_object_info", "arguments": {"name": "_e2e_t3_shared_cube"}},
            timeout=30.0,
        )
        assert obj_resp.status == 200
        assert not is_mcp_error_result(obj_resp.json())
        assert "_e2e_t3_shared_cube" in obj_resp.text

        scene_after_mcp = workbench_client.get("/api/scene", timeout=30.0).json()
        assert _extract_station_enabled(scene_after_mcp, "neon") is False

        # Direction B: REST /api/* -> Mounted /mcp
        cam_before = _exec_safe_bpy_mcp(mcp, _LIVE_CAMERA_PROBE_CODE)

        patch_resp = workbench_client.patch(
            "/api/stations/neon",
            json_body={"enabled": True, "intensity": 1.0},
            timeout=60.0,
        )
        assert patch_resp.status == 200
        cam_resp = workbench_client.post(
            "/api/camera", json_body={"preset": "argon_closeup"}, timeout=30.0
        )
        assert cam_resp.status == 200

        res_summary = mcp.read_resource("blender://scene/summary", timeout=30.0)
        assert "error" not in res_summary
        assert len((res_summary.get("result") or {}).get("contents") or []) >= 1

        info_res = mcp.call_tool(
            "get_scene_info", {"query": "_e2e_t3_shared_cube", "limit": 50}
        )
        assert not is_mcp_error_result(info_res)
        assert "_e2e_t3_shared_cube" in json.dumps(info_res)

        ne_obj = mcp.call_tool("get_object_info", {"name": "Neon_Plasma_Core"})
        assert not is_mcp_error_result(ne_obj)

        ne_after = _exec_safe_bpy_mcp(mcp, _build_plasma_state_probe_code("Neon_Plasma_Core"))
        assert _is_plasma_on(ne_after), (
            f"Mounted /mcp did not observe Neon_Plasma_Core back ON after REST PATCH: {ne_after!r}"
        )

        cam_after = _exec_safe_bpy_mcp(mcp, _LIVE_CAMERA_PROBE_CODE)
        assert cam_after.get("exists") is True, (
            f"Mounted /mcp saw no active camera after REST POST /api/camera: {cam_after!r}"
        )
        cam_argon_named = "argon" in str(cam_after.get("name", "")).lower()
        cam_name_changed = (
            cam_before.get("exists") is True and cam_after.get("name") != cam_before.get("name")
        )
        cam_moved = (
            cam_before.get("exists") is True
            and math.dist(cam_before["location"], cam_after["location"]) > 0.05
        )
        cam_argon_side = float(cam_after["location"][0]) < -0.05
        assert cam_argon_named or cam_name_changed or cam_moved or cam_argon_side, (
            f"Mounted /mcp did not observe REST POST /api/camera(argon_closeup): "
            f"before={cam_before!r}, after={cam_after!r}"
        )

        scene_after_rest = workbench_client.get("/api/scene", timeout=30.0).json()
        assert _extract_station_enabled(scene_after_rest, "neon") is True
    finally:
        try:
            mcp.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier3
def test_t3_f05_f20_workbench_mcp_call_triggers_ws_event_and_audit_log(
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F05 + F20 — POST /api/mcp/call invokes MCP tools, broadcasts mcp_call events on WS /ws/events, and appends structured entries to GET /api/mcp/logs."""
    before_resp = workbench_client.get("/api/mcp/logs?limit=100", timeout=15.0)
    assert before_resp.status == 200
    before_logs = _extract_list(before_resp.json(), ("logs", "entries", "items"))

    with workbench_client.connect_ws("/ws/events", timeout=15.0) as ws:
        c1 = workbench_client.post(
            "/api/mcp/call",
            json_body={
                "name": "inspect_bpy_api",
                "arguments": {"symbol": "bpy.types.CompositorNodeGlare"},
            },
            timeout=60.0,
        )
        assert c1.status == 200, f"POST /api/mcp/call #1 failed: {c1.status} {c1.text[:512]!r}"
        d1 = c1.json()
        assert not is_mcp_error_result(d1)
        assert "content" in d1
        if "duration_ms" in d1:
            assert isinstance(d1["duration_ms"], (int, float)) and d1["duration_ms"] >= 0

        ev1, _ = ws.recv_until(
            lambda e: e.get("type") == "mcp_call" and "inspect_bpy_api" in json.dumps(e),
            timeout=15.0,
        )
        assert ev1["type"] == "mcp_call"
        assert "timestamp" in ev1 and isinstance(ev1.get("payload"), dict)

        c2 = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "blender_health", "arguments": {}},
            timeout=30.0,
        )
        assert c2.status == 200
        assert not is_mcp_error_result(c2.json())

        ev2, _ = ws.recv_until(
            lambda e: e.get("type") == "mcp_call" and "blender_health" in json.dumps(e),
            timeout=15.0,
        )
        assert ev2["type"] == "mcp_call"
        assert "timestamp" in ev2 and isinstance(ev2.get("payload"), dict)

    after_resp = workbench_client.get("/api/mcp/logs?limit=100", timeout=15.0)
    assert after_resp.status == 200
    after_logs = _extract_list(after_resp.json(), ("logs", "entries", "items"))
    assert len(after_logs) >= min(100, len(before_logs) + 2)
    serialized = json.dumps(after_logs)
    assert "inspect_bpy_api" in serialized
    assert "blender_health" in serialized


@pytest.mark.tier3
def test_t3_f18_f20_workbench_render_emits_ws_progress_or_complete_event(
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F18 + F20 — POST /api/render executes Cycles CPU render while emitting render_progress and/or render_complete WebSocket events on /ws/events."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)

    render_payload = {
        "camera": "hero_wide",
        "preset": "preview",
        "width": 320,
        "height": 180,
        "samples": 8,
        "glare": True,
    }
    render_events: list[dict[str, Any]] = []

    with workbench_client.connect_ws("/ws/events", timeout=15.0) as ws:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            render_future = pool.submit(
                workbench_client.post,
                "/api/render",
                json_body=render_payload,
                timeout=180.0,
            )
            deadline = time.monotonic() + 180.0
            grace_deadline: float | None = None
            while time.monotonic() < deadline:
                if render_future.done() and grace_deadline is None:
                    grace_deadline = time.monotonic() + 5.0
                if grace_deadline is not None and time.monotonic() >= grace_deadline:
                    break
                step_timeout = 1.0
                if grace_deadline is not None:
                    step_timeout = max(0.1, min(1.0, grace_deadline - time.monotonic()))
                try:
                    ev = ws.recv_json(timeout=step_timeout)
                except TimeoutError:
                    continue
                if ev.get("type") in ("render_progress", "render_complete"):
                    render_events.append(ev)
                    if ev.get("type") == "render_complete":
                        break

            render_resp = render_future.result(timeout=30.0)

    assert render_resp.status == 200, (
        f"POST /api/render failed: {render_resp.status} {render_resp.text[:1024]!r}"
    )
    rdata = render_resp.json()
    assert len(render_events) >= 1, (
        "Expected at least one render_progress or render_complete event on WS /ws/events"
    )
    for ev in render_events:
        assert "timestamp" in ev and isinstance(ev.get("payload"), dict)
        if ev.get("type") == "render_complete":
            pl = ev["payload"]
            if rdata.get("render_id") and pl.get("render_id"):
                assert str(pl["render_id"]) == str(rdata["render_id"])
            if rdata.get("image_url") and pl.get("image_url"):
                assert _normalize_url_path(str(pl["image_url"])) == _normalize_url_path(
                    str(rdata["image_url"])
                )

    image_url = rdata.get("image_url")
    assert isinstance(image_url, str) and image_url.strip()
    img_resp = workbench_client.get(_normalize_url_path(image_url), timeout=30.0)
    assert img_resp.status == 200
    png = parse_png_header(img_resp.body)
    assert png["width"] == 320 and png["height"] == 180
    if isinstance(rdata.get("sha256"), str) and rdata["sha256"]:
        assert sha256_bytes(img_resp.body) == rdata["sha256"].lower()


@pytest.mark.tier3
def test_t3_f18_f20_workbench_export_blend_and_glb_downloadable_with_sha256(
    workbench_client: WorkbenchClient,
    blender_bin: Path,
    project_root: Path,
    temp_artifact_name: TempArtifactManager,
    tmp_path: Path,
) -> None:
    """Features: F18 + F20 — POST /api/export generates downloadable .blend and .glb files with exact byte-size and SHA-256 verification plus live Blender/glTF structural validation."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)

    # 1. .blend export
    blend_name = temp_artifact_name("export_t3.blend")
    rb = workbench_client.post(
        "/api/export",
        json_body={"format": "blend", "output_name": blend_name},
        timeout=120.0,
    )
    assert rb.status == 200, f"POST /api/export(blend) failed: {rb.status} {rb.text[:512]!r}"
    db = rb.json()
    b_url = _normalize_url_path(db["download_url"])
    assert b_url.startswith("/artifacts/")
    assert isinstance(db.get("sha256"), str) and re.fullmatch(r"[0-9a-fA-F]{64}", db["sha256"])

    dl_b = workbench_client.get(b_url, timeout=60.0)
    assert dl_b.status == 200 and len(dl_b.body) > 10_000
    if "bytes" in db:
        assert len(dl_b.body) == int(db["bytes"])
    assert sha256_bytes(dl_b.body) == db["sha256"].lower()
    assert verify_blend_magic(dl_b.body)["valid"] is True

    local_blend = tmp_path / "downloaded.blend"
    local_blend.write_bytes(dl_b.body)
    bmeta = inspect_blend_file(
        blender_bin, local_blend, project_root=project_root, timeout=120.0
    )
    assert "Station_Argon" in bmeta["collections"]
    assert "Station_Neon" in bmeta["collections"]
    assert bmeta["render"]["engine"] == "CYCLES"

    # 2. .glb export
    glb_name = temp_artifact_name("export_t3.glb")
    rg = workbench_client.post(
        "/api/export",
        json_body={"format": "glb", "output_name": glb_name},
        timeout=120.0,
    )
    assert rg.status == 200, f"POST /api/export(glb) failed: {rg.status} {rg.text[:512]!r}"
    dg = rg.json()
    g_url = _normalize_url_path(dg["download_url"])
    assert g_url.startswith("/artifacts/")
    assert isinstance(dg.get("sha256"), str) and re.fullmatch(r"[0-9a-fA-F]{64}", dg["sha256"])

    dl_g = workbench_client.get(g_url, timeout=60.0)
    assert dl_g.status == 200 and len(dl_g.body) > 1024
    if "bytes" in dg:
        assert len(dl_g.body) == int(dg["bytes"])
    assert sha256_bytes(dl_g.body) == dg["sha256"].lower()
    gmeta = parse_glb(dl_g.body)
    assert gmeta["magic"] == "glTF" and gmeta["version"] == 2
    assert gmeta["has_bin_chunk"] is True and gmeta["mesh_count"] >= 5


@pytest.mark.tier3
def test_t3_f06_f20_workbench_security_headers_and_path_jail_unified(
    workbench_client: WorkbenchClient,
    project_root: Path,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F06 + F20 — Unified security enforcement across /mcp Origin validation (403), AST safe mode over /mcp & /api/mcp/call, and path jail over /artifacts/*, /api/export & /mcp."""
    mcp = workbench_client.mcp_client(path="/mcp")
    try:
        # 1. /mcp Origin header validation (strict 403)
        init_body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2026-07-28",
                "capabilities": {},
                "clientInfo": {"name": "sec-probe", "version": "1.0"},
            },
        }
        for bad_origin in (
            "https://evil.example.com",
            "http://localhost.evil.com",
            "http://127.0.0.1.attacker.test",
        ):
            r = mcp.post_raw(init_body, origin=bad_origin, timeout=15.0)
            assert r.status == 403, (
                f"Expected strict 403 for Origin={bad_origin!r} on /mcp, got {r.status}"
            )

        ok_init = mcp.initialize(protocol_version="2026-07-28")
        assert ok_init.status == 200

        # 2. Unified AST Safe Mode across /mcp and /api/mcp/call
        vec_map = dict(AST_BYPASS_VECTORS)
        for vec_name in ("import_os", "builtin_eval", "bpy_ops_script"):
            code = vec_map[vec_name]
            m_res = mcp.call_tool_raw("execute_blender_code", {"code": code}, timeout=30.0)
            assert is_mcp_error_result(m_res), (
                f"/mcp failed to reject AST vector {vec_name!r}: {m_res!r}"
            )
            w_res = workbench_client.post(
                "/api/mcp/call",
                json_body={"name": "execute_blender_code", "arguments": {"code": code}},
                timeout=30.0,
            )
            assert w_res.status in (400, 403, 422) or (
                w_res.status == 200 and is_mcp_error_result(w_res.json())
            ), f"/api/mcp/call failed to reject AST vector {vec_name!r}: status={w_res.status}, body={w_res.text[:512]!r}"

        # 3. Unified Path Jail on /artifacts/*, /api/export, and /mcp export_scene
        raw_tr = workbench_client.request_raw(
            "GET", "/artifacts/../pyproject.toml", raw_socket=True, timeout=15.0
        )
        assert raw_tr.status in (400, 403, 404) and b"[project]" not in raw_tr.body

        enc_tr = workbench_client.request_raw(
            "GET", "/artifacts/%2e%2e/pyproject.toml", raw_socket=True, timeout=15.0
        )
        assert enc_tr.status in (400, 403, 404) and b"[project]" not in enc_tr.body

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        sym_rel = temp_artifact_name("sec_sym_escape.txt")
        sym_path = temp_artifact_name.path_for(sym_rel)
        sym_path.symlink_to(project_root / "pyproject.toml")
        try:
            sym_resp = workbench_client.request_raw(
                "GET", f"/artifacts/{sym_rel}", raw_socket=True, timeout=15.0
            )
            assert sym_resp.status in (400, 403, 404) and b"[project]" not in sym_resp.body
        finally:
            sym_path.unlink(missing_ok=True)

        exp_esc = workbench_client.post(
            "/api/export",
            json_body={"format": "glb", "output_name": "../../_e2e_t3_escape_rest.glb"},
            timeout=30.0,
        )
        assert exp_esc.status in (400, 403, 422)
        assert not (project_root / "_e2e_t3_escape_rest.glb").exists()
        assert not (project_root.parent / "_e2e_t3_escape_rest.glb").exists()

        mcp_esc = mcp.call_tool_raw(
            "export_scene",
            {"format": "glb", "output_name": "../../_e2e_t3_escape_mcp.glb"},
            timeout=30.0,
        )
        assert is_mcp_error_result(mcp_esc)
        assert not (project_root / "_e2e_t3_escape_mcp.glb").exists()
        assert not (project_root.parent / "_e2e_t3_escape_mcp.glb").exists()

        # 4. Continued workbench health
        h = workbench_client.get("/api/health", timeout=15.0)
        assert h.status == 200 and h.json().get("blender_connected") is True
    finally:
        try:
            mcp.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier3
def test_t3_f18_f19_canonical_blend_reproduces_cycles_render_and_matches_stills(
    canonical_artifacts: CanonicalArtifacts,
    blender_bin: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Features: F18 + F19 — Canonical neon_elements_lab.blend reproduces a genuine Cycles CPU + AgX + Fog Glow render whose 4-element spectral layout matches canonical S19 hero still."""
    blend_path = _require_canonical(canonical_artifacts.require_blend, "Canonical .blend (M3/F18)")
    s19_path = canonical_artifacts.find_hero_render("S19")
    if s19_path is None:
        pytest.fail("Canonical S19 hero still missing under artifacts/renders/ (M3/F19)", pytrace=False)

    assert verify_blend_magic(blend_path)["valid"] is True
    s19_png = parse_png_header(s19_path)
    assert s19_png["width"] >= 1280 and s19_png["height"] >= 720

    meta = inspect_blend_file(blender_bin, blend_path, project_root=project_root, timeout=120.0)
    r = meta["render"]
    assert r["engine"] == "CYCLES" and r["cycles_device"] == "CPU"
    assert r["view_transform"] == "AgX" and "Punchy" in str(r["look"])
    assert r["compositor_device"] == "CPU"
    assert r["compositor_node_group"] is not None
    assert r["compositor_has_group_output"] is True
    assert r["compositor_has_image_output_socket"] is True
    assert len(r["compositor_glare_nodes"]) >= 1
    assert any(
        "fog" in str(g.get("glare_type", "")).lower()
        for g in r["compositor_glare_nodes"]
        if isinstance(g, dict)
    ), f"Canonical .blend compositor missing Fog Glow glare node: {r['compositor_glare_nodes']!r}"
    assert set(CANONICAL_COLLECTIONS).issubset(set(meta["collections"]))

    out_png = tmp_path / "repro_s19.png"
    render_expr = f"""
import bpy

scene = bpy.context.scene
if int(scene.frame_end) >= 700:
    scene.frame_set(640)
    bpy.context.view_layer.update()

cams = [o for o in bpy.data.objects if o.type == 'CAMERA']
chosen = None
for kw in ('s19', 'hero_wide', 'wide'):
    for c in cams:
        if kw in c.name.lower():
            chosen = c
            break
    if chosen is not None:
        break
if chosen is not None:
    scene.camera = chosen

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.resolution_x = 320
scene.render.resolution_y = 180
scene.render.resolution_percentage = 100
scene.cycles.samples = 12
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = {str(out_png)!r}
bpy.ops.render.render(write_still=True)
"""
    proc = run_blender_background(
        blender_bin,
        ["--disable-autoexec", str(blend_path), "--python-expr", render_expr],
        project_root=project_root,
        timeout=180.0,
    )
    assert proc.returncode == 0, (
        f"Canonical .blend verification render failed (rc={proc.returncode}): "
        f"{(proc.stderr or '')[-2048:]}"
    )
    assert out_png.is_file()
    repro_hdr = parse_png_header(out_png)
    assert repro_hdr["width"] == 320 and repro_hdr["height"] == 180

    repro_rgb = decode_image_rgb(out_png)
    still_rgb = decode_image_rgb(s19_path)

    chk_still = check_s19_wide_hero(still_rgb)
    assert chk_still["passed"], f"Canonical S19 hero still failed spectral check: {chk_still['reason']}"
    chk_repro = check_s19_wide_hero(repro_rgb)
    assert chk_repro["passed"], f"Reproduced .blend S19 render failed spectral check: {chk_repro['reason']}"

    import numpy as np  # lazy runtime import (zero top-level 3p deps)
    from PIL import Image  # lazy runtime import

    still_small = np.asarray(
        Image.fromarray(still_rgb).resize((320, 180), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    assert frame_mad(repro_rgb, still_small) < 45.0, (
        f"Reproduced .blend render diverged sharply from S19 still: mad={frame_mad(repro_rgb, still_small):.2f}"
    )
    assert (
        abs(compute_roi_stats(repro_rgb)["mean_luma"] - compute_roi_stats(still_rgb)["mean_luma"])
        < 45.0
    )


@pytest.mark.tier3
def test_t3_f18_f21_canonical_glb_compatible_with_threejs_pbr_extensions(
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Features: F18 + F21 — Canonical neon_elements_lab.glb is self-contained glTF 2.0 compatible with Three.js GLTFLoader PBR, emissive Bloom, and glass transmission extensions."""
    glb_path = _require_canonical(canonical_artifacts.require_glb, "Canonical .glb (M3/F18)")
    info = parse_glb(glb_path)

    assert info["magic"] == "glTF" and info["version"] == 2
    assert str(info["asset"].get("version", "")).startswith("2.")
    assert info["has_bin_chunk"] is True and info["bin_chunk_length"] > 0
    assert info["mesh_count"] >= 10
    assert info["node_count"] >= 10
    assert info["material_count"] >= 6
    assert info["total_vertex_count"] >= 1000

    gltf = info["gltf"]
    buffers = gltf.get("buffers") or []
    assert len(buffers) >= 1
    for buf in buffers:
        assert "uri" not in buf, f"GLB buffer declares external URI (not self-contained): {buf!r}"

    for img in gltf.get("images") or []:
        if "uri" in img:
            assert str(img["uri"]).startswith("data:"), (
                f"GLB image references external file URI: {img['uri']!r}"
            )
        else:
            assert "bufferView" in img

    unknown_req = set(info["extensions_required"]) - THREEJS_STANDARD_EXTENSIONS
    assert not unknown_req, (
        f"GLB requires non-standard Three.js GLTFLoader extension(s): {sorted(unknown_req)}"
    )

    materials = gltf.get("materials") or []
    pbr_count = sum(1 for m in materials if isinstance(m, dict) and "pbrMetallicRoughness" in m)
    assert pbr_count >= max(1, len(materials) // 2), (
        f"Too few PBR materials ({pbr_count}/{len(materials)}) in canonical GLB"
    )

    assert len(info["emissive_materials"]) >= 4, (
        f"Expected >= 4 emissive proxy materials for 4 stations, got {info['emissive_materials']!r}"
    )
    has_cool = False
    has_warm = False
    has_hdr_strength = "KHR_materials_emissive_strength" in info["extensions_used"]
    for det in info["emissive_material_details"].values():
        ef = det["emissive_factor"]
        if len(ef) >= 3:
            r_c, g_c, b_c = float(ef[0]), float(ef[1]), float(ef[2])
            if b_c > r_c * 0.85 and b_c > g_c * 0.9:
                has_cool = True
            if r_c > b_c * 1.25:
                has_warm = True
        if float(det.get("emissive_strength", 1.0)) > 1.0:
            has_hdr_strength = True
    assert has_cool and has_warm, (
        f"Canonical GLB emissive materials lack cool+warm spectral diversity: {info['emissive_material_details']!r}"
    )
    assert has_hdr_strength, (
        "Expected KHR_materials_emissive_strength or emissiveStrength > 1.0 for Three.js UnrealBloomPass"
    )

    assert len(info["transmissive_materials"]) >= 1 or len(info["blend_materials"]) >= 1, (
        "Canonical GLB missing transmissive glass or alpha-blended flame materials"
    )


@pytest.mark.tier3
def test_t3_f19_f20_workbench_scene_manifest_serves_hero_renders_and_film_mp4(
    workbench_client: WorkbenchClient,
    canonical_artifacts: CanonicalArtifacts,
    ffprobe_bin: Path,
    tmp_path: Path,
) -> None:
    """Features: F19 + F20 — GET /api/scene exposes all 9 signature Cycles hero stills and the 35s MP4 film URL, all downloadable with valid headers, dimensions, and digests."""
    mp4_disk = _require_canonical(canonical_artifacts.require_mp4, "Canonical MP4 (M3/F19)")

    resp = workbench_client.get("/api/scene", timeout=30.0)
    assert resp.status == 200
    scene = resp.json()

    renders = _extract_list(scene.get("renders"), ("renders", "items"))
    assert len(renders) >= len(SIGNATURE_HERO_SHOTS), (
        f"Expected >= {len(SIGNATURE_HERO_SHOTS)} renders in /api/scene, got {len(renders)}"
    )

    for shot_id in SIGNATURE_HERO_SHOTS:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(shot_id)}(?![0-9])", re.IGNORECASE)
        candidates: list[dict[str, Any]] = []
        for entry in renders:
            if not isinstance(entry, dict):
                continue
            name_s = str(entry.get("name", ""))
            url_s = str(entry.get("url", ""))
            if "_e2e_tmp_" in name_s or "_e2e_tmp_" in url_s:
                continue
            haystack = f"{name_s} {url_s} {entry.get('camera', '')}"
            if pat.search(haystack):
                candidates.append(entry)
        matched = next(
            (e for e in candidates if int(e.get("width") or 0) >= 1280),
            candidates[0] if candidates else None,
        )
        assert matched is not None, f"Hero still {shot_id} missing from /api/scene renders"

        r_url = _normalize_url_path(str(matched["url"]))
        assert r_url.startswith("/artifacts/")
        dl = workbench_client.get(r_url, timeout=30.0)
        assert dl.status == 200, f"GET {r_url!r} failed: {dl.status}"
        assert "image/png" in dl.headers.get("content-type", "").lower()

        png = parse_png_header(dl.body)
        assert png["width"] >= 1280 and png["height"] >= 720
        assert abs((png["width"] / png["height"]) - (16.0 / 9.0)) < 0.03
        if isinstance(matched.get("sha256"), str) and matched["sha256"]:
            assert sha256_bytes(dl.body) == matched["sha256"].lower()
        if matched.get("width"):
            assert int(matched["width"]) == png["width"]
        if matched.get("height"):
            assert int(matched["height"]) == png["height"]

    film_url = scene.get("film_url")
    assert isinstance(film_url, str) and ".mp4" in film_url.lower(), (
        f"Missing film_url in /api/scene: {scene!r}"
    )
    film_path = _normalize_url_path(film_url)
    assert film_path.startswith("/artifacts/")
    f_dl = workbench_client.get(film_path, timeout=60.0)
    assert f_dl.status == 200
    assert "text/html" not in f_dl.headers.get("content-type", "").lower()
    assert sha256_bytes(f_dl.body) == sha256_file(mp4_disk)

    served_mp4 = tmp_path / "served_film.mp4"
    served_mp4.write_bytes(f_dl.body)
    media = probe_media_container(served_mp4, ffprobe_bin=ffprobe_bin)
    assert media["has_video"] is True and media["video_codec"] == "h264"
    assert media["pix_fmt"] == "yuv420p"
    assert media["width"] >= 640 and media["height"] >= 360
    assert abs(media["aspect_ratio"] - (16.0 / 9.0)) < 0.03
    assert abs(media["fps"] - FILM_FPS) <= 0.05
    assert abs(media["frame_count"] - FILM_FRAME_COUNT) <= 2
    assert 34.8 <= media["duration_sec"] <= 35.3
    assert media["has_audio"] is True and media["audio_codec"] == "aac"
    assert media["sample_rate"] == 48_000 and media["channels"] == 2


@pytest.mark.tier3
def test_t3_f19_f20_mp4_byte_range_streaming_supported_for_web_player(
    workbench_client: WorkbenchClient,
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Features: F19 + F20 + F21 — Served MP4 supports HTTP Byte-Range streaming (Accept-Ranges: bytes, 206 Partial Content, Content-Range, 416 out-of-range) for HTML5 video seeking."""
    mp4_disk = _require_canonical(canonical_artifacts.require_mp4, "Canonical MP4 (M3/F19)")
    total_size = mp4_disk.stat().st_size
    assert total_size > 131_072, f"Canonical MP4 unexpectedly tiny: {total_size} bytes"
    with mp4_disk.open("rb") as fh:
        chunk0_expected = fh.read(65_536)
        chunk1_expected = fh.read(65_536)

    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200
    film_url = scene_resp.json().get("film_url")
    assert isinstance(film_url, str) and ".mp4" in film_url.lower()
    film_path = _normalize_url_path(film_url)

    # FastAPI @app.get("/artifacts/{filepath:path}") + FileResponse legally returns 405 on HEAD
    # while natively supporting GET Range 206 & 416; check HEAD metadata whenever status == 200.
    head = workbench_client.request_raw("HEAD", film_path, timeout=15.0)
    assert head.status in (200, 405), f"Unexpected HEAD {film_path!r} status: {head.status}"
    if head.status == 200:
        assert head.headers.get("accept-ranges", "").lower() == "bytes"
        assert int(head.headers.get("content-length", "0")) == total_size

    r1 = workbench_client.get(film_path, headers={"Range": "bytes=0-65535"}, timeout=30.0)
    assert r1.status == 206
    assert r1.headers.get("accept-ranges", "").lower() == "bytes"
    assert r1.headers.get("content-range") == f"bytes 0-65535/{total_size}"
    assert len(r1.body) == 65_536
    if "content-length" in r1.headers:
        assert int(r1.headers["content-length"]) == 65_536
    assert r1.body == chunk0_expected
    assert b"ftyp" in r1.body[:32]

    r2 = workbench_client.get(film_path, headers={"Range": "bytes=65536-131071"}, timeout=30.0)
    assert r2.status == 206
    assert r2.headers.get("content-range") == f"bytes 65536-131071/{total_size}"
    assert len(r2.body) == 65_536
    assert r2.body == chunk1_expected

    r_bad = workbench_client.get(
        film_path,
        headers={"Range": f"bytes={total_size + 1000}-{total_size + 2000}"},
        timeout=15.0,
    )
    assert r_bad.status == 416


@pytest.mark.tier3
def test_t3_f20_f21_browser_loads_live_workbench_and_fetches_scene_and_tools(
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F20 + F21 — Real headless Chrome (SwiftShader WebGL) loads live Web Workbench UI, hydrates /api/scene and /api/mcp/tools with 200, renders Three.js canvas, and logs zero runtime errors."""
    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200
    scene_data = scene_resp.json()
    if not scene_data.get("built") or not scene_data.get("glb_url"):
        _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=True)

    try:
        probe = run_chrome_ui_probe(
            web_preview_server.url,
            viewport=(1440, 900),
            actions=None,
            block_api=False,
            wait_after_load_ms=3000,
            timeout_ms=30000,
        )
    except RuntimeError as exc:
        pytest.fail(str(exc), pytrace=False)

    assert probe["status"] == 200
    assert probe["page_errors"] == [], f"Uncaught page errors: {probe['page_errors']!r}"
    assert probe["console_errors"] == [], f"Console errors: {probe['console_errors']!r}"
    assert probe["htmlLength"] > 200

    api_reqs = probe["api_requests"]
    assert any(
        r["method"] == "GET" and "/api/scene" in r["url"] and r["status"] == 200
        for r in api_reqs
    ), f"Browser did not hydrate GET /api/scene (200): {api_reqs!r}"
    assert any(
        r["method"] == "GET" and "/api/mcp/tools" in r["url"] and r["status"] == 200
        for r in api_reqs
    ), f"Browser did not hydrate GET /api/mcp/tools (200): {api_reqs!r}"
    assert not [r for r in api_reqs if "/api/" in r["url"] and int(r["status"]) >= 400], (
        f"Failed /api/ requests during browser load: {api_reqs!r}"
    )
    assert not [r for r in probe["failed_requests"] if "/api/" in r.get("url", "")], (
        f"Aborted/failed /api/ requests: {probe['failed_requests']!r}"
    )

    assert probe["canvasCount"] >= 1
    assert any(
        int(sz["width"]) >= 200 and int(sz["height"]) >= 150 for sz in probe["canvasSizes"]
    ), f"Three.js canvas dimensions too small: {probe['canvasSizes']!r}"

    body_lower = probe["bodyText"].lower()
    for element in STATION_ORDER:
        assert element in body_lower, f"UI body text missing station {element!r}"

    shot_hdr = parse_png_header(probe["screenshot_png"])
    assert shot_hdr["valid"] is True
    shot_stats = compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))
    assert shot_stats["luma_std"] >= 5.0, (
        f"Browser screenshot appears blank/flat: luma_std={shot_stats['luma_std']:.2f}"
    )


@pytest.mark.tier3
def test_t3_f20_f21_browser_station_toggle_dispatches_patch_and_updates_ui(
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F20 + F21 — Clicking a station toggle in headless Chrome dispatches PATCH /api/stations/{element} (200), updates backend scene state, and updates UI control state."""
    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200
    if not scene_resp.json().get("built"):
        _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=True)

    init_patch = workbench_client.patch(
        "/api/stations/neon",
        json_body={"enabled": True, "intensity": 1.0},
        timeout=60.0,
    )
    assert init_patch.status == 200
    assert _extract_station_enabled(workbench_client.get("/api/scene", timeout=15.0).json(), "neon") is True

    try:
        probe = _probe_station_toggle_in_browser(
            web_preview_server.url, element="neon", timeout_ms=30000
        )
    except RuntimeError as exc:
        pytest.fail(str(exc), pytrace=False)

    assert probe.get("found") is True, (
        f"Could not locate interactive Neon station toggle control in DOM. "
        f"Body preview: {probe.get('body_preview', '')!r}"
    )
    assert probe["page_errors"] == [], f"Uncaught page errors: {probe['page_errors']!r}"
    assert probe["console_errors"] == [], f"Console errors: {probe['console_errors']!r}"
    assert probe["patch_status"] == 200
    assert "/api/stations/neon" in probe["patch_url"].lower()

    scene_after = workbench_client.get("/api/scene", timeout=15.0).json()
    assert _extract_station_enabled(scene_after, "neon") is False, (
        f"Backend /api/scene did not flip Neon to disabled after UI toggle click: {scene_after!r}"
    )
    assert probe["post_state"] is not None, (
        f"UI station control disappeared from DOM after PATCH: pre={probe['pre_state']!r}"
    )
    assert probe["post_state"] != probe["pre_state"], (
        f"UI station control did not visibly update after PATCH: pre={probe['pre_state']!r}, post={probe['post_state']!r}"
    )


@pytest.mark.tier3
def test_t3_f19_f21_storyboard_shots_in_api_match_20_shot_film_timeline(
    workbench_client: WorkbenchClient,
    canonical_artifacts: CanonicalArtifacts,
    ffprobe_bin: Path,
) -> None:
    """Features: F17 + F19 + F20 + F21 — GET /api/scene storyboard_shots matches all 20 canonical S01..S20 shots and aligns with the probed 35.0s / 24fps / 840-frame MP4 timeline."""
    mp4_disk = _require_canonical(canonical_artifacts.require_mp4, "Canonical MP4 (M3/F19)")
    media = probe_media_container(mp4_disk, ffprobe_bin=ffprobe_bin)
    assert abs(media["fps"] - FILM_FPS) <= 0.05
    assert abs(media["frame_count"] - FILM_FRAME_COUNT) <= 2
    assert 34.8 <= media["duration_sec"] <= 35.3

    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200
    shots = scene_resp.json().get("storyboard_shots")
    assert isinstance(shots, list) and len(shots) == 20, (
        f"Expected 20 storyboard_shots in /api/scene, got {len(shots) if isinstance(shots, list) else type(shots).__name__}"
    )

    prev_ef: int | None = None
    prev_te: float | None = None
    first_bounds: tuple[int | None, float | None] = (None, None)
    last_bounds: tuple[int | None, float | None] = (None, None)

    for idx, shot in enumerate(shots, start=1):
        assert isinstance(shot, dict), f"Storyboard entry #{idx} is not a dict: {shot!r}"
        expected_id = f"S{idx:02d}"
        spec = STORYBOARD_SHOTS[expected_id]

        sid = shot.get("shot_id") or shot.get("id") or shot.get("shot") or shot.get("code")
        assert isinstance(sid, str) and sid.strip().upper() == expected_id, (
            f"Storyboard entry #{idx} has id={sid!r}, expected {expected_id!r}"
        )

        sf_raw = shot.get("start_frame") if shot.get("start_frame") is not None else shot.get("frame_start")
        ef_raw = shot.get("end_frame") if shot.get("end_frame") is not None else shot.get("frame_end")
        ts_raw = next(
            (shot.get(k) for k in ("t_start", "start_sec", "start_time", "start") if shot.get(k) is not None),
            None,
        )
        te_raw = next(
            (shot.get(k) for k in ("t_end", "end_sec", "end_time", "end") if shot.get(k) is not None),
            None,
        )
        has_frames = sf_raw is not None and ef_raw is not None
        has_times = ts_raw is not None and te_raw is not None
        assert has_frames or has_times, f"Shot {expected_id} missing both frame and time bounds: {shot!r}"

        sf_val: int | None = None
        ef_val: int | None = None
        if has_frames:
            sf_val = int(sf_raw)
            ef_val = int(ef_raw)
            assert sf_val < ef_val
            assert abs(sf_val - spec["start_frame"]) <= 2, f"{expected_id} start_frame={sf_val} vs {spec['start_frame']}"
            assert abs(ef_val - spec["end_frame"]) <= 2, f"{expected_id} end_frame={ef_val} vs {spec['end_frame']}"
            if prev_ef is not None:
                assert sf_val >= prev_ef, f"Non-monotonic frames at {expected_id}: {sf_val} < {prev_ef}"
            prev_ef = ef_val

        ts_val: float | None = None
        te_val: float | None = None
        if has_times:
            ts_val = float(ts_raw)
            te_val = float(te_raw)
            assert ts_val < te_val
            assert abs(ts_val - spec["t_start"]) <= 0.15, f"{expected_id} t_start={ts_val} vs {spec['t_start']}"
            assert abs(te_val - spec["t_end"]) <= 0.15, f"{expected_id} t_end={te_val} vs {spec['t_end']}"
            if prev_te is not None:
                assert ts_val >= prev_te - 0.10, f"Non-monotonic times at {expected_id}: {ts_val} < {prev_te}"
            prev_te = te_val

        has_desc = any(
            isinstance(shot.get(k), str) and shot[k].strip()
            for k in ("key_subject", "title", "label", "name", "description", "subject", "act")
        )
        assert has_desc, f"Shot {expected_id} missing descriptive metadata: {shot!r}"

        if idx == 1:
            first_bounds = (sf_val, ts_val)
        if idx == 20:
            last_bounds = (ef_val, te_val)

    if first_bounds[0] is not None:
        assert first_bounds[0] <= 2
    if first_bounds[1] is not None:
        assert first_bounds[1] <= 0.10
    if last_bounds[0] is not None:
        assert (
            abs(last_bounds[0] - (media["frame_count"] - 1)) <= 3
            or abs(last_bounds[0] - media["frame_count"]) <= 3
        )
    if last_bounds[1] is not None:
        assert abs(last_bounds[1] - media["duration_sec"]) <= 0.35


@pytest.mark.tier3
def test_t3_f02_f20_workbench_recovers_health_across_sequential_render_and_export(
    workbench_client: WorkbenchClient,
    blender_client: BlenderTcpClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F02 + F18 + F20 — Workbench single-flight supervisor and Blender TCP daemon maintain clean health, release active_job locks, and recover across sequential renders, exports, and a controlled error."""
    _ensure_workbench_scene_built(workbench_client, preset="full_lit", export_glb=False)

    def _assert_healthy(stage: str) -> dict[str, Any]:
        h = workbench_client.get("/api/health", timeout=15.0)
        assert h.status == 200, f"[{stage}] GET /api/health failed: {h.status}"
        hd = h.json()
        assert hd.get("blender_connected") is True, f"[{stage}] blender_connected is False: {hd!r}"
        assert _is_idle_job(hd.get("active_job")), (
            f"[{stage}] single-flight active_job lock not released: {hd!r}"
        )
        p = blender_client.ping(timeout=15.0)
        assert p.get("status") == "ok" and (p.get("result") or {}).get("pong") is True, (
            f"[{stage}] Blender TCP daemon ping failed: {p!r}"
        )
        return hd

    _assert_healthy("baseline")

    # Op 1: Cycles preview render (argon_closeup)
    _render_via_workbench(
        workbench_client,
        {
            "camera": "argon_closeup",
            "preset": "preview",
            "width": 240,
            "height": 135,
            "samples": 6,
        },
    )
    _assert_healthy("after_render_1")

    # Op 2: GLB export
    e1 = workbench_client.post(
        "/api/export",
        json_body={"format": "glb", "output_name": temp_artifact_name("seq_rec.glb")},
        timeout=120.0,
    )
    assert e1.status == 200
    dl_glb = workbench_client.get(_normalize_url_path(e1.json()["download_url"]), timeout=60.0)
    assert dl_glb.status == 200 and parse_glb(dl_glb.body)["version"] == 2
    _assert_healthy("after_glb_export")

    # Op 3: .blend export
    e2 = workbench_client.post(
        "/api/export",
        json_body={"format": "blend", "output_name": temp_artifact_name("seq_rec.blend")},
        timeout=120.0,
    )
    assert e2.status == 200
    dl_blend = workbench_client.get(_normalize_url_path(e2.json()["download_url"]), timeout=60.0)
    assert dl_blend.status == 200 and verify_blend_magic(dl_blend.body)["valid"] is True
    _assert_healthy("after_blend_export")

    # Op 4: Controlled invalid render error (single-flight lock must release cleanly)
    bad = workbench_client.post(
        "/api/render",
        json_body={
            "camera": "E2E_NonExistent_Camera_999",
            "width": 160,
            "height": 90,
            "samples": 4,
        },
        timeout=60.0,
    )
    assert bad.status in (400, 404, 422), (
        f"Expected 400/404/422 for nonexistent camera render, got {bad.status}: {bad.text[:512]!r}"
    )
    _assert_healthy("after_controlled_error")

    # Op 5: Post-export & post-error Cycles preview render (neon_closeup)
    _render_via_workbench(
        workbench_client,
        {
            "camera": "neon_closeup",
            "preset": "preview",
            "width": 240,
            "height": 135,
            "samples": 6,
        },
    )
    _assert_healthy("final")
