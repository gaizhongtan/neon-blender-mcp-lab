"""Tier 3 Module 3A: Cross-feature pairwise E2E tests for Protocol, Scene & VFX.

STRICT OPAQUE-BOX INVARIANTS:
- Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
- Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
- Zero mocks/stubs/monkeypatches and ZERO vacuous test skips or expected-failure markers.
- All 16 tests carry `@pytest.mark.tier3` and trace `TEST_INFRA.md` §3.3 Module 3A verbatim.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import secrets
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AST_BYPASS_VECTORS,
    BENCH_BOUNDS,
    CAMERA_NAMED_PRESETS,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    MCP_TOOL_NAMES,
    PSU_POSITIONS,
    STATION_ORDER,
    STATION_SPACING_M,
    STATION_X,
    SUPPORTED_MCP_VERSIONS,
    BlenderDaemonHandle,
    BlenderTcpClient,
    BuiltLabSceneHandle,
    McpHttpServerHandle,
    McpStdioClient,
    McpStreamableHttpClient,
    ProtocolError,
    TempArtifactManager,
    check_neon_unlit,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    frame_mad,
    inspect_blend_file,
    is_mcp_error_result,
    parse_glb,
    parse_png_header,
    run_blender_background,
    sha256_file,
    verify_blend_magic,
)


# =============================================================================
# Module-Private Opaque-Box Utilities (100% Pure Stdlib Top-Level)
# =============================================================================


def _tool_ok_json(res: dict[str, Any], label: str) -> Any:
    """Assert an MCP tool result succeeded and return its parsed JSON payload."""
    assert not is_mcp_error_result(res), (
        f"MCP tool {label!r} returned error: {extract_mcp_tool_text(res) or res!r}"
    )
    try:
        return extract_mcp_tool_json(res)
    except (ValueError, TypeError):
        return {"raw_text": extract_mcp_tool_text(res)}


def _read_resource_payload(client: Any, uri: str) -> tuple[str, Any]:
    """Read an MCP resource (full JSON-RPC envelope) and return `(text, parsed_json_or_none)`."""
    resp = client.read_resource(uri, timeout=30.0)
    assert isinstance(resp, dict), f"Invalid read_resource envelope for {uri!r}: {resp!r}"
    assert "error" not in resp, f"read_resource({uri!r}) returned JSON-RPC error: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict), f"read_resource({uri!r}) missing result dict: {resp!r}"
    contents = result.get("contents")
    assert isinstance(contents, list) and len(contents) >= 1, (
        f"read_resource({uri!r}) returned empty contents: {resp!r}"
    )
    texts: list[str] = []
    for item in contents:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            texts.append(item["text"])
    combined = "\n".join(texts)
    parsed: Any = None
    if combined.strip():
        try:
            parsed = json.loads(combined)
        except json.JSONDecodeError:
            parsed = None
    return combined, parsed


def _exec_safe_bpy(client: Any, code: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Execute AST-safe Blender Python introspection via MCP and unwrap its dict result."""
    res = client.call_tool(
        "execute_blender_code",
        {"code": code, "timeout_sec": timeout},
        timeout=timeout + 20.0,
    )
    payload = _tool_ok_json(res, "execute_blender_code")
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    assert isinstance(payload, dict), f"Expected dict from execute_blender_code, got {payload!r}"
    return payload


def _quat_angle_deg(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Unsigned geodesic angle in degrees between two `(w, x, y, z)` quaternions."""
    n1 = math.sqrt(sum(float(v) * float(v) for v in q1))
    n2 = math.sqrt(sum(float(v) * float(v) for v in q2))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    dot = abs(sum((float(a) / n1) * (float(b) / n2) for a, b in zip(q1, q2)))
    dot = min(1.0, max(0.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _obj_rotation_delta_deg(sample_a: dict[str, Any], sample_b: dict[str, Any]) -> float:
    """Return max world/local quaternion rotation delta in degrees between two object samples."""
    w_deg = _quat_angle_deg(sample_a["world_quat"], sample_b["world_quat"])
    l_deg = _quat_angle_deg(sample_a["local_quat"], sample_b["local_quat"])
    return max(w_deg, l_deg)


def _render_preview_rgb(
    client: Any,
    *,
    output_name: str,
    width: int = 240,
    height: int = 135,
    samples: int = 6,
    camera: str | None = None,
    frame: int | None = None,
    glare: bool = True,
    timeout: float = 120.0,
) -> tuple[dict[str, Any], bytes, Any]:
    """Invoke MCP `render_preview`, validate PNG header & dimensions, and decode RGB array."""
    assert isinstance(output_name, str) and output_name.strip(), (
        f"render_preview requires an isolated temp_artifact_name output_name, got {output_name!r}"
    )
    args: dict[str, Any] = {
        "width": int(width),
        "height": int(height),
        "samples": int(samples),
        "engine": "CYCLES",
        "denoise": True,
        "glare": bool(glare),
        "return_image": True,
        "output_name": output_name,
    }
    if camera is not None:
        args["camera"] = camera
    if frame is not None:
        args["frame"] = int(frame)

    res = client.call_tool("render_preview", args, timeout=timeout)
    assert not is_mcp_error_result(res), (
        f"render_preview({args!r}) returned error: {extract_mcp_tool_text(res) or res!r}"
    )
    images = extract_mcp_images(res)
    assert len(images) >= 1, (
        f"render_preview did not return PNG ImageContent: {extract_mcp_tool_text(res) or res!r}"
    )
    mime, png_bytes = images[0]
    assert mime == "image/png", f"Expected image/png ImageContent, got {mime!r}"
    hdr = parse_png_header(png_bytes)
    assert hdr["valid"] is True
    assert hdr["width"] == int(width) and hdr["height"] == int(height), (
        f"Expected {width}x{height} preview PNG, got {hdr['width']}x{hdr['height']}"
    )
    return res, png_bytes, decode_image_rgb(png_bytes)


def _build_station_frame_probe_code(
    object_names: Sequence[str],
    frames: Sequence[int] | None = None,
    *,
    light_collections: Sequence[str] = (),
    aux_collections: Sequence[str] = (),
) -> str:
    """Build an AST-safe Blender Python probe snippet (zero getattr/hasattr/dunders/unsafe imports).

    When `frames` is provided, saves `scene.frame_current` and restores it in `finally:`.
    """
    obj_lit = json.dumps(list(object_names))
    frames_lit = json.dumps([int(f) for f in frames] if frames is not None else [])
    lcol_lit = json.dumps(list(light_collections))
    acol_lit = json.dumps(list(aux_collections))
    return f"""
import bpy
import math
import mathutils

OBJ_NAMES = {obj_lit}
FRAMES = {frames_lit}
LIGHT_COLS = {lcol_lit}
AUX_COLS = {acol_lit}
AUX_KEYWORDS = ("arc", "spark", "breakdown", "filament")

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

def _inspect_materials(obj):
    max_em = 0.0
    eff_em = 0.0
    em_linked = False
    linked_zero_count = 0
    linked_active_count = 0
    em_rgb = None
    has_trans = False
    ior = None
    roughness = None
    roughness_linked = False
    base_rgb = None
    base_linked = False
    node_types = []
    if obj.type != "MESH" or obj.data is None:
        return {{
            "max_emission": 0.0,
            "effective_emission": 0.0,
            "emission_linked": False,
            "emission_linked_zero": False,
            "emission_rgb": None,
            "has_transmission": False,
            "ior": None,
            "roughness": None,
            "roughness_linked": False,
            "base_rgb": None,
            "base_linked": False,
            "node_types": [],
        }}
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        for n in mat.node_tree.nodes:
            bid = n.bl_idname
            node_types.append(bid)
            em_sock = None
            if bid == "ShaderNodeEmission" and "Strength" in n.inputs:
                em_sock = n.inputs["Strength"]
            elif bid in ("ShaderNodeBsdfPrincipled", "ShaderNodeVolumePrincipled") and "Emission Strength" in n.inputs:
                em_sock = n.inputs["Emission Strength"]
            if em_sock is not None:
                val, linked = _eval_scalar_socket(em_sock, 0)
                raw_val = float(em_sock.default_value)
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
            if bid == "ShaderNodeEmission":
                if "Color" in n.inputs:
                    csock = n.inputs["Color"]
                    if not csock.is_linked:
                        cval = csock.default_value
                        em_rgb = [float(cval[0]), float(cval[1]), float(cval[2])]
            elif bid == "ShaderNodeBsdfPrincipled":
                if "Emission Color" in n.inputs:
                    csock = n.inputs["Emission Color"]
                    if not csock.is_linked:
                        cval = csock.default_value
                        if em_rgb is None and (float(cval[0]) + float(cval[1]) + float(cval[2]) > 0.01):
                            em_rgb = [float(cval[0]), float(cval[1]), float(cval[2])]
                if "Transmission Weight" in n.inputs:
                    tsock = n.inputs["Transmission Weight"]
                    if tsock.is_linked or float(tsock.default_value) > 0.05:
                        has_trans = True
                if "Transmission" in n.inputs:
                    tsock = n.inputs["Transmission"]
                    if tsock.is_linked or float(tsock.default_value) > 0.05:
                        has_trans = True
                if "IOR" in n.inputs:
                    ior = float(n.inputs["IOR"].default_value)
                if "Roughness" in n.inputs:
                    rsock = n.inputs["Roughness"]
                    if rsock.is_linked:
                        roughness_linked = True
                    else:
                        roughness = float(rsock.default_value)
                if "Base Color" in n.inputs:
                    bsock = n.inputs["Base Color"]
                    if bsock.is_linked:
                        base_linked = True
                    else:
                        bval = bsock.default_value
                        base_rgb = [float(bval[0]), float(bval[1]), float(bval[2])]
            elif bid == "ShaderNodeVolumePrincipled":
                if "Emission Color" in n.inputs:
                    csock = n.inputs["Emission Color"]
                    if not csock.is_linked and em_rgb is None:
                        cval = csock.default_value
                        if float(cval[0]) + float(cval[1]) + float(cval[2]) > 0.01:
                            em_rgb = [float(cval[0]), float(cval[1]), float(cval[2])]
            elif bid == "ShaderNodeBsdfGlass":
                has_trans = True
                if "IOR" in n.inputs:
                    ior = float(n.inputs["IOR"].default_value)
            elif bid == "ShaderNodeValToRGB":
                if em_rgb is None:
                    try:
                        best_rgb = None
                        best_lum = -1.0
                        for elem in n.color_ramp.elements:
                            ec = elem.color
                            lum = float(ec[0]) + float(ec[1]) + float(ec[2])
                            if lum > best_lum:
                                best_lum = lum
                                best_rgb = [float(ec[0]), float(ec[1]), float(ec[2])]
                        if best_rgb is not None and best_lum > 0.05:
                            em_rgb = best_rgb
                    except (AttributeError, IndexError, TypeError):
                        pass
    return {{
        "max_emission": float(max_em),
        "effective_emission": float(eff_em),
        "emission_linked": bool(em_linked),
        "emission_linked_zero": bool(
            em_linked and linked_zero_count > 0 and linked_active_count == 0 and eff_em <= 0.05
        ),
        "emission_rgb": em_rgb,
        "has_transmission": bool(has_trans),
        "ior": ior,
        "roughness": roughness,
        "roughness_linked": bool(roughness_linked),
        "base_rgb": base_rgb,
        "base_linked": bool(base_linked),
        "node_types": sorted(set(node_types)),
    }}

def _sample_object(obj):
    if obj is None:
        return {{"exists": False}}
    mw = obj.matrix_world
    loc = [float(v) for v in mw.translation]
    wq = mw.to_quaternion()
    lq = obj.rotation_euler.to_quaternion()
    corners = [mw @ mathutils.Vector(c) for c in obj.bound_box]
    bmin = [min(p[i] for p in corners) for i in range(3)] if corners else loc
    bmax = [max(p[i] for p in corners) for i in range(3)] if corners else loc
    sc = [float(s) for s in obj.scale]
    vcount = len(obj.data.vertices) if (obj.type == "MESH" and obj.data is not None) else 0
    mat_info = _inspect_materials(obj)
    out = {{
        "exists": True,
        "type": str(obj.type),
        "hide_render": bool(obj.hide_render),
        "hide_viewport": bool(obj.hide_viewport),
        "location": loc,
        "world_quat": [float(wq.w), float(wq.x), float(wq.y), float(wq.z)],
        "local_quat": [float(lq.w), float(lq.x), float(lq.y), float(lq.z)],
        "scale": sc,
        "max_scale": max(abs(s) for s in sc) if sc else 0.0,
        "dimensions": [float(d) for d in obj.dimensions],
        "world_bbox_min": bmin,
        "world_bbox_max": bmax,
        "vertex_count": int(vcount),
    }}
    out.update(mat_info)
    return out

def _sample_snapshot():
    bpy.context.view_layer.update()
    objs = {{}}
    for name in OBJ_NAMES:
        objs[name] = _sample_object(bpy.data.objects.get(name))
    lights = {{}}
    for cname in LIGHT_COLS:
        col = bpy.data.collections.get(cname)
        total = 0.0
        if col is not None:
            for o in col.all_objects:
                if o.type == "LIGHT" and o.data is not None and not o.hide_render:
                    total += float(o.data.energy)
        lights[cname] = float(total)
    aux = {{}}
    for cname in AUX_COLS:
        col = bpy.data.collections.get(cname)
        hits = {{}}
        if col is not None:
            for o in col.all_objects:
                lname = o.name.lower()
                if any(kw in lname for kw in AUX_KEYWORDS):
                    hits[o.name] = _sample_object(o)
        aux[cname] = hits
    return {{"objects": objs, "lights": lights, "aux": aux}}

scene = bpy.context.scene
if FRAMES:
    orig_frame = int(scene.frame_current)
    snapshots = {{}}
    try:
        for f in FRAMES:
            scene.frame_set(int(f))
            snapshots[str(int(f))] = _sample_snapshot()
    finally:
        scene.frame_set(orig_frame)
        bpy.context.view_layer.update()
    result = {{"frames": snapshots}}
else:
    result = _sample_snapshot()
"""


def _is_vfx_active(entry: dict[str, Any]) -> bool:
    """Return True iff a sampled VFX/plasma/flame/jewel object is actively emitting."""
    if not entry.get("exists"):
        return False
    if entry.get("hide_render"):
        return False
    if float(entry.get("max_scale", 0.0)) <= 0.02:
        return False
    if entry.get("emission_linked_zero"):
        return False
    if float(entry.get("max_emission", 0.0)) > 0.01:
        return True
    if entry.get("emission_linked") and not entry.get("emission_linked_zero"):
        return True
    return False


def _assert_tcp_auth_rejected(
    host: str,
    port: int,
    *,
    token: str | None,
    label: str,
) -> None:
    """Assert a pure-ASCII TCP `ping` with missing/wrong HMAC is strictly rejected."""
    client = BlenderTcpClient(host, port, token=token, timeout=15.0)
    try:
        resp = client.ping(timeout=15.0)
    except (ProtocolError, OSError):
        return
    assert resp.get("status") == "error", (
        f"Expected {label} TCP ping to be rejected, got {resp!r}"
    )
    if resp.get("error_code"):
        assert resp["error_code"] == "AUTH_FAILED", (
            f"Expected AUTH_FAILED for {label}, got {resp!r}"
        )


# =============================================================================
# 16 Tier 3 Cross-Feature Pairwise Tests (Module 3A)
# =============================================================================


@pytest.mark.tier3
def test_t3_f02_f04_stdio_mcp_drives_live_tcp_daemon_scene_build(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_mcp_stdio: Callable[..., McpStdioClient],
) -> None:
    """Features: F02 + F04 + F05 — MCP stdio server drives a live NUL-TCP Blender daemon to build, shade, and inspect scene objects."""
    daemon = spawn_blender_daemon()
    assert daemon.initial_ping.get("status") == "ok"
    assert (daemon.initial_ping.get("result") or {}).get("pong") is True

    mcp = spawn_mcp_stdio(
        host=daemon.host,
        port=daemon.port,
        safe_mode="1",
        protocol_version="2026-07-28",
        auto_initialize=True,
    )
    assert mcp.negotiated_version in SUPPORTED_MCP_VERSIONS, (
        f"Unexpected negotiated MCP protocol version: {mcp.negotiated_version!r}"
    )

    health = _tool_ok_json(mcp.call_tool("blender_health", {}), "blender_health")
    assert "5.2" in json.dumps(health), f"Expected Blender 5.2 in health: {health!r}"
    if isinstance(health, dict) and "connected" in health:
        assert health["connected"] is True

    _tool_ok_json(
        mcp.call_tool(
            "create_or_update_object",
            {
                "name": "T3_Stdio_Bench",
                "primitive": "CUBE",
                "location": [0.0, 0.0, -0.05],
                "scale": [0.8, 0.4, 0.05],
            },
        ),
        "create_or_update_object(T3_Stdio_Bench)",
    )
    _tool_ok_json(
        mcp.call_tool(
            "create_or_update_object",
            {
                "name": "T3_Stdio_Tube",
                "primitive": "CYLINDER",
                "location": [-0.2, 0.0, 0.25],
                "scale": [0.04, 0.04, 0.25],
            },
        ),
        "create_or_update_object(T3_Stdio_Tube)",
    )
    _tool_ok_json(
        mcp.call_tool(
            "set_material",
            {
                "object_name": "T3_Stdio_Tube",
                "material_name": "T3_Stdio_Violet",
                "base_color": [0.42, 0.30, 1.0, 1.0],
                "roughness": 0.2,
                "emission_color": [0.42, 0.30, 1.0],
                "emission_strength": 6.0,
            },
        ),
        "set_material(T3_Stdio_Tube)",
    )
    _tool_ok_json(
        mcp.call_tool(
            "set_camera_view",
            {
                "location": [0.0, -1.6, 0.55],
                "target": [0.0, 0.0, 0.2],
                "lens_mm": 50.0,
            },
        ),
        "set_camera_view",
    )

    tcp = daemon.new_client(timeout=60.0)
    tcp_info = tcp.command("get_scene_info", {"limit": 200})
    assert tcp_info.get("status") == "ok", f"Raw TCP get_scene_info failed: {tcp_info!r}"
    assert isinstance(tcp_info.get("duration_ms"), int) and tcp_info["duration_ms"] >= 0
    tcp_info_text = json.dumps(tcp_info)
    assert "T3_Stdio_Bench" in tcp_info_text
    assert "T3_Stdio_Tube" in tcp_info_text

    tcp_exec = tcp.execute(
        (
            "import bpy\n"
            "tube = bpy.data.objects.get('T3_Stdio_Tube')\n"
            "cam = bpy.context.scene.camera\n"
            "result = {\n"
            "  'tube_exists': tube is not None,\n"
            "  'tube_x': float(tube.matrix_world.translation.x) if tube else None,\n"
            "  'tube_mats': [m.name for m in tube.data.materials if m] if tube else [],\n"
            "  'cam_lens': float(cam.data.lens) if (cam and cam.data) else None,\n"
            "}\n"
        ),
        strict_json=True,
    )
    assert tcp_exec.get("status") == "ok", f"Raw TCP execute failed: {tcp_exec!r}"
    obs = tcp_exec["result"]
    assert obs["tube_exists"] is True
    assert abs(float(obs["tube_x"]) - (-0.2)) <= 0.02
    assert "T3_Stdio_Violet" in obs["tube_mats"]
    assert obs["cam_lens"] is not None and abs(float(obs["cam_lens"]) - 50.0) <= 0.5

    obj_info = _tool_ok_json(
        mcp.call_tool("get_object_info", {"name": "T3_Stdio_Tube"}),
        "get_object_info(T3_Stdio_Tube)",
    )
    obj_text = json.dumps(obj_info)
    assert "T3_Stdio_Tube" in obj_text
    assert "T3_Stdio_Violet" in obj_text

    mcp.assert_clean_stdout()


@pytest.mark.tier3
def test_t3_f02_f04_streamable_http_mcp_drives_live_tcp_daemon(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_mcp_http: Callable[..., McpHttpServerHandle],
) -> None:
    """Features: F02 + F04 + F05 — MCP Streamable HTTP (/mcp) server drives a live NUL-TCP Blender daemon while enforcing Origin checks."""
    daemon = spawn_blender_daemon()
    http_srv = spawn_mcp_http(
        blender_host=daemon.host,
        blender_port=daemon.port,
        safe_mode="1",
    )
    http_client = http_srv.new_client(timeout=60.0)

    try:
        init_resp = http_client.initialize(protocol_version="2026-07-28")
        assert init_resp.status == 200, (
            f"Streamable HTTP initialize failed: status={init_resp.status}, body={init_resp.raw_body[:512]!r}"
        )
        assert init_resp.json_rpc is not None and "result" in init_resp.json_rpc
        assert http_client.negotiated_version in SUPPORTED_MCP_VERSIONS

        tools = http_client.list_tools()
        tool_names = {t["name"] for t in tools if isinstance(t, dict) and "name" in t}
        assert set(MCP_TOOL_NAMES).issubset(tool_names), (
            f"Missing MCP tools over Streamable HTTP: {set(MCP_TOOL_NAMES) - tool_names}"
        )

        health = _tool_ok_json(http_client.call_tool("blender_health", {}), "blender_health")
        assert "5.2" in json.dumps(health)

        _tool_ok_json(
            http_client.call_tool(
                "create_or_update_object",
                {
                    "name": "T3_Http_Burner",
                    "primitive": "CYLINDER",
                    "location": [0.22, 0.0, 0.15],
                    "scale": [0.05, 0.05, 0.15],
                },
            ),
            "create_or_update_object(T3_Http_Burner)",
        )
        _tool_ok_json(
            http_client.call_tool(
                "set_material",
                {
                    "object_name": "T3_Http_Burner",
                    "material_name": "T3_Http_Brass",
                    "base_color": [0.85, 0.65, 0.25, 1.0],
                    "metallic": 0.95,
                    "roughness": 0.25,
                },
            ),
            "set_material(T3_Http_Burner)",
        )

        tcp = daemon.new_client(timeout=60.0)
        tcp_obj = tcp.command("get_object_info", {"name": "T3_Http_Burner"})
        assert tcp_obj.get("status") == "ok", f"TCP get_object_info failed: {tcp_obj!r}"

        tcp_exec = tcp.execute(
            (
                "import bpy\n"
                "obj = bpy.data.objects.get('T3_Http_Burner')\n"
                "result = {\n"
                "  'exists': obj is not None,\n"
                "  'x': float(obj.matrix_world.translation.x) if obj else None,\n"
                "  'mats': [m.name for m in obj.data.materials if m] if obj else [],\n"
                "}\n"
            ),
            strict_json=True,
        )
        assert tcp_exec.get("status") == "ok"
        obs = tcp_exec["result"]
        assert obs["exists"] is True
        assert abs(float(obs["x"]) - 0.22) <= 0.02
        assert "T3_Http_Brass" in obs["mats"]

        evil = http_client.post_raw(
            {"jsonrpc": "2.0", "id": 999, "method": "tools/list", "params": {}},
            origin="https://evil.example.com",
            timeout=15.0,
        )
        assert evil.status == 403, (
            f"Expected 403 on external Origin over /mcp, got status={evil.status}"
        )

        scene_info = _tool_ok_json(
            http_client.call_tool("get_scene_info", {"query": "T3_Http_Burner"}),
            "get_scene_info(T3_Http_Burner)",
        )
        assert "T3_Http_Burner" in json.dumps(scene_info)
    finally:
        try:
            http_client.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier3
def test_t3_f02_f06_hmac_auth_bridge_combined_with_ast_safe_mode(
    tmp_path: Path,
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_mcp_stdio: Callable[..., McpStdioClient],
) -> None:
    """Features: F02 + F06 — HMAC-SHA256 authenticated NUL-TCP bridge combines with MCP AST safe mode and Blender WeakSandboxForLLM."""
    secret_token = secrets.token_hex(24)
    token_file = tmp_path / "bridge.token"
    token_file.write_text(secret_token, encoding="utf-8")
    os.chmod(token_file, 0o600)

    daemon = spawn_blender_daemon(token_file=token_file)
    assert daemon.initial_ping.get("status") == "ok"
    assert (daemon.initial_ping.get("result") or {}).get("pong") is True

    _assert_tcp_auth_rejected(daemon.host, daemon.port, token=None, label="missing-auth")
    _assert_tcp_auth_rejected(
        daemon.host, daemon.port, token="wrong_" + secret_token, label="wrong-token"
    )

    good_auth = daemon.new_client(timeout=15.0)
    ping_ok = good_auth.ping(timeout=15.0)
    assert ping_ok.get("status") == "ok" and (ping_ok.get("result") or {}).get("pong") is True

    mcp = spawn_mcp_stdio(
        host=daemon.host,
        port=daemon.port,
        safe_mode="1",
        token_file=token_file,
        protocol_version="2026-07-28",
        auto_initialize=True,
    )

    safe_out = _exec_safe_bpy(
        mcp,
        "import bpy, math\nresult = {'val': round(math.sqrt(49), 1), 'scene': bpy.context.scene.name}",
    )
    assert float(safe_out["val"]) == 7.0
    assert isinstance(safe_out.get("scene"), str) and len(safe_out["scene"]) > 0

    bypass_subset = [
        ("import_os", "import os\nresult = os.getcwd()"),
        ("builtin_eval", "result = eval('1 + 1')"),
        ("dunder_subclasses", "result = ().__class__.__base__.__subclasses__()"),
        ("bpy_ops_script", "import bpy\nbpy.ops.script.python_file_run(filepath='/tmp/x.py')"),
    ]
    for vec_name, vec_code in bypass_subset:
        resp = mcp.call_tool_raw("execute_blender_code", {"code": vec_code}, timeout=30.0)
        assert is_mcp_error_result(resp), (
            f"AST safe mode failed to block {vec_name!r} over authenticated bridge: {resp!r}"
        )

    _tool_ok_json(
        mcp.call_tool(
            "create_or_update_object",
            {
                "name": "T3_Auth_Marker",
                "primitive": "CUBE",
                "location": [0.0, 0.0, 0.1],
            },
        ),
        "create_or_update_object(T3_Auth_Marker)",
    )
    marker_info = good_auth.command("get_object_info", {"name": "T3_Auth_Marker"})
    assert marker_info.get("status") == "ok"
    assert "T3_Auth_Marker" in json.dumps(marker_info)

    sb = good_auth.execute("import sys\nsys.exit(0)", strict_json=True, timeout=15.0)
    assert sb.get("status") == "error", (
        f"WeakSandboxForLLM failed to block sys.exit(0) over authenticated TCP: {sb!r}"
    )
    after_sb = good_auth.ping(timeout=15.0)
    assert after_sb.get("status") == "ok" and (after_sb.get("result") or {}).get("pong") is True

    mcp.assert_clean_stdout()


@pytest.mark.tier3
def test_t3_f03_f18_cli_fallback_exports_blend_and_renders_cycles_still(
    blender_bin: Path,
    project_root: Path,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F01 + F03 + F18 — Ephemeral headless Blender 5.2 CLI configures Cycles CPU + AgX - Punchy + CPU Compositor Fog Glow, saves a valid .blend, and renders a Cycles PNG still."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    blend_rel = temp_artifact_name("cli_fallback.blend")
    png_rel = temp_artifact_name("cli_fallback.png")
    blend_path = temp_artifact_name.path_for(blend_rel)
    png_path = temp_artifact_name.path_for(png_rel)

    build_script = f"""
import bpy, hashlib, mathutils

scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.use_adaptive_sampling = True
scene.cycles.samples = 8
try:
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass

scene.render.resolution_x = 320
scene.render.resolution_y = 180
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Punchy'

if hasattr(scene.render, 'compositor_device'):
    scene.render.compositor_device = 'CPU'
tree = bpy.data.node_groups.new('T3CliComp', 'CompositorNodeTree')
scene.compositing_node_group = tree
tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
rl = tree.nodes.new('CompositorNodeRLayers')
gl = tree.nodes.new('CompositorNodeGlare')
if 'Type' in gl.inputs:
    try:
        gl.inputs['Type'].default_value = 'FOG_GLOW'
    except Exception:
        gl.inputs['Type'].default_value = 'Fog Glow'
elif hasattr(gl, 'glare_type'):
    gl.glare_type = 'FOG_GLOW'
if 'Strength' in gl.inputs:
    gl.inputs['Strength'].default_value = 0.6
out = tree.nodes.new('NodeGroupOutput')
tree.links.new(rl.outputs['Image'], gl.inputs['Image'])
tree.links.new(gl.outputs['Image'], out.inputs[0])

if scene.world and scene.world.use_nodes and scene.world.node_tree:
    bg = scene.world.node_tree.nodes.get('Background')
    if bg and 'Color' in bg.inputs:
        bg.inputs['Color'].default_value = (0.01, 0.01, 0.02, 1.0)
        bg.inputs['Strength'].default_value = 0.2

bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=0.75, location=(0.0, 0.0, 0.0))
cyl = bpy.context.active_object
cyl.name = 'T3_Cli_Crimson_Tube'
mat = bpy.data.materials.new('T3_Cli_Crimson_Mat')
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
em = nt.nodes.new('ShaderNodeEmission')
em.inputs['Color'].default_value = (1.0, 0.14, 0.06, 1.0)
em.inputs['Strength'].default_value = 10.0
mo = nt.nodes.new('ShaderNodeOutputMaterial')
nt.links.new(em.outputs['Emission'], mo.inputs['Surface'])
cyl.data.materials.append(mat)

cam_data = bpy.data.cameras.new('T3_Cli_Cam')
cam_data.lens = 50.0
cam_obj = bpy.data.objects.new('T3_Cli_Cam', cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = (0.0, -2.2, 0.25)
direction = mathutils.Vector((0.0, 0.0, 0.0)) - cam_obj.location
cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam_obj

bpy.ops.wm.save_as_mainfile(filepath={str(blend_path)!r})
digest = hashlib.sha256(open({str(blend_path)!r}, 'rb').read()).hexdigest()
print('CLI_BLEND_SHA256=' + digest)
"""
    proc1 = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-expr", build_script],
        project_root=project_root,
        timeout=120.0,
    )
    assert proc1.returncode == 0, (
        f"Headless Blender CLI build failed (rc={proc1.returncode}):\n"
        f"stderr:\n{(proc1.stderr or '')[-2048:]}\nstdout:\n{(proc1.stdout or '')[-2048:]}"
    )
    assert blend_path.is_file(), f"CLI build did not save .blend at {blend_path}"
    magic = verify_blend_magic(blend_path)
    assert magic["valid"] is True, f"Invalid .blend header: {magic!r}"
    assert f"CLI_BLEND_SHA256={sha256_file(blend_path)}" in (proc1.stdout or "")

    meta = inspect_blend_file(blender_bin, blend_path, project_root=project_root, timeout=120.0)
    r = meta["render"]
    assert r["engine"] == "CYCLES"
    assert r["cycles_device"] == "CPU"
    assert r["use_adaptive_sampling"] is True
    assert r["view_transform"] == "AgX"
    assert r["look"] == "AgX - Punchy"
    assert r["compositor_device"] == "CPU"
    assert r["compositor_node_group"] is not None
    assert r["compositor_has_group_output"] is True
    assert r["compositor_has_image_output_socket"] is True
    assert any(
        "fog" in str(g.get("glare_type", "")).lower()
        for g in r["compositor_glare_nodes"]
    ), f"Expected Fog Glow glare node in compositor: {r['compositor_glare_nodes']!r}"

    render_script = f"""
import bpy
scene = bpy.context.scene
scene.render.filepath = {str(png_path)!r}
scene.render.image_settings.file_format = 'PNG'
bpy.ops.render.render(write_still=True)
"""
    proc2 = run_blender_background(
        blender_bin,
        ["--disable-autoexec", str(blend_path), "--python-expr", render_script],
        project_root=project_root,
        timeout=120.0,
    )
    assert proc2.returncode == 0, (
        f"Headless Blender CLI render failed (rc={proc2.returncode}):\n"
        f"stderr:\n{(proc2.stderr or '')[-2048:]}"
    )
    assert png_path.is_file(), f"CLI render did not write PNG at {png_path}"
    png_hdr = parse_png_header(png_path)
    assert png_hdr["valid"] is True
    assert png_hdr["width"] == 320 and png_hdr["height"] == 180
    stats = compute_roi_stats(decode_image_rgb(png_path))
    assert stats["max_luma"] > 40.0 and stats["luma_std"] > 2.0, (
        f"Rendered CLI Cycles still appears blank/flat: {stats!r}"
    )
    assert len(sha256_file(png_path)) == 64


@pytest.mark.tier3
def test_t3_f05_f08_f11_build_preset_triptych_unlit_neon_cross_station_state(
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F05 + F08 + F10 + F11 + F16 — build_elements_lab('triptych_unlit_neon') builds canonical 4-station grid, mirrored HV PSUs, active Argon/Carbon/Hydrogen, and clear unlit Neon glass."""
    build_res = mcp_stdio_client.call_tool(
        "build_elements_lab",
        {"preset": "triptych_unlit_neon", "reset_scene": True},
        timeout=180.0,
    )
    _tool_ok_json(build_res, "build_elements_lab(triptych_unlit_neon)")
    _tool_ok_json(mcp_stdio_client.call_tool("get_scene_info", {"limit": 500}), "get_scene_info")

    struct_code = """
import bpy
result = {
    "collections": [c.name for c in bpy.data.collections],
    "objects": [o.name for o in bpy.data.objects],
    "gas_plumbing_count": len(bpy.data.collections["Gas_Plumbing"].all_objects) if "Gas_Plumbing" in bpy.data.collections else 0,
}
"""
    inv = _exec_safe_bpy(mcp_stdio_client, struct_code)
    missing_cols = set(CANONICAL_COLLECTIONS) - set(inv["collections"])
    missing_objs = set(CANONICAL_OBJECTS) - set(inv["objects"])
    assert not missing_cols, f"Missing canonical collections: {sorted(missing_cols)}"
    assert not missing_objs, f"Missing canonical objects: {sorted(missing_objs)}"
    assert int(inv["gas_plumbing_count"]) >= 4, (
        f"Expected >= 4 objects in Gas_Plumbing, got {inv['gas_plumbing_count']}"
    )

    probe_objs = [
        "Argon_Tube_Glass",
        "Argon_Plasma_Core",
        "Carbon_Burner_Base",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Burner_Base",
        "Hydrogen_Flame_Plume",
        "Neon_Tube_Glass",
        "Neon_Plasma_Core",
        "PSU_Argon_G5000",
        "PSU_Neon_G5000",
        "PSU_Argon_Jewel",
        "PSU_Neon_Jewel",
    ]
    snap = _exec_safe_bpy(
        mcp_stdio_client,
        _build_station_frame_probe_code(
            probe_objs,
            light_collections=("Station_Argon", "Station_Neon", "HV_Power_Supplies"),
        ),
    )
    objs = snap["objects"]

    def _cx(name: str) -> float:
        o = objs[name]
        return 0.5 * (float(o["world_bbox_min"][0]) + float(o["world_bbox_max"][0]))

    station_xs = {
        "argon": _cx("Argon_Tube_Glass"),
        "carbon": _cx("Carbon_Burner_Base"),
        "hydrogen": _cx("Hydrogen_Burner_Base"),
        "neon": _cx("Neon_Tube_Glass"),
    }
    ordered_xs = [station_xs[s] for s in STATION_ORDER]
    assert ordered_xs[0] < ordered_xs[1] < ordered_xs[2] < ordered_xs[3], (
        f"Station X order not strictly monotonic: {station_xs!r}"
    )
    for st in STATION_ORDER:
        assert abs(station_xs[st] - STATION_X[st]) <= 0.03, (
            f"Station {st} X={station_xs[st]:.4f} deviates from {STATION_X[st]}"
        )
    for i in range(3):
        spacing = ordered_xs[i + 1] - ordered_xs[i]
        assert abs(spacing - STATION_SPACING_M) <= 0.03, (
            f"Adjacent station spacing[{i}]={spacing:.4f} deviates from {STATION_SPACING_M}"
        )

    assert abs(_cx("PSU_Argon_G5000") - PSU_POSITIONS["argon"][0]) <= 0.05
    assert abs(_cx("PSU_Neon_G5000") - PSU_POSITIONS["neon"][0]) <= 0.05

    ne_glass = objs["Neon_Tube_Glass"]
    assert ne_glass["exists"] and not ne_glass["hide_render"] and ne_glass["vertex_count"] > 0
    assert ne_glass["has_transmission"] is True, (
        f"Neon_Tube_Glass missing borosilicate transmission: {ne_glass!r}"
    )
    if ne_glass["ior"] is not None:
        assert 1.40 <= float(ne_glass["ior"]) <= 1.56, f"Unexpected glass IOR: {ne_glass['ior']}"

    for active_name in (
        "Argon_Plasma_Core",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
    ):
        assert _is_vfx_active(objs[active_name]), (
            f"Expected {active_name} active in triptych_unlit_neon: {objs[active_name]!r}"
        )
    assert not _is_vfx_active(objs["Neon_Plasma_Core"]), (
        f"Expected Neon_Plasma_Core OFF in triptych_unlit_neon: {objs['Neon_Plasma_Core']!r}"
    )

    ar_j = objs["PSU_Argon_Jewel"]
    ne_j = objs["PSU_Neon_Jewel"]
    assert _is_vfx_active(ar_j) and (
        not _is_vfx_active(ne_j)
        or float(ar_j["max_emission"]) > float(ne_j["max_emission"]) + 0.05
    ), f"Expected Argon PSU jewel brighter than unlit Neon jewel: ar={ar_j!r}, ne={ne_j!r}"

    _tool_ok_json(
        mcp_stdio_client.call_tool("set_camera_view", {"preset": "triptych_maxres"}),
        "set_camera_view(triptych_maxres)",
    )
    _, _, rgb = _render_preview_rgb(
        mcp_stdio_client,
        width=320,
        height=180,
        samples=8,
        output_name=temp_artifact_name("t3_triptych_unlit_neon.png"),
    )
    unlit_chk = check_neon_unlit(rgb)
    assert unlit_chk["passed"], f"triptych_unlit_neon Neon check failed: {unlit_chk['reason']}"

    left_center = compute_roi_stats(rgb, 0.05, 0.08, 0.68, 0.80)
    assert left_center["color_ratios"]["orange"] >= 0.005, (
        f"Expected active Carbon orange flame in triptych render: {left_center['color_ratios']!r}"
    )
    assert left_center["bright_pixel_ratio"] >= 0.005


@pytest.mark.tier3
def test_t3_f05_f13_f16_toggle_argon_and_neon_independently_no_crosstalk(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F05 + F11 + F13 + F16 — Independent Argon and Neon toggles via configure_element_station exhibit zero electrical, PSU, or visual crosstalk."""
    _ = mutable_lab_scene
    _tool_ok_json(
        mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}),
        "set_camera_view(hero_wide)",
    )

    probe_objs = [
        "Argon_Tube_Glass",
        "Argon_Plasma_Core",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
        "Neon_Tube_Glass",
        "Neon_Plasma_Core",
    ]

    # Phase A: Argon ON, Neon OFF
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "argon", "enabled": True, "intensity": 1.2, "voltage_kv": 5.0},
            timeout=60.0,
        ),
        "configure_element_station(argon=ON)",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "neon", "enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
            timeout=60.0,
        ),
        "configure_element_station(neon=OFF)",
    )
    snap_a = _exec_safe_bpy(mcp_stdio_client, _build_station_frame_probe_code(probe_objs))
    oa = snap_a["objects"]
    assert _is_vfx_active(oa["Argon_Plasma_Core"]), f"Argon should be ON: {oa['Argon_Plasma_Core']!r}"
    assert not _is_vfx_active(oa["Neon_Plasma_Core"]), f"Neon should be OFF: {oa['Neon_Plasma_Core']!r}"
    assert not oa["Neon_Tube_Glass"]["hide_render"], "Neon glass must remain visible when OFF"
    assert _is_vfx_active(oa["Carbon_Flame_Plume"]), "Carbon must remain unaffected"
    assert _is_vfx_active(oa["Hydrogen_Flame_Plume"]), "Hydrogen must remain unaffected"

    _, _, rgb_a = _render_preview_rgb(
        mcp_stdio_client,
        width=240,
        height=135,
        samples=6,
        output_name=temp_artifact_name("t3_ar_on_ne_off.png"),
    )
    ar_a = compute_roi_stats(rgb_a, 0.05, 0.08, 0.35, 0.78)
    ne_a = compute_roi_stats(rgb_a, 0.65, 0.08, 0.95, 0.78)
    mid_a = compute_roi_stats(rgb_a, 0.32, 0.08, 0.68, 0.75)
    ar_a_vb = ar_a["color_ratios"]["violet"] + ar_a["color_ratios"]["blue"]
    assert ar_a_vb >= 0.006, f"Phase A Argon violet/blue too weak: {ar_a['color_ratios']!r}"
    assert ne_a["color_ratios"]["crimson"] < 0.008, (
        f"Phase A unlit Neon leaked crimson: {ne_a['color_ratios']!r}"
    )

    # Phase B: Argon OFF, Neon ON
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "argon", "enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
            timeout=60.0,
        ),
        "configure_element_station(argon=OFF)",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "neon", "enabled": True, "intensity": 1.2, "voltage_kv": 5.0},
            timeout=60.0,
        ),
        "configure_element_station(neon=ON)",
    )
    snap_b = _exec_safe_bpy(mcp_stdio_client, _build_station_frame_probe_code(probe_objs))
    ob = snap_b["objects"]
    assert not _is_vfx_active(ob["Argon_Plasma_Core"]), f"Argon should be OFF: {ob['Argon_Plasma_Core']!r}"
    assert not ob["Argon_Tube_Glass"]["hide_render"], "Argon glass must remain visible when OFF"
    assert _is_vfx_active(ob["Neon_Plasma_Core"]), f"Neon should be ON: {ob['Neon_Plasma_Core']!r}"
    assert _is_vfx_active(ob["Carbon_Flame_Plume"]), "Carbon must remain unaffected in Phase B"
    assert _is_vfx_active(ob["Hydrogen_Flame_Plume"]), "Hydrogen must remain unaffected in Phase B"

    _, _, rgb_b = _render_preview_rgb(
        mcp_stdio_client,
        width=240,
        height=135,
        samples=6,
        output_name=temp_artifact_name("t3_ar_off_ne_on.png"),
    )
    ar_b = compute_roi_stats(rgb_b, 0.05, 0.08, 0.35, 0.78)
    ne_b = compute_roi_stats(rgb_b, 0.65, 0.08, 0.95, 0.78)
    mid_b = compute_roi_stats(rgb_b, 0.32, 0.08, 0.68, 0.75)

    ar_b_vb = ar_b["color_ratios"]["violet"] + ar_b["color_ratios"]["blue"]
    assert ar_b_vb < ar_a_vb * 0.5 or ar_b_vb < 0.004, (
        f"Phase B Argon did not extinguish cleanly: before={ar_a_vb:.4f}, after={ar_b_vb:.4f}"
    )
    assert ne_b["color_ratios"]["crimson"] >= 0.008, (
        f"Phase B Neon crimson too weak: {ne_b['color_ratios']!r}"
    )
    assert ne_b["color_ratios"]["crimson"] > ne_a["color_ratios"]["crimson"] * 2.5 + 0.005, (
        f"Phase B Neon crimson did not surge over unlit Phase A: {ne_a['color_ratios']['crimson']:.4f} -> {ne_b['color_ratios']['crimson']:.4f}"
    )
    assert ne_b["color_ratios"]["crimson"] > ne_b["color_ratios"]["magenta"] * 2.0, (
        f"Phase B Neon drifted toward magenta: {ne_b['color_ratios']!r}"
    )
    assert mid_a["bright_pixel_ratio"] >= 0.004 and mid_b["bright_pixel_ratio"] >= 0.004, (
        f"Central burners lost illumination across Argon/Neon toggles: mid_a={mid_a['bright_pixel_ratio']:.4f}, mid_b={mid_b['bright_pixel_ratio']:.4f}"
    )


@pytest.mark.tier3
def test_t3_f05_f14_f15_toggle_carbon_and_hydrogen_flames_with_render_diff(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F05 + F14 + F15 + F18 — Independently toggling Carbon and Hydrogen Bunsen flames yields isolated datablock updates and measurable Cycles render diffs."""
    _ = mutable_lab_scene
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "set_camera_view",
            {"location": [0.0, -0.82, 0.24], "target": [0.0, 0.0, 0.22], "lens_mm": 50.0},
        ),
        "set_camera_view(central_burners)",
    )

    flame_objs = [
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Vortex",
        "Hydrogen_Flame_Plume",
    ]
    c_roi = (0.05, 0.05, 0.50, 0.85)
    h_roi = (0.50, 0.05, 0.95, 0.85)

    # State 1: Both ON
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "carbon", "enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
            timeout=60.0,
        ),
        "configure_element_station(carbon=ON)",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "hydrogen", "enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
            timeout=60.0,
        ),
        "configure_element_station(hydrogen=ON)",
    )
    _, _, rgb_both = _render_preview_rgb(
        mcp_stdio_client,
        width=320,
        height=180,
        samples=8,
        output_name=temp_artifact_name("t3_flames_both.png"),
    )
    c_both = compute_roi_stats(rgb_both, *c_roi)
    h_both = compute_roi_stats(rgb_both, *h_roi)
    assert c_both["color_ratios"]["orange"] >= 0.008 and c_both["max_rgb"][0] >= 150.0, (
        f"State 1 Carbon orange flame missing: {c_both!r}"
    )
    assert h_both["color_ratios"]["blue"] >= 0.0015 and h_both["max_rgb"][2] >= 70.0, (
        f"State 1 Hydrogen pale-blue flame missing: {h_both!r}"
    )
    assert h_both["mean_luma"] < c_both["mean_luma"], (
        f"Expected Hydrogen dimmer than Carbon: H={h_both['mean_luma']:.2f}, C={c_both['mean_luma']:.2f}"
    )

    # State 2: Carbon OFF, Hydrogen ON
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "carbon", "enabled": False, "intensity": 0.0},
            timeout=60.0,
        ),
        "configure_element_station(carbon=OFF)",
    )
    snap_h = _exec_safe_bpy(mcp_stdio_client, _build_station_frame_probe_code(flame_objs))
    oh = snap_h["objects"]
    assert not _is_vfx_active(oh["Carbon_Flame_Cone"]), f"Carbon cone still active: {oh['Carbon_Flame_Cone']!r}"
    assert not _is_vfx_active(oh["Carbon_Flame_Plume"]), f"Carbon plume still active: {oh['Carbon_Flame_Plume']!r}"
    assert _is_vfx_active(oh["Hydrogen_Flame_Plume"]), f"Hydrogen plume dropped when Carbon turned off: {oh['Hydrogen_Flame_Plume']!r}"

    _, _, rgb_h_only = _render_preview_rgb(
        mcp_stdio_client,
        width=320,
        height=180,
        samples=8,
        output_name=temp_artifact_name("t3_flames_h_only.png"),
    )
    assert frame_mad(rgb_both, rgb_h_only) > 2.0, "Turning Carbon OFF produced negligible render diff"
    c_honly = compute_roi_stats(rgb_h_only, *c_roi)
    h_honly = compute_roi_stats(rgb_h_only, *h_roi)
    assert c_honly["color_ratios"]["orange"] < c_both["color_ratios"]["orange"] * 0.35, (
        f"Carbon orange did not drop when OFF: {c_both['color_ratios']['orange']:.4f} -> {c_honly['color_ratios']['orange']:.4f}"
    )
    assert c_honly["mean_luma"] < c_both["mean_luma"] * 0.65
    assert h_honly["color_ratios"]["blue"] >= 0.0015 and h_honly["max_rgb"][2] >= 70.0, (
        f"Hydrogen blue flame vanished when Carbon turned OFF: {h_honly!r}"
    )

    # State 3: Carbon ON, Hydrogen OFF
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "carbon", "enabled": True, "intensity": 1.0},
            timeout=60.0,
        ),
        "configure_element_station(carbon=ON_again)",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "hydrogen", "enabled": False, "intensity": 0.0},
            timeout=60.0,
        ),
        "configure_element_station(hydrogen=OFF)",
    )
    snap_c = _exec_safe_bpy(mcp_stdio_client, _build_station_frame_probe_code(flame_objs))
    oc = snap_c["objects"]
    assert _is_vfx_active(oc["Carbon_Flame_Plume"]), f"Carbon failed to re-ignite: {oc['Carbon_Flame_Plume']!r}"
    assert not _is_vfx_active(oc["Hydrogen_Flame_Plume"]), f"Hydrogen plume still active: {oc['Hydrogen_Flame_Plume']!r}"
    assert not _is_vfx_active(oc["Hydrogen_Flame_Vortex"]), f"Hydrogen vortex still active: {oc['Hydrogen_Flame_Vortex']!r}"

    _, _, rgb_c_only = _render_preview_rgb(
        mcp_stdio_client,
        width=320,
        height=180,
        samples=8,
        output_name=temp_artifact_name("t3_flames_c_only.png"),
    )
    assert frame_mad(rgb_h_only, rgb_c_only) > 2.0
    assert frame_mad(rgb_both, rgb_c_only) > 0.3, (
        "Turning Hydrogen OFF produced no measurable diff vs both-ON render"
    )
    c_conly = compute_roi_stats(rgb_c_only, *c_roi)
    h_conly = compute_roi_stats(rgb_c_only, *h_roi)
    assert c_conly["color_ratios"]["orange"] >= 0.008
    assert h_conly["color_ratios"]["blue"] < h_honly["color_ratios"]["blue"] * 0.45, (
        f"Hydrogen blue did not extinguish when OFF: {h_honly['color_ratios']['blue']:.4f} -> {h_conly['color_ratios']['blue']:.4f}"
    )


@pytest.mark.tier3
def test_t3_f07_f13_f16_dark_bench_captures_distinct_violet_and_crimson_reflections(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F07 + F13 + F16 + F18 — Dark satin-matte epoxy benchtop reflects distinct Argon blue-violet and Neon crimson specular light under Cycles CPU."""
    _ = mutable_lab_scene
    snap = _exec_safe_bpy(mcp_stdio_client, _build_station_frame_probe_code(["Bench_Top"]))
    bench = snap["objects"]["Bench_Top"]
    assert bench["exists"] is True
    assert abs(float(bench["world_bbox_max"][2]) - BENCH_BOUNDS["z_top"]) <= 0.005, (
        f"Bench_Top Z_max={bench['world_bbox_max'][2]:.4f} deviates from 0.0"
    )
    width = float(bench["world_bbox_max"][0]) - float(bench["world_bbox_min"][0])
    depth = float(bench["world_bbox_max"][1]) - float(bench["world_bbox_min"][1])
    assert abs(width - BENCH_BOUNDS["width_m"]) <= 0.05, f"Unexpected bench width: {width:.3f}m"
    assert abs(depth - BENCH_BOUNDS["depth_m"]) <= 0.05, f"Unexpected bench depth: {depth:.3f}m"

    if not bench["base_linked"] and bench["base_rgb"] is not None:
        mean_base = sum(bench["base_rgb"]) / 3.0
        assert mean_base < 0.25, f"Bench_Top base color too bright for dark epoxy: {bench['base_rgb']!r}"
    if not bench["roughness_linked"] and bench["roughness"] is not None:
        assert 0.05 <= float(bench["roughness"]) <= 0.65, (
            f"Bench_Top roughness={bench['roughness']} outside satin-matte [0.05, 0.65]"
        )

    _tool_ok_json(
        mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}),
        "set_camera_view(hero_wide)",
    )
    _, _, rgb = _render_preview_rgb(
        mcp_stdio_client,
        width=320,
        height=180,
        samples=12,
        glare=True,
        output_name=temp_artifact_name("t3_bench_reflections.png"),
    )

    bench_all = compute_roi_stats(rgb, 0.05, 0.70, 0.95, 0.97)
    assert bench_all["mean_luma"] < 85.0, f"Bench reflection band too bright: {bench_all['mean_luma']:.1f}"
    assert bench_all["p95_luma"] >= 10.0, f"Bench reflection band lacks specular bounce: p95={bench_all['p95_luma']:.1f}"

    b_ar = compute_roi_stats(rgb, 0.06, 0.70, 0.34, 0.97)
    b_ne = compute_roi_stats(rgb, 0.66, 0.70, 0.94, 0.97)

    assert b_ar["max_rgb"][2] >= 35.0 and (
        (b_ar["color_ratios"]["violet"] + b_ar["color_ratios"]["blue"]) >= 0.0015
        or b_ar["mean_rgb"][2] >= b_ar["mean_rgb"][0] * 0.92
    ), f"Argon bench zone lacks cool violet/blue specular spill: {b_ar!r}"

    assert b_ne["max_rgb"][0] >= 35.0, f"Neon bench zone lacks red specular spill: {b_ne!r}"
    assert b_ne["mean_rgb"][0] > b_ne["mean_rgb"][2] * 1.15, (
        f"Neon bench reflection not red-dominant over blue: mean_rgb={b_ne['mean_rgb']!r}"
    )
    assert b_ne["mean_rgb"][0] > b_ne["mean_rgb"][1] * 1.08, (
        f"Neon bench reflection not red-dominant over green: mean_rgb={b_ne['mean_rgb']!r}"
    )

    ar_b_over_r = b_ar["mean_rgb"][2] / max(b_ar["mean_rgb"][0], 1.0)
    ne_b_over_r = b_ne["mean_rgb"][2] / max(b_ne["mean_rgb"][0], 1.0)
    assert ar_b_over_r > ne_b_over_r * 1.25, (
        f"Insufficient Argon vs Neon chromatic bench reflection contrast: "
        f"ar_B/R={ar_b_over_r:.3f}, ne_B/R={ne_b_over_r:.3f}"
    )


@pytest.mark.tier3
def test_t3_f08_f09_f14_carbon_valve_knob_and_flame_coupled_in_act2(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Features: F08 + F09 + F14 + F17 — Act 2 choreography couples Carbon rear GAS valve 90 deg CCW turn, Tirrill needle knob 35 deg CCW turn, 5-frame ignition pause, and C2/soot flame eruption."""
    _ = animated_lab_scene
    probe_objs = [
        "Carbon_Valve_Handle",
        "Carbon_Needle_Knob",
        "Carbon_Burner_Base",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Valve_Handle",
    ]
    data = _exec_safe_bpy(
        mcp_stdio_client,
        _build_station_frame_probe_code(
            probe_objs,
            frames=[180, 212, 241, 244, 258, 285],
            light_collections=("Station_Carbon",),
        ),
    )
    fr = data["frames"]

    base_180 = fr["180"]["objects"]["Carbon_Burner_Base"]
    assert base_180["exists"] is True
    assert float(base_180["world_bbox_min"][2]) >= -0.005, (
        f"Carbon_Burner_Base sunk below bench: z_min={base_180['world_bbox_min'][2]:.4f}"
    )

    valve_delta_212 = _obj_rotation_delta_deg(
        fr["180"]["objects"]["Carbon_Valve_Handle"],
        fr["212"]["objects"]["Carbon_Valve_Handle"],
    )
    valve_delta_258 = _obj_rotation_delta_deg(
        fr["180"]["objects"]["Carbon_Valve_Handle"],
        fr["258"]["objects"]["Carbon_Valve_Handle"],
    )
    assert 70.0 <= valve_delta_212 <= 110.0, (
        f"Carbon GAS valve rotation f180->f212={valve_delta_212:.1f} deg outside 90 +/- 20 deg"
    )
    assert 70.0 <= valve_delta_258 <= 110.0, (
        f"Carbon GAS valve did not remain open at f258: delta={valve_delta_258:.1f} deg"
    )

    knob_212_241 = _obj_rotation_delta_deg(
        fr["212"]["objects"]["Carbon_Needle_Knob"],
        fr["241"]["objects"]["Carbon_Needle_Knob"],
    )
    knob_180_241 = _obj_rotation_delta_deg(
        fr["180"]["objects"]["Carbon_Needle_Knob"],
        fr["241"]["objects"]["Carbon_Needle_Knob"],
    )
    assert (20.0 <= knob_212_241 <= 50.0) or (20.0 <= knob_180_241 <= 50.0), (
        f"Carbon needle knob turn outside 35 +/- 15 deg: d(212->241)={knob_212_241:.1f}, "
        f"d(180->241)={knob_180_241:.1f}"
    )

    for pre_f in ("180", "212", "244"):
        assert not _is_vfx_active(fr[pre_f]["objects"]["Carbon_Flame_Cone"]), (
            f"Carbon_Flame_Cone ignited prematurely at f={pre_f}: {fr[pre_f]['objects']['Carbon_Flame_Cone']!r}"
        )
        assert not _is_vfx_active(fr[pre_f]["objects"]["Carbon_Flame_Plume"]), (
            f"Carbon_Flame_Plume ignited prematurely at f={pre_f}: {fr[pre_f]['objects']['Carbon_Flame_Plume']!r}"
        )

    for lit_f in ("258", "285"):
        assert _is_vfx_active(fr[lit_f]["objects"]["Carbon_Flame_Cone"]), (
            f"Carbon_Flame_Cone not active at f={lit_f}: {fr[lit_f]['objects']['Carbon_Flame_Cone']!r}"
        )
        assert _is_vfx_active(fr[lit_f]["objects"]["Carbon_Flame_Plume"]), (
            f"Carbon_Flame_Plume not active at f={lit_f}: {fr[lit_f]['objects']['Carbon_Flame_Plume']!r}"
        )

    h_valve_drift = _obj_rotation_delta_deg(
        fr["180"]["objects"]["Hydrogen_Valve_Handle"],
        fr["285"]["objects"]["Hydrogen_Valve_Handle"],
    )
    assert h_valve_drift < 5.0, (
        f"Hydrogen valve moved prematurely during Act 2: delta={h_valve_drift:.2f} deg"
    )


@pytest.mark.tier3
def test_t3_f08_f09_f15_hydrogen_valve_collar_vortex_and_flame_coupled_in_act3(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Features: F08 + F09 + F15 + F17 — Act 3 choreography couples Hydrogen rear GAS valve 90 deg CCW turn, Tirrill burner collar geometry, f405 starting vortex puff, and slender pale-blue flame."""
    _ = animated_lab_scene
    col_check = _exec_safe_bpy(
        mcp_stdio_client,
        (
            "import bpy\n"
            "col = bpy.data.collections.get('Station_Hydrogen')\n"
            "meshes = [o.name for o in col.all_objects if o.type == 'MESH'] if col else []\n"
            "result = {'mesh_count': len(meshes), 'meshes': meshes}\n"
        ),
    )
    assert int(col_check["mesh_count"]) >= 3, (
        f"Station_Hydrogen expected Tirrill burner + flame mesh sub-parts, got {col_check!r}"
    )

    probe_objs = [
        "Hydrogen_Valve_Handle",
        "Hydrogen_Burner_Base",
        "Hydrogen_Flame_Vortex",
        "Hydrogen_Flame_Plume",
        "Carbon_Flame_Plume",
        "Neon_Plasma_Core",
    ]
    data = _exec_safe_bpy(
        mcp_stdio_client,
        _build_station_frame_probe_code(
            probe_objs,
            frames=[340, 369, 390, 405, 440],
            light_collections=("Station_Hydrogen",),
        ),
    )
    fr = data["frames"]

    h_base = fr["340"]["objects"]["Hydrogen_Burner_Base"]
    h_base_x = 0.5 * (float(h_base["world_bbox_min"][0]) + float(h_base["world_bbox_max"][0]))
    assert abs(h_base_x - STATION_X["hydrogen"]) <= 0.03

    valve_369 = _obj_rotation_delta_deg(
        fr["340"]["objects"]["Hydrogen_Valve_Handle"],
        fr["369"]["objects"]["Hydrogen_Valve_Handle"],
    )
    valve_440 = _obj_rotation_delta_deg(
        fr["340"]["objects"]["Hydrogen_Valve_Handle"],
        fr["440"]["objects"]["Hydrogen_Valve_Handle"],
    )
    assert 70.0 <= valve_369 <= 110.0, (
        f"Hydrogen GAS valve rotation f340->f369={valve_369:.1f} deg outside 90 +/- 20 deg"
    )
    assert 70.0 <= valve_440 <= 110.0, (
        f"Hydrogen GAS valve did not remain open at f440: delta={valve_440:.1f} deg"
    )

    for pre_f in ("340", "390"):
        assert not _is_vfx_active(fr[pre_f]["objects"]["Hydrogen_Flame_Vortex"]), (
            f"Hydrogen_Flame_Vortex active before ignition at f={pre_f}"
        )
        assert not _is_vfx_active(fr[pre_f]["objects"]["Hydrogen_Flame_Plume"]), (
            f"Hydrogen_Flame_Plume active before ignition at f={pre_f}"
        )

    vortex_405 = fr["405"]["objects"]["Hydrogen_Flame_Vortex"]
    assert _is_vfx_active(vortex_405), (
        f"Hydrogen_Flame_Vortex not active at f405 starting puff: {vortex_405!r}"
    )

    plume_440 = fr["440"]["objects"]["Hydrogen_Flame_Plume"]
    vortex_440 = fr["440"]["objects"]["Hydrogen_Flame_Vortex"]
    assert _is_vfx_active(plume_440), (
        f"Hydrogen_Flame_Plume not active at steady-state f440: {plume_440!r}"
    )
    vortex_dissipated = (
        (not _is_vfx_active(vortex_440))
        or float(vortex_440["max_scale"]) < float(vortex_405["max_scale"]) * 0.5
        or (
            float(vortex_405["max_emission"]) > 0.05
            and float(vortex_440["max_emission"]) < float(vortex_405["max_emission"]) * 0.5
        )
    )
    assert vortex_dissipated, (
        f"Hydrogen_Flame_Vortex did not dissipate by f440: f405={vortex_405!r}, f440={vortex_440!r}"
    )

    c_plume_440 = fr["440"]["objects"]["Carbon_Flame_Plume"]
    h_width = max(float(plume_440["dimensions"][0]), float(plume_440["dimensions"][1]))
    c_width = max(float(c_plume_440["dimensions"][0]), float(c_plume_440["dimensions"][1]))
    assert h_width < c_width, (
        f"Hydrogen flame expected narrower than Carbon at f440: H={h_width:.4f}m, C={c_width:.4f}m"
    )

    assert _is_vfx_active(c_plume_440), "Carbon flame must remain active at S14 f440"
    assert not _is_vfx_active(fr["440"]["objects"]["Neon_Plasma_Core"]), (
        "Neon plasma must remain unlit at S14 f440"
    )


@pytest.mark.tier3
def test_t3_f10_f11_f13_argon_psu_toggle_jewel_breakdown_and_plasma_act1(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Features: F10 + F11 + F13 + F17 — Act 1 choreography couples Left G-5000 PSU toggle flip and amethyst jewel with Argon breakdown spark (f080) and steady striated violet plasma (f130)."""
    _ = animated_lab_scene
    probe_objs = [
        "PSU_Argon_Toggle",
        "PSU_Argon_Jewel",
        "Argon_Tube_Glass",
        "Argon_Plasma_Core",
        "PSU_Neon_Toggle",
        "Neon_Plasma_Core",
    ]
    data = _exec_safe_bpy(
        mcp_stdio_client,
        _build_station_frame_probe_code(
            probe_objs,
            frames=[45, 72, 80, 130],
            light_collections=("Station_Argon", "HV_Power_Supplies"),
            aux_collections=("Station_Argon",),
        ),
    )
    fr = data["frames"]

    toggle_72 = _obj_rotation_delta_deg(
        fr["45"]["objects"]["PSU_Argon_Toggle"],
        fr["72"]["objects"]["PSU_Argon_Toggle"],
    )
    toggle_130 = _obj_rotation_delta_deg(
        fr["45"]["objects"]["PSU_Argon_Toggle"],
        fr["130"]["objects"]["PSU_Argon_Toggle"],
    )
    assert 15.0 <= toggle_72 <= 120.0, (
        f"Left PSU toggle flip f45->f72={toggle_72:.1f} deg outside [15, 120]"
    )
    assert 15.0 <= toggle_130 <= 120.0, (
        f"Left PSU toggle did not stay flipped at f130: delta={toggle_130:.1f} deg"
    )

    j_45 = fr["45"]["objects"]["PSU_Argon_Jewel"]
    j_72 = fr["72"]["objects"]["PSU_Argon_Jewel"]
    j_130 = fr["130"]["objects"]["PSU_Argon_Jewel"]
    jewel_lit_72 = (
        float(j_72["max_emission"]) > float(j_45["max_emission"]) + 0.05
        or (not _is_vfx_active(j_45) and _is_vfx_active(j_72))
    )
    jewel_lit_130 = (
        float(j_130["max_emission"]) > float(j_45["max_emission"]) + 0.05
        or (not _is_vfx_active(j_45) and _is_vfx_active(j_130))
    )
    assert jewel_lit_72 and jewel_lit_130, (
        f"Left PSU amethyst jewel did not light up f45->f72/f130: f45={j_45!r}, f72={j_72!r}, f130={j_130!r}"
    )

    for fkey in ("45", "72", "80", "130"):
        glass = fr[fkey]["objects"]["Argon_Tube_Glass"]
        assert glass["exists"] and not glass["hide_render"] and glass["has_transmission"] is True

    assert not _is_vfx_active(fr["45"]["objects"]["Argon_Plasma_Core"]), (
        f"Argon_Plasma_Core active before ignition at f45: {fr['45']['objects']['Argon_Plasma_Core']!r}"
    )

    aux_45 = fr["45"]["aux"]["Station_Argon"]
    aux_80 = fr["80"]["aux"]["Station_Argon"]
    aux_130 = fr["130"]["aux"]["Station_Argon"]
    transient_spark_active = any(
        _is_vfx_active(obj_80)
        and not _is_vfx_active(aux_45.get(name, {}))
        and not _is_vfx_active(aux_130.get(name, {}))
        for name, obj_80 in aux_80.items()
    )
    core_breakdown_80 = _is_vfx_active(fr["80"]["objects"]["Argon_Plasma_Core"])
    assert transient_spark_active or core_breakdown_80, (
        f"Expected Argon breakdown spark or discharge at f80: aux={aux_80!r}, "
        f"core={fr['80']['objects']['Argon_Plasma_Core']!r}"
    )

    core_130 = fr["130"]["objects"]["Argon_Plasma_Core"]
    assert _is_vfx_active(core_130), f"Argon_Plasma_Core not active at f130: {core_130!r}"
    striation_nodes = {
        "ShaderNodeTexWave",
        "ShaderNodeSeparateXYZ",
        "ShaderNodeMath",
        "ShaderNodeValToRGB",
    }
    assert striation_nodes.intersection(set(core_130["node_types"])), (
        f"Argon_Plasma_Core lacks horizontal striation shader nodes: {core_130['node_types']!r}"
    )

    ne_toggle_drift = _obj_rotation_delta_deg(
        fr["45"]["objects"]["PSU_Neon_Toggle"],
        fr["130"]["objects"]["PSU_Neon_Toggle"],
    )
    assert ne_toggle_drift < 3.0, f"Right PSU toggle drifted during Act 1: {ne_toggle_drift:.2f} deg"
    assert not _is_vfx_active(fr["130"]["objects"]["Neon_Plasma_Core"])


@pytest.mark.tier3
def test_t3_f10_f11_f16_neon_psu_toggle_jewel_arc_and_crimson_plasma_act4(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Features: F10 + F11 + F16 + F17 — Act 4 choreography couples Right G-5000 PSU toggle flip and ruby jewel with Neon vertical breakdown arc (f540), crimson striated plasma (f585), and 4-element finale (f640)."""
    _ = animated_lab_scene
    probe_objs = [
        "PSU_Neon_Toggle",
        "PSU_Neon_Jewel",
        "Neon_Tube_Glass",
        "Neon_Plasma_Core",
        "Argon_Plasma_Core",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
    ]
    data = _exec_safe_bpy(
        mcp_stdio_client,
        _build_station_frame_probe_code(
            probe_objs,
            frames=[480, 505, 528, 540, 585, 640],
            light_collections=("Station_Neon", "HV_Power_Supplies"),
            aux_collections=("Station_Neon",),
        ),
    )
    fr = data["frames"]

    toggle_528 = _obj_rotation_delta_deg(
        fr["505"]["objects"]["PSU_Neon_Toggle"],
        fr["528"]["objects"]["PSU_Neon_Toggle"],
    )
    toggle_585 = _obj_rotation_delta_deg(
        fr["505"]["objects"]["PSU_Neon_Toggle"],
        fr["585"]["objects"]["PSU_Neon_Toggle"],
    )
    toggle_640 = _obj_rotation_delta_deg(
        fr["505"]["objects"]["PSU_Neon_Toggle"],
        fr["640"]["objects"]["PSU_Neon_Toggle"],
    )
    assert 15.0 <= toggle_528 <= 120.0, (
        f"Right PSU toggle flip f505->f528={toggle_528:.1f} deg outside [15, 120]"
    )
    assert 15.0 <= toggle_585 <= 120.0 and 15.0 <= toggle_640 <= 120.0

    j_505 = fr["505"]["objects"]["PSU_Neon_Jewel"]
    j_528 = fr["528"]["objects"]["PSU_Neon_Jewel"]
    j_585 = fr["585"]["objects"]["PSU_Neon_Jewel"]
    jewel_lit_528 = (
        float(j_528["max_emission"]) > float(j_505["max_emission"]) + 0.05
        or (not _is_vfx_active(j_505) and _is_vfx_active(j_528))
    )
    jewel_lit_585 = (
        float(j_585["max_emission"]) > float(j_505["max_emission"]) + 0.05
        or (not _is_vfx_active(j_505) and _is_vfx_active(j_585))
    )
    assert jewel_lit_528 and jewel_lit_585, (
        f"Right PSU ruby jewel did not light up f505->f528/f585: f505={j_505!r}, f528={j_528!r}, f585={j_585!r}"
    )

    for fkey in ("480", "505", "528", "540", "585", "640"):
        glass = fr[fkey]["objects"]["Neon_Tube_Glass"]
        assert glass["exists"] and not glass["hide_render"] and glass["has_transmission"] is True

    assert not _is_vfx_active(fr["480"]["objects"]["Neon_Plasma_Core"])
    assert not _is_vfx_active(fr["505"]["objects"]["Neon_Plasma_Core"])

    aux_505 = fr["505"]["aux"]["Station_Neon"]
    aux_540 = fr["540"]["aux"]["Station_Neon"]
    aux_585 = fr["585"]["aux"]["Station_Neon"]
    transient_arc_active = any(
        _is_vfx_active(obj_540)
        and not _is_vfx_active(aux_505.get(name, {}))
        and not _is_vfx_active(aux_585.get(name, {}))
        for name, obj_540 in aux_540.items()
    )
    core_breakdown_540 = _is_vfx_active(fr["540"]["objects"]["Neon_Plasma_Core"])
    assert transient_arc_active or core_breakdown_540, (
        f"Expected Neon breakdown arc/discharge at f540: aux={aux_540!r}, "
        f"core={fr['540']['objects']['Neon_Plasma_Core']!r}"
    )

    core_585 = fr["585"]["objects"]["Neon_Plasma_Core"]
    assert _is_vfx_active(core_585), f"Neon_Plasma_Core not active at f585: {core_585!r}"
    striation_nodes = {
        "ShaderNodeTexWave",
        "ShaderNodeSeparateXYZ",
        "ShaderNodeMath",
        "ShaderNodeValToRGB",
    }
    assert striation_nodes.intersection(set(core_585["node_types"])), (
        f"Neon_Plasma_Core lacks horizontal striation shader nodes: {core_585['node_types']!r}"
    )
    if core_585.get("emission_rgb") is not None:
        r_ch, _, b_ch = core_585["emission_rgb"]
        assert r_ch > b_ch * 1.4, (
            f"Neon emission RGB drifted toward magenta instead of crimson: {core_585['emission_rgb']!r}"
        )

    for final_obj in (
        "Argon_Plasma_Core",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
        "Neon_Plasma_Core",
    ):
        assert _is_vfx_active(fr["640"]["objects"][final_obj]), (
            f"Act 5 finale f640 missing active {final_obj}: {fr['640']['objects'][final_obj]!r}"
        )


@pytest.mark.tier3
def test_t3_f05_f17_camera_presets_and_shot_framing_across_all_4_acts(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F05 + F12 + F17 — Animated 20-shot camera choreography and interactive set_camera_view presets frame all 4 acts, tape labels, and S19 dolly-out."""
    try:
        # Part A: Animated 20-shot framing BEFORE interactive set_camera_view overrides
        cam_sample_code = """
import bpy, mathutils

scene = bpy.context.scene
orig_frame = int(scene.frame_current)
frames = [5, 20, 35, 166, 326, 482, 610, 685]
out = {}
try:
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam = scene.camera
        if cam is None:
            out[str(f)] = None
            continue
        mw = cam.matrix_world
        loc = mw.translation
        fwd = (mw.to_3x3() @ mathutils.Vector((0.0, 0.0, -1.0))).normalized()
        proj_x = float(loc.x)
        if abs(float(fwd.y)) > 1e-4:
            t = (-0.155 - float(loc.y)) / float(fwd.y)
            if 0.0 < t < 10.0:
                proj_x = float(loc.x) + t * float(fwd.x)
        out[str(f)] = {
            "name": cam.name,
            "location": [float(loc.x), float(loc.y), float(loc.z)],
            "proj_tape_x": proj_x,
            "lens_mm": float(cam.data.lens) if cam.data else None,
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {"cameras": out}
"""
        cam_data = _exec_safe_bpy(mcp_stdio_client, cam_sample_code)["cameras"]
        for fkey in ("5", "20", "35", "166", "326", "482", "610", "685"):
            entry = cam_data[fkey]
            assert entry is not None, f"No active camera at frame {fkey}"
            assert entry["lens_mm"] is not None and 15.0 <= float(entry["lens_mm"]) <= 200.0

        tape_cam_xs = [float(cam_data[k]["location"][0]) for k in ("20", "166", "326", "482")]
        tape_proj_xs = [float(cam_data[k]["proj_tape_x"]) for k in ("20", "166", "326", "482")]
        assert (
            (tape_cam_xs[0] < tape_cam_xs[1] < tape_cam_xs[2] < tape_cam_xs[3])
            or (tape_proj_xs[0] < tape_proj_xs[1] < tape_proj_xs[2] < tape_proj_xs[3])
        ), f"Tape macro framing did not progress left-to-right: cam_xs={tape_cam_xs}, proj_xs={tape_proj_xs}"

        p5 = cam_data["5"]["location"]
        p35 = cam_data["35"]["location"]
        s01_disp = math.dist(p5, p35)
        assert s01_disp > 1e-4, f"S01 camera is static between f5 and f35: disp={s01_disp}"

        p610 = cam_data["610"]["location"]
        p685 = cam_data["685"]["location"]
        d610 = math.dist(p610, (0.0, 0.0, 0.2))
        d685 = math.dist(p685, (0.0, 0.0, 0.2))
        assert (d685 > d610 + 0.01) or (p685[1] < p610[1] - 0.01), (
            f"S19 camera did not dolly out f610->f685: p610={p610}, p685={p685}"
        )

        # Part B: Interactive set_camera_view named presets & shot presets
        preset_locs: dict[str, list[float]] = {}
        for preset in CAMERA_NAMED_PRESETS:
            _tool_ok_json(
                mcp_stdio_client.call_tool("set_camera_view", {"preset": preset}),
                f"set_camera_view({preset})",
            )
            cam_info = _exec_safe_bpy(
                mcp_stdio_client,
                (
                    "import bpy\n"
                    "bpy.context.view_layer.update()\n"
                    "cam = bpy.context.scene.camera\n"
                    "result = {'loc': [float(v) for v in cam.matrix_world.translation] if cam else None}\n"
                ),
            )
            assert cam_info["loc"] is not None, f"Active camera missing after preset={preset!r}"
            preset_locs[preset] = cam_info["loc"]

        assert (
            preset_locs["argon_closeup"][0]
            < preset_locs["carbon_closeup"][0]
            < preset_locs["hydrogen_closeup"][0]
            < preset_locs["neon_closeup"][0]
        ), f"Station closeup presets not ordered left-to-right: {preset_locs!r}"
        assert preset_locs["overhead"][2] > preset_locs["hero_wide"][2] + 0.30, (
            f"Overhead camera not elevated above hero_wide: {preset_locs!r}"
        )
        assert abs(preset_locs["hero_wide"][0]) < 0.20 and preset_locs["hero_wide"][1] < -0.70

        for shot_id in ("S01", "S04", "S08", "S12", "S14", "S17", "S19"):
            _tool_ok_json(
                mcp_stdio_client.call_tool("set_camera_view", {"preset": shot_id}),
                f"set_camera_view({shot_id})",
            )

        # Part C: Visual viewpoint diff at Act 5 lit finale frame 640.
        # Advance timeline to frame 640 ONCE and unbind camera-bound timeline markers
        # (already verified in Part A; restored via animated_lab_scene.mark_dirty() in finally),
        # then switch camera presets and render with frame=None so Blender 5.2's
        # BKE_scene_camera_switch_update inside bpy.ops.render.render(write_still=True)
        # cannot silently clobber scene.camera back to S19.
        frame_info = _exec_safe_bpy(
            mcp_stdio_client,
            (
                "import bpy\n"
                "scene = bpy.context.scene\n"
                "scene.frame_set(640)\n"
                "for m in scene.timeline_markers:\n"
                "    m.camera = None\n"
                "bpy.context.view_layer.update()\n"
                "result = {'frame': int(scene.frame_current)}\n"
            ),
        )
        assert int(frame_info["frame"]) == 640, (
            f"Failed to seek timeline to frame 640: {frame_info!r}"
        )

        _tool_ok_json(
            mcp_stdio_client.call_tool("set_camera_view", {"preset": "argon_closeup"}),
            "set_camera_view(argon_closeup)",
        )
        _, _, rgb_ar = _render_preview_rgb(
            mcp_stdio_client,
            width=240,
            height=135,
            samples=6,
            output_name=temp_artifact_name("t3_cam_argon.png"),
        )
        _tool_ok_json(
            mcp_stdio_client.call_tool("set_camera_view", {"preset": "neon_closeup"}),
            "set_camera_view(neon_closeup)",
        )
        _, _, rgb_ne = _render_preview_rgb(
            mcp_stdio_client,
            width=240,
            height=135,
            samples=6,
            output_name=temp_artifact_name("t3_cam_neon.png"),
        )
        assert frame_mad(rgb_ar, rgb_ne) > 5.0, (
            "argon_closeup and neon_closeup renders at f640 produced near-identical images"
        )
    finally:
        animated_lab_scene.mark_dirty()


@pytest.mark.tier3
def test_t3_f05_f06_resources_reflect_live_mcp_mutations_and_exports(
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """Features: F05 + F06 + F18 — MCP blender:// resources reflect live object/material mutations and jailed exports while rejecting and excluding path-jail escapes."""
    tok = temp_artifact_name.token
    obj_name = f"T3_ResObj_{tok}"
    mat_name = f"T3_ResMat_{tok}"

    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "create_or_update_object",
            {
                "name": obj_name,
                "primitive": "SPHERE",
                "location": [0.12, -0.05, 0.30],
                "scale": [0.1, 0.1, 0.1],
            },
        ),
        "create_or_update_object",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "set_material",
            {
                "object_name": obj_name,
                "material_name": mat_name,
                "base_color": [0.1, 0.8, 0.9, 1.0],
                "roughness": 0.25,
                "emission_color": [0.1, 0.8, 0.9],
                "emission_strength": 3.5,
            },
        ),
        "set_material",
    )

    summary_text, _ = _read_resource_payload(mcp_stdio_client, "blender://scene/summary")
    assert len(summary_text.strip()) > 0
    obj_res_text, _ = _read_resource_payload(mcp_stdio_client, f"blender://object/{obj_name}")
    assert obj_name in obj_res_text and mat_name in obj_res_text, (
        f"blender://object/{obj_name} missing live mutation details: {obj_res_text[:500]!r}"
    )
    mat_res_text, _ = _read_resource_payload(mcp_stdio_client, f"blender://material/{mat_name}")
    assert mat_name in mat_res_text, (
        f"blender://material/{mat_name} missing material details: {mat_res_text[:500]!r}"
    )
    elem_res_text, _ = _read_resource_payload(mcp_stdio_client, "blender://scene/elements")
    elem_lower = elem_res_text.lower()
    for element in STATION_ORDER:
        assert element in elem_lower, (
            f"blender://scene/elements missing {element!r}: {elem_res_text[:500]!r}"
        )

    blend_rel = temp_artifact_name("res_export.blend")
    glb_rel = temp_artifact_name("res_export.glb")
    blend_exp = _tool_ok_json(
        mcp_stdio_client.call_tool(
            "export_scene", {"format": "blend", "output_name": blend_rel}, timeout=120.0
        ),
        "export_scene(blend)",
    )
    glb_exp = _tool_ok_json(
        mcp_stdio_client.call_tool(
            "export_scene", {"format": "glb", "output_name": glb_rel}, timeout=120.0
        ),
        "export_scene(glb)",
    )

    resolved_root = artifacts_dir.resolve()
    blend_path = temp_artifact_name.path_for(blend_rel).resolve()
    glb_path = temp_artifact_name.path_for(glb_rel).resolve()
    assert resolved_root in blend_path.parents and blend_path.is_file()
    assert resolved_root in glb_path.parents and glb_path.is_file()
    assert verify_blend_magic(blend_path)["valid"] is True
    assert parse_glb(glb_path)["version"] == 2

    if isinstance(blend_exp, dict) and isinstance(blend_exp.get("sha256"), str):
        assert blend_exp["sha256"].lower() == sha256_file(blend_path)
    if isinstance(glb_exp, dict) and isinstance(glb_exp.get("sha256"), str):
        assert glb_exp["sha256"].lower() == sha256_file(glb_path)

    esc_filename = f"_e2e_escape_{tok}.blend"
    esc_resp = mcp_stdio_client.call_tool_raw(
        "export_scene",
        {"format": "blend", "output_name": f"../{esc_filename}"},
        timeout=30.0,
    )
    assert is_mcp_error_result(esc_resp), f"Path jail failed to reject ../: {esc_resp!r}"
    assert not (artifacts_dir.parent / esc_filename).exists()

    art_text, _ = _read_resource_payload(mcp_stdio_client, "blender://artifacts/list")
    assert Path(blend_rel).name in art_text, (
        f"Exported .blend missing from blender://artifacts/list: {art_text[:600]!r}"
    )
    assert Path(glb_rel).name in art_text, (
        f"Exported .glb missing from blender://artifacts/list: {art_text[:600]!r}"
    )
    assert "_e2e_escape_" not in art_text

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier3
def test_t3_f05_f18_create_object_set_material_and_render_preview_roundtrip(
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """Features: F05 + F18 — Full MCP CRUD roundtrip (create_or_update_object -> set_material -> set_camera_view -> render_preview) returns valid PNG ImageContent reflecting live emissive material changes."""
    tok = temp_artifact_name.token
    obj_name = f"T3_Roundtrip_Hero_{tok}"
    mat_name = f"T3_Roundtrip_Mat_{tok}"

    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "create_or_update_object",
            {
                "name": obj_name,
                "primitive": "CUBE",
                "location": [30.0, 30.0, 5.0],
                "scale": [1.2, 1.2, 1.2],
            },
        ),
        "create_or_update_object",
    )
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "set_camera_view",
            {
                "location": [30.0, 26.2, 5.0],
                "target": [30.0, 30.0, 5.0],
                "lens_mm": 50.0,
            },
        ),
        "set_camera_view",
    )

    # Pass 1: Saturated blue emissive material (within AgX chromatic gamut)
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "set_material",
            {
                "object_name": obj_name,
                "material_name": mat_name,
                "base_color": [0.02, 0.08, 1.0, 1.0],
                "roughness": 0.3,
                "emission_color": [0.02, 0.08, 1.0],
                "emission_strength": 2.5,
            },
        ),
        "set_material(blue)",
    )
    out1 = temp_artifact_name("roundtrip_blue.png")
    _, _, rgb1 = _render_preview_rgb(
        mcp_stdio_client, width=320, height=180, samples=8, glare=True, output_name=out1
    )
    s1 = compute_roi_stats(rgb1, 0.25, 0.20, 0.75, 0.80)
    assert s1["mean_rgb"][2] > s1["mean_rgb"][0] * 1.3 and s1["max_rgb"][2] > 120.0, (
        f"Pass 1 render not blue-dominant: {s1!r}"
    )
    p1 = temp_artifact_name.path_for(out1)
    if p1.exists():
        assert artifacts_dir.resolve() in p1.resolve().parents

    # Pass 2: Live update to saturated crimson-orange emissive material
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "set_material",
            {
                "object_name": obj_name,
                "material_name": mat_name,
                "base_color": [1.0, 0.08, 0.02, 1.0],
                "roughness": 0.3,
                "emission_color": [1.0, 0.08, 0.02],
                "emission_strength": 2.5,
            },
        ),
        "set_material(red)",
    )
    out2 = temp_artifact_name("roundtrip_red.png")
    _, _, rgb2 = _render_preview_rgb(
        mcp_stdio_client, width=320, height=180, samples=8, glare=True, output_name=out2
    )
    s2 = compute_roi_stats(rgb2, 0.25, 0.20, 0.75, 0.80)
    assert s2["mean_rgb"][0] > s2["mean_rgb"][2] * 1.3 and s2["max_rgb"][0] > 120.0, (
        f"Pass 2 render not red-dominant: {s2!r}"
    )
    assert frame_mad(rgb1, rgb2) > 10.0, (
        f"Live material color update produced weak render diff: mad={frame_mad(rgb1, rgb2):.2f}"
    )

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier3
def test_t3_f06_f18_path_jail_and_safe_mode_enforced_identically_over_stdio_and_http(
    mcp_stdio_client: McpStdioClient,
    mcp_http_client: McpStreamableHttpClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Features: F04 + F06 + F18 — AST safe mode and artifacts/ path jail are enforced identically across MCP stdio and Streamable HTTP transports."""
    # 1. All 12 AST_BYPASS_VECTORS rejected identically across stdio & Streamable HTTP
    for vec_name, code in AST_BYPASS_VECTORS:
        r_stdio = mcp_stdio_client.call_tool_raw(
            "execute_blender_code", {"code": code}, timeout=30.0
        )
        r_http = mcp_http_client.call_tool_raw(
            "execute_blender_code", {"code": code}, timeout=30.0
        )
        assert is_mcp_error_result(r_stdio), (
            f"stdio failed to block AST vector {vec_name!r}: {r_stdio!r}"
        )
        assert is_mcp_error_result(r_http), (
            f"Streamable HTTP failed to block AST vector {vec_name!r}: {r_http!r}"
        )

    safe_code = "import bpy, math\nresult = {'root': math.sqrt(16), 'scene': bpy.context.scene.name}"
    out_stdio = _exec_safe_bpy(mcp_stdio_client, safe_code)
    out_http = _exec_safe_bpy(mcp_http_client, safe_code)
    assert float(out_stdio["root"]) == 4.0 and float(out_http["root"]) == 4.0

    # 2. Path Jail parity across export_scene AND render_preview on both transports
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    tok = temp_artifact_name.token
    outside_sentinel = tmp_path / f"outside_{tok}.txt"
    outside_sentinel.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    sym_dir_rel = temp_artifact_name("sym_jail_dir")
    sym_dir_path = temp_artifact_name.path_for(sym_dir_rel)
    sym_dir_path.symlink_to(tmp_path)

    sym_file_blend_rel = temp_artifact_name("sym_jail_file.blend")
    sym_file_blend_path = temp_artifact_name.path_for(sym_file_blend_rel)
    sym_file_blend_path.symlink_to(outside_sentinel)

    sym_file_png_rel = temp_artifact_name("sym_jail_file.png")
    sym_file_png_path = temp_artifact_name.path_for(sym_file_png_rel)
    sym_file_png_path.symlink_to(outside_sentinel)

    try:
        escape_bases = (
            f"../../_e2e_esc_{tok}_dotdot",
            f"{tmp_path}/_e2e_esc_{tok}_abs",
            f"{sym_dir_rel}/_e2e_esc_{tok}_sym",
            f"_e2e_esc_{tok}\x00_null",
        )
        transports = (("stdio", mcp_stdio_client), ("http", mcp_http_client))
        for tname, client in transports:
            for base in escape_bases:
                exp_res = client.call_tool_raw(
                    "export_scene",
                    {"format": "blend", "output_name": f"{base}.blend"},
                    timeout=30.0,
                )
                assert is_mcp_error_result(exp_res), (
                    f"{tname} export_scene failed to reject escape {base!r}: {exp_res!r}"
                )
                ren_res = client.call_tool_raw(
                    "render_preview",
                    {
                        "width": 160,
                        "height": 90,
                        "samples": 4,
                        "output_name": f"{base}.png",
                        "return_image": False,
                    },
                    timeout=30.0,
                )
                assert is_mcp_error_result(ren_res), (
                    f"{tname} render_preview failed to reject escape {base!r}: {ren_res!r}"
                )

            exp_sym_file = client.call_tool_raw(
                "export_scene",
                {"format": "blend", "output_name": sym_file_blend_rel},
                timeout=30.0,
            )
            assert is_mcp_error_result(exp_sym_file), (
                f"{tname} export_scene failed to reject file symlink escape: {exp_sym_file!r}"
            )
            ren_sym_file = client.call_tool_raw(
                "render_preview",
                {
                    "width": 160,
                    "height": 90,
                    "samples": 4,
                    "output_name": sym_file_png_rel,
                    "return_image": False,
                },
                timeout=30.0,
            )
            assert is_mcp_error_result(ren_sym_file), (
                f"{tname} render_preview failed to reject file symlink escape: {ren_sym_file!r}"
            )
    finally:
        sym_dir_path.unlink(missing_ok=True)
        sym_file_blend_path.unlink(missing_ok=True)
        sym_file_png_path.unlink(missing_ok=True)

    assert outside_sentinel.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    for probe_dir in (tmp_path, project_root.parent):
        leaked = list(probe_dir.glob(f"_e2e_esc_{tok}*"))
        assert not leaked, f"Path jail escape created file(s) outside artifacts/: {leaked!r}"

    # 3. Valid jailed export parity across both transports
    stdio_rel = temp_artifact_name("parity_stdio.blend")
    http_rel = temp_artifact_name("parity_http.blend")
    _tool_ok_json(
        mcp_stdio_client.call_tool(
            "export_scene", {"format": "blend", "output_name": stdio_rel}, timeout=120.0
        ),
        "stdio export_scene",
    )
    _tool_ok_json(
        mcp_http_client.call_tool(
            "export_scene", {"format": "blend", "output_name": http_rel}, timeout=120.0
        ),
        "http export_scene",
    )
    assert verify_blend_magic(temp_artifact_name.path_for(stdio_rel))["valid"] is True
    assert verify_blend_magic(temp_artifact_name.path_for(http_rel))["valid"] is True

    mcp_stdio_client.assert_clean_stdout()
