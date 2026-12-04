"""Blender 5.2.5 LTS CPU Compositor (`LabCompositor`) with Fog Glow & Fade-to-Black.

Blender 5.2.5 LTS mandatory API invariants:
- ZERO top-level ``bpy`` imports (lazy import inside functions only).
- NEVER touch or inspect ``scene.use_nodes`` (even ``hasattr(scene, "use_nodes")``
  emits a Blender 6.0 ``DeprecationWarning``).
- NEVER create ``CompositorNodeOutputFile`` (forbidden by M1 jailed rendering).
- Explicitly set ``scene.render.compositor_device = "CPU"``,
  ``scene.render.dither_intensity = 0.0`` (ensures exact ``(0, 0, 0)`` black at
  ``f714`` with zero dither speckles), and ``scene.render.use_persistent_data = True``
  (NOT ``scene.cycles.use_persistent_data`` which does not exist in 5.2.5).
- Bind ``ShaderNodeMix`` RGBA sockets strictly by ``s.type == "RGBA"``
  (``A_Color``, ``B_Color``, ``Result_Color``), NEVER by ``inputs["A"]`` which
  resolves to disabled ``A_Float``.
"""

from __future__ import annotations

from typing import Any, Iterator

COMPOSITOR_NAME: str = "LabCompositor"
RLAYERS_NODE_NAME: str = "RenderLayers"
GLARE_NODE_NAME: str = "FogGlow"
FADE_NODE_NAME: str = "FadeToBlack"
OUTPUT_NODE_NAME: str = "GroupOutput"

DEFAULT_GLARE_THRESHOLD: float = 1.25
DEFAULT_GLARE_SIZE: float = 0.55
DEFAULT_GLARE_STRENGTH: float = 0.40
VALID_GLARE_QUALITIES: tuple[str, ...] = ("High", "Medium", "Low")


def iter_action_fcurves(action: Any) -> Iterator[Any]:
    """Yield every FCurve in a Blender 5.2 layered Action (or legacy fallback)."""
    if action is None:
        return
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for channelbag in getattr(strip, "channelbags", ()):
                    for fcurve in getattr(channelbag, "fcurves", ()):
                        yield fcurve
        return
    legacy_fcurves = getattr(action, "fcurves", None)
    if legacy_fcurves is not None:
        for fcurve in legacy_fcurves:
            yield fcurve


def _find_rgba_socket(sockets: Any, name: str) -> Any:
    """Resolve an RGBA color socket by exact type and name (avoids Float alias trap)."""
    for sock in sockets:
        if getattr(sock, "type", None) == "RGBA" and getattr(sock, "name", None) == name:
            return sock
    raise RuntimeError(f"Missing RGBA socket named {name!r} on node")


def _normalize_glare_quality(quality: str) -> str:
    q = str(quality).strip().lower()
    mapping = {"high": "High", "medium": "Medium", "low": "Low"}
    if q not in mapping:
        raise ValueError(
            f"Unsupported glare quality {quality!r}; expected one of {VALID_GLARE_QUALITIES}"
        )
    return mapping[q]


def configure_color_management(scene: Any | None = None) -> dict[str, str]:
    """Configure AgX + AgX - Punchy color management on ``scene``."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    try:
        scene.view_settings.view_transform = "AgX"
    except (TypeError, ValueError):
        pass
    try:
        scene.view_settings.look = "AgX - Punchy"
    except (TypeError, ValueError):
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    return {
        "view_transform": str(scene.view_settings.view_transform),
        "look": str(scene.view_settings.look),
    }


def setup_lab_compositor(
    scene: Any | None = None,
    *,
    glare_enabled: bool = True,
    glare_quality: str = "High",
    glare_threshold: float = DEFAULT_GLARE_THRESHOLD,
    glare_size: float = DEFAULT_GLARE_SIZE,
    glare_strength: float = DEFAULT_GLARE_STRENGTH,
    fade_factor: float = 0.0,
    persistent_data: bool = True,
) -> dict[str, Any]:
    """Create or rebuild the Blender 5.2 CPU ``LabCompositor`` node group on ``scene``."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    norm_quality = _normalize_glare_quality(glare_quality)
    clamped_fade = max(0.0, min(1.0, float(fade_factor)))

    scene.render.use_compositing = True
    scene.render.compositor_device = "CPU"
    scene.render.dither_intensity = 0.0
    scene.render.use_persistent_data = bool(persistent_data)

    tree = bpy.data.node_groups.get(COMPOSITOR_NAME)
    if tree is None or tree.bl_idname != "CompositorNodeTree":
        if tree is not None:
            bpy.data.node_groups.remove(tree)
        tree = bpy.data.node_groups.new(COMPOSITOR_NAME, "CompositorNodeTree")

    scene.compositing_node_group = tree

    # Clear existing animation & node graph cleanly
    if tree.animation_data is not None:
        tree.animation_data_clear()
    tree.nodes.clear()
    tree.links.clear()

    has_image_out = any(
        getattr(item, "in_out", None) == "OUTPUT" and getattr(item, "name", None) == "Image"
        for item in tree.interface.items_tree
    )
    if not has_image_out:
        tree.interface.new_socket(
            name="Image",
            in_out="OUTPUT",
            socket_type="NodeSocketColor",
        )

    rlayers = tree.nodes.new("CompositorNodeRLayers")
    rlayers.name = RLAYERS_NODE_NAME
    rlayers.location = (-360, 0)

    glare = tree.nodes.new("CompositorNodeGlare")
    glare.name = GLARE_NODE_NAME
    glare.location = (-80, 0)
    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Quality"].default_value = norm_quality
    glare.inputs["Threshold"].default_value = float(glare_threshold)
    glare.inputs["Size"].default_value = float(glare_size)
    glare.inputs["Strength"].default_value = float(glare_strength)
    if "Saturation" in glare.inputs:
        glare.inputs["Saturation"].default_value = 1.0
    if "Tint" in glare.inputs:
        glare.inputs["Tint"].default_value = (1.0, 1.0, 1.0, 1.0)
    glare.mute = not bool(glare_enabled)

    fade = tree.nodes.new("ShaderNodeMix")
    fade.name = FADE_NODE_NAME
    fade.location = (200, 0)
    fade.data_type = "RGBA"
    fade.blend_type = "MIX"
    fade.clamp_factor = True
    fade.inputs["Factor"].default_value = clamped_fade

    sock_a = _find_rgba_socket(fade.inputs, "A")
    sock_b = _find_rgba_socket(fade.inputs, "B")
    sock_res = _find_rgba_socket(fade.outputs, "Result")
    sock_b.default_value = (0.0, 0.0, 0.0, 1.0)

    out = tree.nodes.new("NodeGroupOutput")
    out.name = OUTPUT_NODE_NAME
    out.location = (460, 0)

    tree.links.new(glare.inputs["Image"], rlayers.outputs["Image"])
    tree.links.new(sock_a, glare.outputs["Image"])
    tree.links.new(out.inputs["Image"], sock_res)

    cm = configure_color_management(scene)
    return {
        "compositor": tree.name,
        "compositor_device": str(scene.render.compositor_device),
        "dither_intensity": float(scene.render.dither_intensity),
        "use_persistent_data": bool(scene.render.use_persistent_data),
        "glare_enabled": bool(glare_enabled),
        "glare_quality": norm_quality,
        "glare_threshold": float(glare_threshold),
        "glare_size": float(glare_size),
        "glare_strength": float(glare_strength),
        "fade_factor": clamped_fade,
        **cm,
    }


def is_lab_compositor_active(scene: Any | None = None) -> bool:
    """Return True if ``scene.compositing_node_group`` is M3's ``LabCompositor``."""
    import bpy

    if scene is None:
        scene = bpy.context.scene
    tree = getattr(scene, "compositing_node_group", None)
    return (
        tree is not None
        and getattr(tree, "bl_idname", "") == "CompositorNodeTree"
        and getattr(tree, "name", "") == COMPOSITOR_NAME
        and tree.nodes.get(GLARE_NODE_NAME) is not None
        and tree.nodes.get(FADE_NODE_NAME) is not None
    )


def set_glare_state(
    scene: Any | None = None,
    *,
    enabled: bool = True,
    quality: str | None = None,
    threshold: float | None = None,
    size: float | None = None,
    strength: float | None = None,
) -> bool:
    """Toggle or tune ``FogGlow`` inside ``LabCompositor`` without disturbing ``FadeToBlack``."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    if not is_lab_compositor_active(scene):
        setup_lab_compositor(
            scene,
            glare_enabled=enabled,
            glare_quality=quality or "High",
            glare_threshold=DEFAULT_GLARE_THRESHOLD if threshold is None else threshold,
            glare_size=DEFAULT_GLARE_SIZE if size is None else size,
            glare_strength=DEFAULT_GLARE_STRENGTH if strength is None else strength,
        )
        return bool(enabled)

    scene.render.use_compositing = True
    scene.render.compositor_device = "CPU"
    scene.render.dither_intensity = 0.0

    tree = scene.compositing_node_group
    glare = tree.nodes[GLARE_NODE_NAME]
    glare.mute = not bool(enabled)
    if quality is not None:
        glare.inputs["Quality"].default_value = _normalize_glare_quality(quality)
    if threshold is not None:
        glare.inputs["Threshold"].default_value = float(threshold)
    if size is not None:
        glare.inputs["Size"].default_value = float(size)
    if strength is not None:
        glare.inputs["Strength"].default_value = float(strength)
    return bool(enabled)


def keyframe_fade_to_black(
    scene: Any | None = None,
    *,
    fade_start: int = 696,
    fade_end: int = 714,
    frame_start: int = 0,
    frame_end: int = 839,
) -> dict[str, Any]:
    """Keyframe ``FadeToBlack.Factor`` from ``0.0`` (f000..f696) to ``1.0`` (f714..f839)."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    if not is_lab_compositor_active(scene):
        setup_lab_compositor(scene)

    tree = scene.compositing_node_group
    if tree.animation_data is not None:
        tree.animation_data_clear()

    fade = tree.nodes[FADE_NODE_NAME]
    factor_sock = fade.inputs["Factor"]

    keyframes = (
        (int(frame_start), 0.0, "CONSTANT"),
        (int(fade_start), 0.0, "BEZIER"),
        (int(fade_end), 1.0, "CONSTANT"),
        (int(frame_end), 1.0, "CONSTANT"),
    )
    for frame, value, _interp in keyframes:
        factor_sock.default_value = value
        factor_sock.keyframe_insert(data_path="default_value", frame=frame)

    action = tree.animation_data.action if tree.animation_data is not None else None
    interp_by_frame = {float(f): interp for f, _v, interp in keyframes}
    for fcurve in iter_action_fcurves(action):
        for kp in fcurve.keyframe_points:
            target_interp = interp_by_frame.get(round(float(kp.co.x), 3))
            if target_interp is not None:
                kp.interpolation = target_interp
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"
        fcurve.update()

    scene.render.dither_intensity = 0.0
    return {
        "fade_node": FADE_NODE_NAME,
        "fade_start": int(fade_start),
        "fade_end": int(fade_end),
        "frame_start": int(frame_start),
        "frame_end": int(frame_end),
    }


def reset_fade_to_black(scene: Any | None = None, factor: float = 0.0) -> None:
    """Clear fade-to-black animation and hold ``FadeToBlack.Factor`` at ``factor``."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    if not is_lab_compositor_active(scene):
        return
    tree = scene.compositing_node_group
    if tree.animation_data is not None:
        tree.animation_data_clear()
    fade = tree.nodes[FADE_NODE_NAME]
    fade.inputs["Factor"].default_value = max(0.0, min(1.0, float(factor)))
