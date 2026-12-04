"""Blender 5.2 LTS Command Registry, M1 core commands, and M3 plugin hook.

Pure Python stdlib at import time (lazy `import bpy` inside handlers) so unit
tests can exercise `CommandRegistry` and plugin binding outside Blender.
"""

from __future__ import annotations

import contextlib
import difflib
import errno
import hashlib
import importlib
import inspect
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from blender_addon.protocol import (
    ERROR_EXECUTION_ERROR,
    ERROR_INVALID_JSON,
    ERROR_INVALID_PARAMS,
    ERROR_SANDBOX_VIOLATION,
    ERROR_SCENE_BUILDER_NOT_INSTALLED,
    ERROR_UNKNOWN_COMMAND,
    error_response,
    ok_response,
)
from blender_addon.weak_sandbox import CaptureOutput, SandboxViolationError, WeakSandboxForLLM

CommandHandler = Callable[[dict[str, Any]], Any]

_INSPECT_ROOT_MODULES = frozenset({"bpy", "mathutils", "bmesh", "gpu"})
_VALID_ENGINES = frozenset({"CYCLES", "BLENDER_WORKBENCH", "BLENDER_EEVEE"})
_VALID_EXPORT_FORMATS = frozenset({"glb", "gltf", "blend", "obj", "stl"})

# Default M1 camera presets aligned with PROJECT.md §4 metric coordinate system.
# M3 `scene_builder.assemble` extends/overrides these with full S01..S19 cameras.
DEFAULT_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "hero_wide": {
        "location": (0.0, -1.65, 0.42),
        "target": (0.0, 0.0, 0.22),
        "lens_mm": 42.0,
        "dof_fstop": 5.6,
    },
    "triptych_maxres": {
        "location": (0.18, -1.05, 0.30),
        "target": (0.18, 0.0, 0.22),
        "lens_mm": 50.0,
        "dof_fstop": 4.0,
    },
    "argon_closeup": {
        "location": (-0.54, -0.62, 0.24),
        "target": (-0.54, 0.0, 0.22),
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "carbon_closeup": {
        "location": (-0.18, -0.62, 0.24),
        "target": (-0.18, 0.0, 0.22),
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "hydrogen_closeup": {
        "location": (0.18, -0.62, 0.24),
        "target": (0.18, 0.0, 0.22),
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "neon_closeup": {
        "location": (0.54, -0.62, 0.24),
        "target": (0.54, 0.0, 0.22),
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "overhead": {
        "location": (0.0, -0.15, 1.55),
        "target": (0.0, 0.05, 0.05),
        "lens_mm": 35.0,
        "dof_fstop": None,
    },
}


class CommandError(Exception):
    """Structured command failure mapped directly to TCP bridge `error_code`."""

    def __init__(
        self,
        error_code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.details = details or {}


class UnknownCommandError(CommandError):
    """Raised when dispatching a command name not registered in CommandRegistry."""

    def __init__(self, command: str) -> None:
        super().__init__(ERROR_UNKNOWN_COMMAND, f"Unknown command: {command}")


class SceneBuilderNotInstalledError(CommandError):
    """Raised when M3 scene_builder commands are invoked before M3 is installed."""

    def __init__(self, message: str = "scene_builder.assemble is not installed yet (Milestone M3)") -> None:
        super().__init__(ERROR_SCENE_BUILDER_NOT_INSTALLED, message)


def ensure_repo_root_on_sys_path() -> Path:
    """Ensure the repository root is at the front of `sys.path` inside Blender."""
    env_root = os.environ.get("BLENDER_MCP_REPO_ROOT")
    if env_root:
        repo_root = Path(env_root).resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


class CommandRegistry:
    """Registry mapping command names to handlers with dynamic plugin loading."""

    def __init__(self) -> None:
        self._handlers: dict[str, CommandHandler] = {}
        self._descriptions: dict[str, str] = {}

    def register(
        self,
        name: str,
        handler: CommandHandler,
        *,
        overwrite: bool = True,
        description: str = "",
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Command name must be a non-empty string")
        if not callable(handler):
            raise TypeError(f"Handler for {name!r} must be callable")
        if not overwrite and name in self._handlers:
            raise ValueError(f"Command {name!r} is already registered")
        self._handlers[name] = handler
        if description:
            self._descriptions[name] = description

    def unregister(self, name: str) -> bool:
        existed = name in self._handlers
        self._handlers.pop(name, None)
        self._descriptions.pop(name, None)
        return existed

    def has(self, name: str) -> bool:
        return name in self._handlers

    def get(self, name: str) -> CommandHandler | None:
        return self._handlers.get(name)

    def list_commands(self) -> list[str]:
        return sorted(self._handlers.keys())

    def dispatch(self, name: str, params: dict[str, Any] | None = None) -> Any:
        handler = self._handlers.get(name)
        if handler is None:
            raise UnknownCommandError(name)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise CommandError(ERROR_INVALID_PARAMS, "Command 'params' must be a JSON object")
        return handler(params)

    def load_plugin_module(
        self,
        module_name: str = "scene_builder.assemble",
        *,
        reload_module: bool = False,
    ) -> bool:
        """Attempt to import `module_name` and invoke `register_commands(self)`.

        Returns True if loaded and registered, False if `module_name` (or its
        root package) does not exist yet. Re-raises genuine errors inside an
        existing plugin module so broken M3 code is never hidden silently.
        """
        ensure_repo_root_on_sys_path()
        importlib.invalidate_caches()
        top_pkg = module_name.split(".", 1)[0]
        try:
            if reload_module and module_name in sys.modules:
                mod = importlib.reload(sys.modules[module_name])
            else:
                mod = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name in (module_name, top_pkg):
                return False
            raise

        register_fn = getattr(mod, "register_commands", None)
        if not callable(register_fn):
            raise AttributeError(
                f"Plugin module {module_name!r} does not define callable register_commands(registry)"
            )
        register_fn(self)
        return True


def _import_bpy() -> Any:
    import bpy  # type: ignore[import-not-found]

    return bpy


def _oidn_available(bpy_mod: Any) -> bool:
    try:
        import _cycles  # type: ignore[import-not-found]

        if bool(getattr(_cycles, "with_openimagedenoise", False)):
            return True
    except Exception:
        pass
    try:
        scene = bpy_mod.context.scene
        prop = scene.cycles.bl_rna.properties.get("denoiser")
        if prop is not None:
            return any(item.identifier == "OPENIMAGEDENOISE" for item in prop.enum_items)
    except Exception:
        pass
    return False


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rgba(color: list[float] | tuple[float, ...], name: str) -> tuple[float, float, float, float]:
    if not isinstance(color, (list, tuple)) or len(color) not in (3, 4):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be a 3- or 4-element RGB/RGBA float list",
        )
    vals = [float(c) for c in color]
    if len(vals) == 3:
        vals.append(1.0)
    return (vals[0], vals[1], vals[2], vals[3])


def _vec3(values: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be a 3-element [x, y, z] float list",
        )
    return (float(values[0]), float(values[1]), float(values[2]))


def _json_safe_value(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if hasattr(val, "to_list"):
        try:
            return list(val.to_list())
        except Exception:
            pass
    try:
        return [float(x) for x in val]
    except Exception:
        return repr(val)


def _summarize_material_nodes(mat: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "name": mat.name,
        "use_nodes": bool(getattr(mat, "use_nodes", True)),
        "users": int(mat.users),
        "nodes": [],
        "principled_bsdf": {},
    }
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return summary
    for node in nt.nodes:
        summary["nodes"].append({"name": node.name, "type": node.type, "label": node.label})
        if node.type == "BSDF_PRINCIPLED":
            bsdf_info: dict[str, Any] = {}
            for sock_name in (
                "Base Color",
                "Metallic",
                "Roughness",
                "IOR",
                "Transmission Weight",
                "Coat Weight",
                "Emission Color",
                "Emission Strength",
                "Alpha",
            ):
                sock = node.inputs.get(sock_name)
                if sock is not None and hasattr(sock, "default_value"):
                    bsdf_info[sock_name] = _json_safe_value(sock.default_value)
            summary["principled_bsdf"] = bsdf_info
    return summary


def _health_payload(registry: CommandRegistry) -> dict[str, Any]:
    bpy = _import_bpy()
    scene = bpy.context.scene
    ver_tuple = list(bpy.app.version[:3])
    ver_str = ".".join(str(x) for x in ver_tuple)
    is_bg = bool(bpy.app.background)
    return {
        "pong": True,
        "connected": True,
        "blender_version": ver_str,
        "blender_version_string": str(bpy.app.version_string),
        "blender_version_tuple": ver_tuple,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "background": is_bg,
        "mode": "daemon" if is_bg else "gui",
        "render_engine": str(scene.render.engine),
        "oidn_available": _oidn_available(bpy),
        "active_blend_path": str(bpy.data.filepath or ""),
        "commands": registry.list_commands(),
    }


def _cmd_get_scene_info(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    scene = bpy.context.scene
    query = params.get("query")
    collection_filter = params.get("collection")
    include_materials = bool(params.get("include_materials", False))
    try:
        limit = int(params.get("limit", 50))
    except (TypeError, ValueError) as exc:
        raise CommandError(ERROR_INVALID_PARAMS, f"Invalid limit: {exc}") from exc
    limit = max(1, min(500, limit))

    query_lower = str(query).lower() if query else None
    objects_out: list[dict[str, Any]] = []
    matched_total = 0

    for obj in bpy.data.objects:
        if query_lower and query_lower not in obj.name.lower():
            continue
        col_names = [c.name for c in obj.users_collection]
        if collection_filter and collection_filter not in col_names:
            continue
        matched_total += 1
        if len(objects_out) >= limit:
            continue
        mat_names: list[str] = []
        if hasattr(obj.data, "materials") and obj.data is not None:
            mat_names = [m.name for m in obj.data.materials if m is not None]
        entry: dict[str, Any] = {
            "name": obj.name,
            "type": obj.type,
            "location": [round(float(v), 6) for v in obj.location],
            "rotation": [round(float(v), 6) for v in obj.rotation_euler],
            "rotation_euler": [round(float(v), 6) for v in obj.rotation_euler],
            "scale": [round(float(v), 6) for v in obj.scale],
            "dimensions": [round(float(v), 6) for v in obj.dimensions],
            "visible": not bool(obj.hide_viewport),
            "collections": col_names,
            "material_names": mat_names,
        }
        if obj.type == "MESH" and obj.data is not None:
            entry["vertices"] = len(obj.data.vertices)
            entry["polygons"] = len(obj.data.polygons)
            entry["vertex_count"] = len(obj.data.vertices)
            entry["polygon_count"] = len(obj.data.polygons)
        objects_out.append(entry)

    cameras = [o.name for o in bpy.data.objects if o.type == "CAMERA"]
    fps_val = scene.render.fps / (scene.render.fps_base or 1.0)
    result: dict[str, Any] = {
        "scene_name": scene.name,
        "frame_current": int(scene.frame_current),
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "fps": round(float(fps_val), 3),
        "render_engine": str(scene.render.engine),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "active_camera": scene.camera.name if scene.camera else None,
        "cameras": cameras,
        "world": scene.world.name if scene.world else None,
        "collections": [c.name for c in bpy.data.collections],
        "object_count": len(objects_out),
        "matched_objects": matched_total,
        "total_objects": len(bpy.data.objects),
        "objects": objects_out,
    }
    if include_materials:
        result["materials"] = [
            {
                "name": m.name,
                "use_nodes": bool(getattr(m, "use_nodes", True)),
                "users": int(m.users),
            }
            for m in bpy.data.materials
        ]
    return result


def _cmd_get_object_info(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    from mathutils import Vector  # type: ignore[import-not-found]

    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "Object 'name' must be a non-empty string")
    obj = bpy.data.objects.get(name)
    if obj is None:
        raise CommandError(ERROR_INVALID_PARAMS, f"Object not found: {name!r}")

    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    if corners:
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        world_bbox = {
            "min": [round(min(xs), 6), round(min(ys), 6), round(min(zs), 6)],
            "max": [round(max(xs), 6), round(max(ys), 6), round(max(zs), 6)],
        }
    else:
        world_bbox = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}

    materials: list[dict[str, Any]] = []
    if obj.data is not None and hasattr(obj.data, "materials"):
        for mat in obj.data.materials:
            if mat is not None:
                materials.append(_summarize_material_nodes(mat))

    custom_props: dict[str, Any] = {}
    for k in obj.keys():
        if k == "_RNA_UI":
            continue
        custom_props[str(k)] = _json_safe_value(obj[k])

    info: dict[str, Any] = {
        "name": obj.name,
        "type": obj.type,
        "location": [round(float(v), 6) for v in obj.location],
        "rotation_euler": [round(float(v), 6) for v in obj.rotation_euler],
        "scale": [round(float(v), 6) for v in obj.scale],
        "dimensions": [round(float(v), 6) for v in obj.dimensions],
        "parent": obj.parent.name if obj.parent else None,
        "children": [c.name for c in obj.children],
        "collections": [c.name for c in obj.users_collection],
        "world_bbox": world_bbox,
        "modifiers": [{"name": m.name, "type": m.type} for m in obj.modifiers],
        "materials": materials,
        "custom_properties": custom_props,
    }
    if obj.type == "MESH" and obj.data is not None:
        info["mesh"] = {
            "vertices": len(obj.data.vertices),
            "edges": len(obj.data.edges),
            "polygons": len(obj.data.polygons),
        }
    return info


def _cmd_get_material_info(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "Material 'name' must be a non-empty string")
    mat = bpy.data.materials.get(name)
    if mat is None:
        raise CommandError(ERROR_INVALID_PARAMS, f"Material not found: {name!r}")
    return _summarize_material_nodes(mat)


def _cmd_create_or_update_object(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'name' must be a non-empty string")
    primitive = str(params.get("primitive", "")).upper()
    location = _vec3(params.get("location", [0.0, 0.0, 0.0]), "location")
    rotation = _vec3(params["rotation"], "rotation") if params.get("rotation") is not None else None
    scale = _vec3(params["scale"], "scale") if params.get("scale") is not None else None
    collection_name = params.get("collection")

    prim_map: dict[str, tuple[str, Callable[..., Any]]] = {
        "CUBE": ("MESH", bpy.ops.mesh.primitive_cube_add),
        "SPHERE": ("MESH", bpy.ops.mesh.primitive_uv_sphere_add),
        "CYLINDER": ("MESH", bpy.ops.mesh.primitive_cylinder_add),
        "CONE": ("MESH", bpy.ops.mesh.primitive_cone_add),
        "TORUS": ("MESH", bpy.ops.mesh.primitive_torus_add),
        "PLANE": ("MESH", bpy.ops.mesh.primitive_plane_add),
        "EMPTY": ("EMPTY", bpy.ops.object.empty_add),
    }
    if primitive not in prim_map:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsupported primitive {primitive!r}; expected one of {sorted(prim_map)}",
        )
    expected_type, op = prim_map[primitive]

    existing = bpy.data.objects.get(name)
    created = False
    if existing is not None and existing.type == expected_type:
        obj = existing
        obj.location = location
        if rotation is not None:
            obj.rotation_euler = rotation
        if scale is not None:
            obj.scale = scale
    else:
        if existing is not None:
            bpy.data.objects.remove(existing, do_unlink=True)
        op(location=location)
        obj = bpy.context.active_object
        if obj is None:
            raise CommandError(ERROR_EXECUTION_ERROR, f"Failed to create primitive {primitive!r}")
        obj.name = name
        if rotation is not None:
            obj.rotation_euler = rotation
        if scale is not None:
            obj.scale = scale
        created = True

    if collection_name:
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise CommandError(ERROR_INVALID_PARAMS, "'collection' must be a non-empty string")
        col = bpy.data.collections.get(collection_name)
        if col is None:
            col = bpy.data.collections.new(collection_name)
            bpy.context.scene.collection.children.link(col)
        elif col.name not in bpy.context.scene.collection.children:
            try:
                bpy.context.scene.collection.children.link(col)
            except RuntimeError:
                pass
        if obj.name not in col.objects:
            col.objects.link(obj)
        for other_col in list(obj.users_collection):
            if other_col is not col:
                other_col.objects.unlink(obj)

    cols = [c.name for c in obj.users_collection]
    return {
        "name": obj.name,
        "action": "created" if created else "updated",
        "created": created,
        "primitive": primitive,
        "type": obj.type,
        "location": [round(float(v), 6) for v in obj.location],
        "rotation": [round(float(v), 6) for v in obj.rotation_euler],
        "rotation_euler": [round(float(v), 6) for v in obj.rotation_euler],
        "scale": [round(float(v), 6) for v in obj.scale],
        "dimensions": [round(float(v), 6) for v in obj.dimensions],
        "collection": cols[0] if cols else bpy.context.scene.collection.name,
        "collections": cols,
    }


def _cmd_set_material(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    object_name = params.get("object_name")
    material_name = params.get("material_name")
    if not isinstance(object_name, str) or not object_name.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'object_name' must be a non-empty string")
    if not isinstance(material_name, str) or not material_name.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'material_name' must be a non-empty string")

    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise CommandError(ERROR_INVALID_PARAMS, f"Object not found: {object_name!r}")
    if obj.data is None or not hasattr(obj.data, "materials"):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Object {object_name!r} (type {obj.type}) does not support materials",
        )

    mat = bpy.data.materials.get(material_name)
    if mat is None:
        mat = bpy.data.materials.new(name=material_name)
    if hasattr(mat, "use_nodes"):
        try:
            mat.use_nodes = True
        except Exception:
            pass

    nt = mat.node_tree
    if nt is None:
        raise CommandError(ERROR_EXECUTION_ERROR, f"Material {material_name!r} has no node_tree")

    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        out = nt.nodes.new(type="ShaderNodeOutputMaterial")
        nt.links.new(out.inputs["Surface"], bsdf.outputs["BSDF"])

    applied: dict[str, Any] = {}
    if params.get("base_color") is not None:
        rgba = _rgba(params["base_color"], "base_color")
        bsdf.inputs["Base Color"].default_value = rgba
        applied["Base Color"] = list(rgba)
    if params.get("metallic") is not None:
        val = float(params["metallic"])
        bsdf.inputs["Metallic"].default_value = val
        applied["Metallic"] = val
    if params.get("roughness") is not None:
        val = float(params["roughness"])
        bsdf.inputs["Roughness"].default_value = val
        applied["Roughness"] = val
    if params.get("ior") is not None:
        val = float(params["ior"])
        bsdf.inputs["IOR"].default_value = val
        applied["IOR"] = val
    if params.get("transmission") is not None:
        val = float(params["transmission"])
        sock = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if sock is None:
            raise CommandError(ERROR_EXECUTION_ERROR, "Principled BSDF missing Transmission Weight socket")
        sock.default_value = val
        applied[sock.name] = val
    if params.get("emission_color") is not None:
        rgba = _rgba(params["emission_color"], "emission_color")
        bsdf.inputs["Emission Color"].default_value = rgba
        applied["Emission Color"] = list(rgba)
    if params.get("emission_strength") is not None:
        val = float(params["emission_strength"])
        bsdf.inputs["Emission Strength"].default_value = val
        applied["Emission Strength"] = val

    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat

    return {
        "object_name": obj.name,
        "material_name": mat.name,
        "sockets": applied,
        "bsdf_inputs": applied,
    }


def _find_camera_object(bpy_mod: Any, name: str) -> Any | None:
    for candidate in (name, f"Cam_{name}"):
        obj = bpy_mod.data.objects.get(candidate)
        if obj is not None and obj.type == "CAMERA":
            return obj
    return None


def _cmd_set_camera_view(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    from mathutils import Vector  # type: ignore[import-not-found]

    scene = bpy.context.scene
    preset = params.get("preset")
    location = params.get("location")
    target = params.get("target")
    lens_mm = params.get("lens_mm")
    dof_fstop = params.get("dof_fstop")

    cam: Any | None = None
    eff_loc: tuple[float, float, float] | None = None
    eff_target: tuple[float, float, float] | None = None
    eff_lens: float = 50.0
    eff_fstop: float | None = None

    if preset is not None:
        existing_cam = _find_camera_object(bpy, str(preset))
        if existing_cam is not None:
            cam = existing_cam
            scene.camera = cam
            eff_lens = float(cam.data.lens)
            eff_fstop = float(cam.data.dof.aperture_fstop) if cam.data.dof.use_dof else None
        elif str(preset) in DEFAULT_CAMERA_PRESETS:
            spec = DEFAULT_CAMERA_PRESETS[str(preset)]
            eff_loc = tuple(spec["location"])
            eff_target = tuple(spec["target"])
            eff_lens = float(spec["lens_mm"])
            eff_fstop = spec["dof_fstop"]
        else:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unknown camera preset or object: {preset!r}",
            )

    if location is not None:
        eff_loc = _vec3(location, "location")
    if target is not None:
        eff_target = _vec3(target, "target")
    if lens_mm is not None:
        eff_lens = float(lens_mm)
    if dof_fstop is not None:
        eff_fstop = float(dof_fstop)

    if cam is None:
        if scene.camera is not None and scene.camera.type == "CAMERA":
            cam = scene.camera
        else:
            cam_data = bpy.data.cameras.new("MCP_Camera")
            cam = bpy.data.objects.new("MCP_Camera", cam_data)
            scene.collection.objects.link(cam)
            scene.camera = cam

    if eff_loc is not None:
        cam.location = Vector(eff_loc)
    if eff_target is not None:
        direction = Vector(eff_target) - Vector(cam.location)
        if direction.length < 1e-6:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                "Camera 'location' and 'target' must not be identical",
            )
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        focus_dist = float(direction.length)
    else:
        focus_dist = None

    cam.data.lens = float(eff_lens)
    if eff_fstop is not None:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = float(eff_fstop)
        if focus_dist is not None:
            cam.data.dof.focus_distance = focus_dist
    elif preset is not None and preset in DEFAULT_CAMERA_PRESETS and DEFAULT_CAMERA_PRESETS[preset]["dof_fstop"] is None:
        cam.data.dof.use_dof = False

    scene.camera = cam
    return {
        "camera": cam.name,
        "camera_name": cam.name,
        "preset": preset,
        "location": [round(float(v), 6) for v in cam.location],
        "target": list(eff_target) if eff_target is not None else None,
        "rotation_euler": [round(float(v), 6) for v in cam.rotation_euler],
        "lens_mm": float(cam.data.lens),
        "dof_enabled": bool(cam.data.dof.use_dof),
        "dof_fstop": float(cam.data.dof.aperture_fstop) if cam.data.dof.use_dof else None,
    }


def _configure_blender_52_compositor_glare(
    bpy_mod: Any,
    scene: Any,
    *,
    enabled: bool,
    quality: str = "Medium",
    threshold: float = 0.85,
    size: float = 0.65,
    strength: float = 0.75,
) -> bool:
    """Configure Blender 5.2 LTS CPU Compositor Fog Glow node group cleanly."""
    if not enabled:
        scene.render.use_compositing = False
        return False

    scene.render.use_compositing = True
    scene.render.compositor_device = "CPU"

    tree = bpy_mod.data.node_groups.get("MCP_LabCompositor")
    if tree is None or tree.bl_idname != "CompositorNodeTree":
        tree = bpy_mod.data.node_groups.new("MCP_LabCompositor", "CompositorNodeTree")
    scene.compositing_node_group = tree

    tree.nodes.clear()
    tree.links.clear()
    has_image_out = any(
        getattr(item, "in_out", None) == "OUTPUT" and item.name == "Image"
        for item in tree.interface.items_tree
    )
    if not has_image_out:
        tree.interface.new_socket(
            name="Image",
            in_out="OUTPUT",
            socket_type="NodeSocketColor",
        )

    rlayers = tree.nodes.new(type="CompositorNodeRLayers")
    glare = tree.nodes.new(type="CompositorNodeGlare")
    out = tree.nodes.new(type="NodeGroupOutput")

    if "Type" in glare.inputs:
        glare.inputs["Type"].default_value = "Fog Glow"
    if "Quality" in glare.inputs:
        glare.inputs["Quality"].default_value = quality
    if "Threshold" in glare.inputs:
        glare.inputs["Threshold"].default_value = float(threshold)
    if "Size" in glare.inputs:
        glare.inputs["Size"].default_value = float(size)
    if "Strength" in glare.inputs:
        glare.inputs["Strength"].default_value = float(strength)

    tree.links.new(glare.inputs["Image"], rlayers.outputs["Image"])
    tree.links.new(out.inputs["Image"], glare.outputs["Image"])
    return True


def _assert_no_forbidden_compositor_output_nodes(bpy_mod: Any) -> None:
    """Refuse jailed still rendering if any CompositorNodeTree has CompositorNodeOutputFile."""
    queue: list[Any] = []
    seen_ids: set[int] = set()

    def _enqueue(tree: Any) -> None:
        if tree is None:
            return
        key = tree.as_pointer() if hasattr(tree, "as_pointer") else id(tree)
        if key not in seen_ids:
            seen_ids.add(key)
            queue.append(tree)

    for ng in getattr(bpy_mod.data, "node_groups", ()):
        _enqueue(ng)
    for sc in getattr(bpy_mod.data, "scenes", ()):
        _enqueue(getattr(sc, "compositing_node_group", None))
        _enqueue(getattr(sc, "node_tree", None))
        seq_ed = getattr(sc, "sequence_editor", None)
        if seq_ed is not None:
            for s_coll_name in ("strips_all", "sequences_all"):
                s_coll = getattr(seq_ed, s_coll_name, None)
                if s_coll is None or isinstance(s_coll, (str, bytes)):
                    continue
                try:
                    for s_item in s_coll:
                        _enqueue(getattr(s_item, "node_group", None))
                        for s_mod in getattr(s_item, "modifiers", ()) or ():
                            _enqueue(getattr(s_mod, "node_group", None))
                except TypeError:
                    pass

    while queue:
        tree = queue.pop()
        is_comp = (
            getattr(tree, "bl_idname", "") == "CompositorNodeTree"
            or getattr(tree, "type", "") == "COMPOSITING"
        )
        for node in getattr(tree, "nodes", ()):
            if is_comp and (
                getattr(node, "bl_idname", "") == "CompositorNodeOutputFile"
                or getattr(node, "type", "") == "OUTPUT_FILE"
            ):
                raise CommandError(
                    ERROR_SANDBOX_VIOLATION,
                    "CompositorNodeOutputFile is forbidden during jailed rendering",
                )
            sub_tree = getattr(node, "node_tree", None)
            if sub_tree is not None:
                _enqueue(sub_tree)


_RENDER_DISABLE_FLAGS: tuple[str, ...] = (
    "use_sequencer",
    "use_multiview",
    "use_render_cache",
    "use_texture_cache",
    "use_auto_generate_texture_cache",
    "use_placeholder",
    "use_save_buffers",
)

_GUARDED_ANIM_DATA_PATH_TOKENS: tuple[str, ...] = (
    "use_multiview",
    "use_render_cache",
    "use_texture_cache",
    "use_auto_generate_texture_cache",
    "use_placeholder",
    "use_save_buffers",
    "use_preview",
    "use_sequencer",
    "use_disk_cache",
    "use_external",
    "bake_target",
    "export_manta_script",
    "surface_format",
    "rigidbody_world.enabled",
    # Verified 0-collision write-surface, OSL, CPU-contract & cache tokens:
    "shading_system",
    "custom_mode",
    "compositor_device",
    "cycles.device",
    "use_overwrite",
    "use_library_path",
    "use_custom_path",
    "use_cache_raw",
    "use_cache_final",
    "use_prefetch",
    "proxy_storage",
    "use_autopack",
)

# Exhaustive 37-struct Blender 5.2.5 LTS animation-machinery RNA closure + CompositorNodeOutputFile.
_META_ANIM_STRUCT_TYPES: frozenset[str] = frozenset(
    {
        "AnimData",
        "AnimDataDrivers",
        "FCurve",
        "FCurveKeyframePoints",
        "FCurveModifiers",
        "FCurveSample",
        "Keyframe",
        "Driver",
        "ChannelDriverVariables",
        "DriverVariable",
        "DriverTarget",
        "FModifier",
        "FModifierCycles",
        "FModifierEnvelope",
        "FModifierEnvelopeControlPoint",
        "FModifierFunctionGenerator",
        "FModifierGenerator",
        "FModifierLimits",
        "FModifierNoise",
        "FModifierSmooth",
        "FModifierStepped",
        "NlaTracks",
        "NlaTrack",
        "NlaStrips",
        "NlaStrip",
        "NlaStripFCurves",
        "Action",
        "ActionLayers",
        "ActionLayer",
        "ActionStrips",
        "ActionStrip",
        "ActionKeyframeStrip",
        "ActionChannelbags",
        "ActionChannelbag",
        "ActionSlots",
        "ActionSlot",
        "ActionGroup",
        "ActionPoseMarkers",
        "CompositorNodeOutputFile",
    }
)

# Empirically verified 0-collision animation-machinery RNA attribute segments across Blender 5.2.5 LTS.
# Explicitly excludes colliding bare names (`mode`, `type`, `use_hair_dynamics`, `is_solo`, `groups`,
# `layers`, `action`); non-terminal `action` and `.mute`/`.is_solo` are handled structurally.
_META_ANIM_PATH_SEGMENTS: frozenset[str] = frozenset(
    {
        "animation_data",
        "action_slot_handle",
        "action_slot_handle_tweak_storage",
        "action_tweak_storage",
        "use_tweak_mode",
        "use_nla",
        "nla_tracks",
        "action_influence",
        "action_extrapolation",
        "action_blend_type",
        "channelbags",
        "action_slot",
        "action_suitable_slots",
        "fcurves",
        "drivers",
        "driver",
        "slots",
        "pose_markers",
    }
)

_UDIM_NUM_RE = re.compile(r"(?<!\d)1\d{3}(?!\d)")


def _obj_ptr(obj: Any) -> int:
    """Return a stable integer identity for a Blender RNA struct/ID (`as_pointer()`) or Python object."""
    as_ptr = getattr(obj, "as_pointer", None)
    if callable(as_ptr):
        try:
            ptr = as_ptr()
            if isinstance(ptr, int) and ptr != 0:
                return ptr
        except Exception:
            pass
    return id(obj)


def _point_cache_uses_disk(pc: Any) -> bool:
    """Return True if a PointCache or ANY slot in its `point_caches` collection uses disk or external I/O."""
    if pc is None:
        return False
    if getattr(pc, "use_disk_cache", False) or getattr(pc, "use_external", False):
        return True
    for item in getattr(pc, "point_caches", ()):
        if getattr(item, "use_disk_cache", False) or getattr(item, "use_external", False):
            return True
    return False


def _iter_action_fcurves_with_slot(action: Any) -> Any:
    """Yield deduplicated `(slot_handle, fcurve)` across Blender 5.x layered Actions and legacy `.fcurves`."""
    seen_fc_ptrs: set[int] = set()
    for layer in getattr(action, "layers", ()) or ():
        for strip in getattr(layer, "strips", ()) or ():
            for cbag in getattr(strip, "channelbags", ()) or ():
                raw_slot = getattr(cbag, "slot_handle", None)
                slot_handle = raw_slot if isinstance(raw_slot, int) and raw_slot != 0 else None
                for fc in getattr(cbag, "fcurves", ()) or ():
                    fc_ptr = _obj_ptr(fc)
                    if fc_ptr not in seen_fc_ptrs:
                        seen_fc_ptrs.add(fc_ptr)
                        yield slot_handle, fc
    for fc in getattr(action, "fcurves", ()) or ():
        fc_ptr = _obj_ptr(fc)
        if fc_ptr not in seen_fc_ptrs:
            seen_fc_ptrs.add(fc_ptr)
            yield None, fc


def _iter_all_action_fcurves(bpy_mod: Any) -> Any:
    """Yield every FCurve across Blender 5.x layered Actions (and legacy `.fcurves` if present)."""
    seen_fc_ptrs: set[int] = set()
    for action in getattr(getattr(bpy_mod, "data", None), "actions", ()) or ():
        for _slot_handle, fc in _iter_action_fcurves_with_slot(action):
            fc_ptr = _obj_ptr(fc)
            if fc_ptr not in seen_fc_ptrs:
                seen_fc_ptrs.add(fc_ptr)
                yield fc


def _iter_nla_strips(strips: Any) -> Any:
    """Yield every NLA strip, recursing into nested META strips."""
    stack = list(strips or ())
    seen_ptrs: set[int] = set()
    while stack:
        strip = stack.pop()
        if strip is None:
            continue
        s_ptr = _obj_ptr(strip)
        if s_ptr in seen_ptrs:
            continue
        seen_ptrs.add(s_ptr)
        yield strip
        nested = getattr(strip, "strips", None)
        if nested is not None and not isinstance(nested, (str, bytes)):
            try:
                stack.extend(nested)
            except TypeError:
                pass


def _iter_all_anim_owners(bpy_mod: Any) -> list[Any]:
    """Enumerate ALL Blender IDs and embedded sub-IDs that can own `animation_data` via BFS.

    Seeds from `bpy.data.all_ids` (falling back to iterating all collection-like attributes on
    `bpy.data` in pure-Python mocks), plus `bpy.data.shape_keys` and primary ID collections, and
    recursively visits embedded sub-IDs absent from `bpy.data.all_ids` (`Material.node_tree`,
    `World.node_tree`, `Light.node_tree`, `Texture.node_tree`, `FreestyleLineStyle.node_tree`,
    `shape_keys`, `compositing_node_group`, `node.node_tree`, and `node_group` references).
    """
    data = getattr(bpy_mod, "data", None)
    if data is None:
        return []

    owners: list[Any] = []
    visited_ptrs: set[int] = set()
    queue: list[Any] = []

    def _enqueue(item: Any) -> None:
        if item is None or isinstance(item, (bool, int, float, str, bytes)):
            return
        ptr = _obj_ptr(item)
        if ptr in visited_ptrs:
            return
        visited_ptrs.add(ptr)
        queue.append(item)

    def _enqueue_iter(coll: Any) -> None:
        if coll is None or isinstance(coll, (bool, int, float, str, bytes, dict)):
            return
        try:
            it = iter(coll)
        except TypeError:
            return
        for elem in it:
            _enqueue(elem)

    before_count = len(queue)
    _enqueue_iter(getattr(data, "all_ids", None))
    if len(queue) == before_count:
        for attr_name in dir(data):
            if attr_name.startswith("_") or attr_name in (
                "all_ids",
                "filepath",
                "is_dirty",
                "is_saved",
                "use_autopack",
                "version",
                "bl_rna",
                "rna_type",
            ):
                continue
            try:
                val = getattr(data, attr_name)
            except Exception:
                continue
            if callable(val):
                continue
            _enqueue_iter(val)

    for coll_name in (
        "shape_keys",
        "objects",
        "scenes",
        "materials",
        "worlds",
        "lights",
        "textures",
        "linestyles",
        "node_groups",
        "cameras",
        "particles",
    ):
        _enqueue_iter(getattr(data, coll_name, None))

    idx = 0
    while idx < len(queue):
        item = queue[idx]
        idx += 1
        owners.append(item)

        for sub_attr in ("node_tree", "shape_keys", "compositing_node_group", "node_group"):
            try:
                sub = getattr(item, sub_attr, None)
            except Exception:
                sub = None
            if sub is not None:
                _enqueue(sub)

        nodes = getattr(item, "nodes", None)
        if nodes is not None and not isinstance(nodes, (str, bytes)):
            try:
                for node in nodes:
                    nt = getattr(node, "node_tree", None)
                    if nt is not None:
                        _enqueue(nt)
            except TypeError:
                pass

        mods = getattr(item, "modifiers", None)
        if mods is not None and not isinstance(mods, (str, bytes)):
            try:
                for mod in mods:
                    ng = getattr(mod, "node_group", None)
                    if ng is not None:
                        _enqueue(ng)
            except TypeError:
                pass

        seq_ed = getattr(item, "sequence_editor", None)
        if seq_ed is not None:
            for s_coll_name in ("strips_all", "sequences_all"):
                s_coll = getattr(seq_ed, s_coll_name, None)
                if s_coll is None or isinstance(s_coll, (str, bytes)):
                    continue
                try:
                    for s_item in s_coll:
                        s_ng = getattr(s_item, "node_group", None)
                        if s_ng is not None:
                            _enqueue(s_ng)
                        for s_mod in getattr(s_item, "modifiers", ()) or ():
                            sm_ng = getattr(s_mod, "node_group", None)
                            if sm_ng is not None:
                                _enqueue(sm_ng)
                except TypeError:
                    pass

    return owners


def _parse_direct_single_modifier_path(mod_dp: str) -> tuple[bool, str | int | None]:
    """Parse `mod_dp` strictly as a single `modifiers[<key>]` subscript with zero trailing chain.

    Returns `(True, key)` (`str` unescaped modifier name or `int` signed index) IF AND ONLY IF
    `mod_dp` starts with `"modifiers["`, contains a single quoted string (`"..."` / `'...'` with
    backslash escape handling) or ASCII signed integer `[+-]?[0-9]+`, and the matching closing `"]"`
    is at `len(mod_dp) - 1`. Returns `(False, None)` for `modifiers.active`, compound paths such as
    `modifiers["Mir"].mirror_object.modifiers.active` or `modifiers[0].foo`, or malformed subscripts.
    """
    prefix = "modifiers["
    n = len(mod_dp)
    if not mod_dp.startswith(prefix) or n <= len(prefix) + 1:
        return False, None
    i = len(prefix)
    ch = mod_dp[i]
    if ch in ('"', "'"):
        quote = ch
        i += 1
        chars: list[str] = []
        while i < n:
            c = mod_dp[i]
            if c == "\\":
                if i + 1 >= n:
                    return False, None
                nxt = mod_dp[i + 1]
                if nxt == "n":
                    chars.append("\n")
                elif nxt == "r":
                    chars.append("\r")
                elif nxt == "t":
                    chars.append("\t")
                else:
                    chars.append(nxt)
                i += 2
                continue
            if c == quote:
                if i + 1 == n - 1 and mod_dp[i + 1] == "]":
                    return True, "".join(chars)
                return False, None
            chars.append(c)
            i += 1
        return False, None
    if mod_dp[-1] != "]":
        return False, None
    num_str = mod_dp[i:-1]
    if not num_str:
        return False, None
    digits = num_str[1:] if num_str[0] in ("+", "-") else num_str
    if not digits or not digits.isascii() or not digits.isdigit():
        return False, None
    return True, int(num_str)


def _is_direct_single_modifier_path(mod_dp: str) -> bool:
    """Return True iff `mod_dp` is strictly a single `modifiers[<key>]` subscript with no trailing chain."""
    ok, _key = _parse_direct_single_modifier_path(mod_dp)
    return ok


def _iter_rna_attr_segments(rna_path: str) -> list[str]:
    """Extract RNA attribute identifiers outside `[...]` subscripts (quote/escape-aware)."""
    segments: list[str] = []
    n = len(rna_path)
    i = 0
    while i < n:
        ch = rna_path[i]
        if ch == ".":
            i += 1
            continue
        if ch == "[":
            i += 1
            while i < n:
                c = rna_path[i]
                if c in ('"', "'"):
                    q = c
                    i += 1
                    while i < n:
                        if rna_path[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if rna_path[i] == q:
                            i += 1
                            break
                        i += 1
                    continue
                if c == "]":
                    i += 1
                    break
                i += 1
            continue
        start = i
        while i < n and rna_path[i] not in (".", "["):
            i += 1
        seg = rna_path[start:i].strip()
        if seg:
            segments.append(seg)
    return segments


def _is_meta_anim_struct(obj: Any) -> bool:
    """Return True iff `obj` is one of the 37 animation-machinery RNA structs or `CompositorNodeOutputFile`."""
    if obj is None:
        return False
    if getattr(obj, "bl_idname", "") == "CompositorNodeOutputFile":
        return True
    rna = getattr(obj, "bl_rna", None)
    seen_rna: set[int] = set()
    while rna is not None:
        r_id = id(rna)
        if r_id in seen_rna:
            break
        seen_rna.add(r_id)
        ident = getattr(rna, "identifier", None)
        if isinstance(ident, str) and ident in _META_ANIM_STRUCT_TYPES:
            return True
        rna = getattr(rna, "base", None)
    for cls in type(obj).__mro__:
        if cls.__name__ in _META_ANIM_STRUCT_TYPES:
            return True
    return False


def _iter_mod_suffixes(mod_dp: str) -> list[str]:
    """Return right-to-left modifier and hair-cloth RNA path suffixes."""
    suffixes: list[str] = []
    for active_suffix in ("modifiers.active", "particle_systems.active.cloth"):
        if mod_dp == active_suffix or mod_dp.endswith(f".{active_suffix}"):
            suffixes.append(active_suffix)
    for marker in ("modifiers[", "particle_systems["):
        pos = mod_dp.rfind(marker)
        while pos != -1:
            if pos == 0 or mod_dp[pos - 1] == ".":
                suffixes.append(mod_dp[pos:])
            pos = mod_dp.rfind(marker, 0, pos)
    return suffixes


@contextlib.contextmanager
def _guard_simulation_disk_caches(
    bpy_mod: Any,
    *,
    clear_meta_driver_paths: bool = True,
) -> Any:
    """Disable all physics/simulation/OSL disk I/O and re-arming/meta-animation FCurves & drivers.

    Crucial Blender 5.2.5 LTS invariants verified empirically:
      1. NEVER toggle `PointCache.use_disk_cache` or `PointCache.use_external` directly: restoring `True`
         invokes `BKE_ptcache_toggle_disk_cache()` which flushes RAM `mem_cache` to disk in `finally`,
         and writing `rigidbody_world.point_cache.use_disk_cache` triggers a Blender 5.2.5 C SIGSEGV.
      2. Disabling `mod.show_viewport = False` + `mod.show_render = False` on `FLUID` (all types,
         plus `domain_settings.export_manta_script = False`) and on disk/external-armed `CLOTH`,
         `SOFT_BODY`, `DYNAMIC_PAINT` (including `surface_format == "IMAGE"`), `PARTICLE_SYSTEM`
         (including Hair Dynamics `ps.cloth.point_cache`), plus `rbw.enabled = False` on disk/external-armed
         `RigidBodyWorld`, `bake_target = "PACKED"` on `"DISK"` `NodesModifier` / `NodesModifierBake`,
         `sc.cycles.shading_system = False` (OSL shader `.oso` writes), and `cam.custom_mode = "INTERNAL"`
         (Custom OSL camera `.oso` writes even when `shading_system=False`) achieves 0 writes to arbitrary
         paths and `$TMPDIR`, 0 segfaults, and 100% exact restoration (including on exceptions).
      3. Closed fixed-point meta-animation neutralization: unconditionally mutes ALL FCurves & Drivers
         targeting animation-machinery structs/routing (`_META_ANIM_PATH_SEGMENTS`, non-terminal `action`,
         and `_META_ANIM_STRUCT_TYPES` via `path_resolve()`), even in zero-physics scenes (protecting
         `Scene.render.use_multiview`). Because Blender 5.2.5 LTS ignores `drv.mute = True` on Drivers
         targeting `AnimData.action_slot_handle` and `NlaStrip.action_slot_handle`, every meta-animation
         FCurve/Driver also clears `data_path = ""` when `clear_meta_driver_paths=True` (restored BEFORE
         `mute` via `reversed(saved)`) followed by a guarded `view_layer.update()` to flush stale CoW slots.
         Non-meta guarded Drivers retain their `data_path` (only `mute = True`), and `export_scene("blend")`
         passes `clear_meta_driver_paths=False` so `.blend` copies never serialize `data_path=""`; in that
         mode, if any unblanked meta-animation driver/FCurve exists, slot-narrowing is bypassed on Actions
         bound to guarded objects so unblanked `action_slot_handle` drivers cannot hijack unmuted benign
         slots mid-save. `bpy.data.use_autopack` is also saved and temporarily disabled (`False`) so
         `wm.save_as_mainfile(copy=True)` cannot trigger `BKE_packedfile_pack_all()` on outside-jail files.
    """
    saved: list[tuple[Any, str, Any]] = []
    saved_keys: set[tuple[int, str]] = set()

    def _save_set(target: Any, attr: str, value: Any) -> None:
        if target is not None and hasattr(target, attr):
            key = (_obj_ptr(target), attr)
            if key in saved_keys:
                return
            prev = getattr(target, attr)
            if prev != value:
                saved_keys.add(key)
                saved.append((target, attr, prev))
                setattr(target, attr, value)

    try:
        guarded_mod_names: set[str] = set()
        guarded_mod_ptrs: set[int] = set()
        guarded_mod_indices: set[int] = set()
        guarded_objs: list[Any] = []
        seen_guarded_obj_ptrs: set[int] = set()

        def _record_guarded_mod(
            owner_obj: Any, mod_idx: int, mod_obj: Any, total_mods: int | None
        ) -> None:
            guarded_mod_names.add(str(getattr(mod_obj, "name", "")))
            guarded_mod_ptrs.add(_obj_ptr(mod_obj))
            guarded_mod_indices.add(mod_idx)
            if total_mods is not None:
                guarded_mod_indices.add(mod_idx - total_mods)
            obj_ptr = _obj_ptr(owner_obj)
            if obj_ptr not in seen_guarded_obj_ptrs:
                seen_guarded_obj_ptrs.add(obj_ptr)
                guarded_objs.append(owner_obj)

        for obj in getattr(bpy_mod.data, "objects", ()) or ():
            mods = getattr(obj, "modifiers", ())
            try:
                total_mods: int | None = len(mods)
            except TypeError:
                total_mods = None
            for mod_idx, mod in enumerate(mods):
                mtype = getattr(mod, "type", "")
                if mtype == "FLUID":
                    _record_guarded_mod(obj, mod_idx, mod, total_mods)
                    _save_set(mod, "show_viewport", False)
                    _save_set(mod, "show_render", False)
                    ds = getattr(mod, "domain_settings", None)
                    if ds is not None:
                        _save_set(ds, "export_manta_script", False)
                elif mtype in ("CLOTH", "SOFT_BODY"):
                    if _point_cache_uses_disk(getattr(mod, "point_cache", None)):
                        _record_guarded_mod(obj, mod_idx, mod, total_mods)
                        _save_set(mod, "show_viewport", False)
                        _save_set(mod, "show_render", False)
                elif mtype == "DYNAMIC_PAINT":
                    cs = getattr(mod, "canvas_settings", None)
                    if cs is not None and any(
                        _point_cache_uses_disk(getattr(surf, "point_cache", None))
                        or getattr(surf, "surface_format", "") == "IMAGE"
                        for surf in getattr(cs, "canvas_surfaces", ())
                    ):
                        _record_guarded_mod(obj, mod_idx, mod, total_mods)
                        _save_set(mod, "show_viewport", False)
                        _save_set(mod, "show_render", False)
                elif mtype == "PARTICLE_SYSTEM":
                    ps = getattr(mod, "particle_system", None)
                    ps_cloth = getattr(ps, "cloth", None) if ps is not None else None
                    if ps is not None and (
                        _point_cache_uses_disk(getattr(ps, "point_cache", None))
                        or _point_cache_uses_disk(getattr(ps_cloth, "point_cache", None))
                    ):
                        _record_guarded_mod(obj, mod_idx, mod, total_mods)
                        if ps_cloth is not None:
                            guarded_mod_ptrs.add(_obj_ptr(ps_cloth))
                        _save_set(mod, "show_viewport", False)
                        _save_set(mod, "show_render", False)
                elif mtype == "NODES":
                    if getattr(mod, "bake_target", None) == "DISK":
                        _save_set(mod, "bake_target", "PACKED")
                    for bake in getattr(mod, "bakes", ()):
                        if getattr(bake, "bake_target", None) == "DISK":
                            _save_set(bake, "bake_target", "PACKED")
            obj_data = getattr(obj, "data", None)
            if obj_data is not None and getattr(obj_data, "custom_mode", None) == "EXTERNAL":
                _save_set(obj_data, "custom_mode", "INTERNAL")

        scenes_to_check = list(getattr(bpy_mod.data, "scenes", ()) or ())
        ctx_scene = getattr(getattr(bpy_mod, "context", None), "scene", None)
        if ctx_scene is not None and all(_obj_ptr(s) != _obj_ptr(ctx_scene) for s in scenes_to_check):
            scenes_to_check.append(ctx_scene)
        for sc_item in scenes_to_check:
            rbw = getattr(sc_item, "rigidbody_world", None)
            if rbw is not None and _point_cache_uses_disk(getattr(rbw, "point_cache", None)):
                _save_set(rbw, "enabled", False)
            sc_cycles = getattr(sc_item, "cycles", None)
            if sc_cycles is not None and getattr(sc_cycles, "shading_system", False):
                _save_set(sc_cycles, "shading_system", False)

        for cam_item in getattr(bpy_mod.data, "cameras", ()) or ():
            if getattr(cam_item, "custom_mode", None) == "EXTERNAL":
                _save_set(cam_item, "custom_mode", "INTERNAL")

        data_obj = getattr(bpy_mod, "data", None)
        if data_obj is not None and getattr(data_obj, "use_autopack", False):
            _save_set(data_obj, "use_autopack", False)

        # Enumerate ALL animation_data owners, ALL Actions (including tweak_storage / NLA /
        # ActionConstraint / linked / embedded), and exact owner & Blender 5.x slot bindings.
        all_anim_owners = _iter_all_anim_owners(bpy_mod)
        all_actions: list[Any] = []
        seen_action_ptrs: set[int] = set()
        action_owners: dict[int, list[Any]] = {}
        action_owner_ptrs: dict[int, set[int]] = {}
        action_slot_owners: dict[tuple[int, int], list[Any]] = {}
        action_slot_owner_ptrs: dict[tuple[int, int], set[int]] = {}
        action_unslotted_owners: dict[int, list[Any]] = {}
        action_unslotted_owner_ptrs: dict[int, set[int]] = {}

        def _register_action(act: Any) -> int | None:
            if act is None:
                return None
            a_ptr = _obj_ptr(act)
            if a_ptr not in seen_action_ptrs:
                seen_action_ptrs.add(a_ptr)
                all_actions.append(act)
            return a_ptr

        def _bind_action_owner(act: Any, slot_handle: Any, owner_item: Any) -> None:
            a_ptr = _register_action(act)
            if a_ptr is None:
                return
            o_ptr = _obj_ptr(owner_item)
            o_set = action_owner_ptrs.setdefault(a_ptr, set())
            if o_ptr not in o_set:
                o_set.add(o_ptr)
                action_owners.setdefault(a_ptr, []).append(owner_item)
            if isinstance(slot_handle, int) and slot_handle != 0:
                s_key = (a_ptr, slot_handle)
                s_set = action_slot_owner_ptrs.setdefault(s_key, set())
                if o_ptr not in s_set:
                    s_set.add(o_ptr)
                    action_slot_owners.setdefault(s_key, []).append(owner_item)
            else:
                u_set = action_unslotted_owner_ptrs.setdefault(a_ptr, set())
                if o_ptr not in u_set:
                    u_set.add(o_ptr)
                    action_unslotted_owners.setdefault(a_ptr, []).append(owner_item)

        for act in getattr(getattr(bpy_mod, "data", None), "actions", ()) or ():
            _register_action(act)

        for id_item in all_anim_owners:
            ad = getattr(id_item, "animation_data", None)
            if ad is not None:
                ad_act = getattr(ad, "action", None)
                if ad_act is not None:
                    _bind_action_owner(ad_act, getattr(ad, "action_slot_handle", None), id_item)
                ad_tweak_act = getattr(ad, "action_tweak_storage", None)
                if ad_tweak_act is not None:
                    _bind_action_owner(
                        ad_tweak_act,
                        getattr(ad, "action_slot_handle_tweak_storage", None),
                        id_item,
                    )
                for track in getattr(ad, "nla_tracks", ()) or ():
                    for strip in _iter_nla_strips(getattr(track, "strips", ())):
                        s_act = getattr(strip, "action", None)
                        if s_act is not None:
                            _bind_action_owner(
                                s_act, getattr(strip, "action_slot_handle", None), id_item
                            )
            for con in getattr(id_item, "constraints", ()) or ():
                con_act = getattr(con, "action", None)
                if con_act is not None:
                    _register_action(con_act)
            pose = getattr(id_item, "pose", None)
            if pose is not None:
                for pbone in getattr(pose, "bones", ()) or ():
                    for con in getattr(pbone, "constraints", ()) or ():
                        con_act = getattr(con, "action", None)
                        if con_act is not None:
                            _register_action(con_act)

        def _mock_fallback_is_guarded(mod_dp: str) -> bool:
            """Fail-closed fallback when `path_resolve` is absent (pure-Python unit mocks)."""
            ok, key = _parse_direct_single_modifier_path(mod_dp)
            if not ok:
                return True
            if isinstance(key, str):
                return key in guarded_mod_names
            if isinstance(key, int):
                return key in guarded_mod_indices
            return True

        def _resolve_target_obj(root_obj: Any, rna_path: str) -> tuple[bool, Any]:
            if not hasattr(root_obj, "path_resolve"):
                return False, None
            try:
                target = root_obj.path_resolve(rna_path)
            except Exception:
                return True, None
            return True, target

        def _resolve_target_ptr(root_obj: Any, rna_path: str) -> tuple[bool, int | None]:
            has_pr, target = _resolve_target_obj(root_obj, rna_path)
            if not has_pr or target is None:
                return has_pr, None
            return True, _obj_ptr(target)

        has_unblanked_meta_anim = False

        def _get_bound_owners(action: Any, slot_handle: int | None) -> list[Any]:
            bound_owners: list[Any] = []
            if action is None:
                return bound_owners
            act_ptr = _obj_ptr(action)
            widen_slot_owners = (
                not clear_meta_driver_paths
                and has_unblanked_meta_anim
                and bool(action_owner_ptrs.get(act_ptr, set()) & seen_guarded_obj_ptrs)
            )
            if (
                not widen_slot_owners
                and slot_handle is not None
                and slot_handle != 0
                and (act_ptr, slot_handle) in action_slot_owners
            ):
                seen_b: set[int] = set()
                for cand in action_slot_owners[(act_ptr, slot_handle)]:
                    c_ptr = _obj_ptr(cand)
                    if c_ptr not in seen_b:
                        seen_b.add(c_ptr)
                        bound_owners.append(cand)
                for cand in action_unslotted_owners.get(act_ptr, ()):
                    c_ptr = _obj_ptr(cand)
                    if c_ptr not in seen_b:
                        seen_b.add(c_ptr)
                        bound_owners.append(cand)
            else:
                bound_owners = action_owners.get(act_ptr, [])
            return bound_owners

        def _any_suffix_hits_guarded(mod_dp: str) -> bool:
            for suffix in _iter_mod_suffixes(mod_dp):
                for g_obj in guarded_objs:
                    _h, g_ptr = _resolve_target_ptr(g_obj, suffix)
                    if g_ptr is not None and g_ptr in guarded_mod_ptrs:
                        return True
            return False

        def _is_meta_anim_path(
            dp: str,
            owner: Any = None,
            action: Any = None,
            slot_handle: int | None = None,
        ) -> bool:
            segs = _iter_rna_attr_segments(dp)
            if any(seg in _META_ANIM_PATH_SEGMENTS for seg in segs):
                return True
            if len(segs) >= 2 and "action" in segs[:-1]:
                return True
            if "." not in dp:
                return False
            parent_dp = dp.rsplit(".", 1)[0]
            if owner is not None:
                _h, target = _resolve_target_obj(owner, parent_dp)
                return _is_meta_anim_struct(target)
            bound_owners = _get_bound_owners(action, slot_handle)
            for cand_owner in (bound_owners if bound_owners else all_anim_owners):
                _h, target = _resolve_target_obj(cand_owner, parent_dp)
                if _is_meta_anim_struct(target):
                    return True
            return False

        def _classify_guarded_anim_path(
            dp: str,
            owner: Any = None,
            action: Any = None,
            slot_handle: int | None = None,
        ) -> tuple[bool, bool]:
            """Classify `dp` as `(is_guarded, is_meta_animation)`.

            Meta-animation and token guards run UNCONDITIONALLY before the `guarded_mod_ptrs`
            short-circuit so zero-physics scenes (e.g. `Scene.render.use_multiview` +
            `animation_data.drivers[0].mute`) remain 100% protected.
            """
            if not dp:
                return False, False
            if _is_meta_anim_path(dp, owner=owner, action=action, slot_handle=slot_handle):
                return True, True
            if any(tok in dp for tok in _GUARDED_ANIM_DATA_PATH_TOKENS):
                return True, False
            if not (guarded_mod_ptrs or guarded_mod_names or guarded_mod_indices):
                return False, False
            if not (dp.endswith(".show_viewport") or dp.endswith(".show_render")):
                return False, False
            mod_dp = dp.rsplit(".", 1)[0]

            # Branch 1: Driver attached to a specific `owner` ID or embedded sub-ID.
            if owner is not None:
                has_pr, t_ptr = _resolve_target_ptr(owner, mod_dp)
                if has_pr:
                    if t_ptr is not None:
                        return (t_ptr in guarded_mod_ptrs), False
                    return bool(guarded_mod_ptrs), False
                return _mock_fallback_is_guarded(mod_dp), False

            # Branch 2: Action FCurve belonging to `action` (with optional Blender 5.x `slot_handle`).
            is_direct_single = _is_direct_single_modifier_path(mod_dp)
            is_direct_active = mod_dp == "modifiers.active"
            bound_owners = _get_bound_owners(action, slot_handle)

            if bound_owners:
                any_bound_has_pr = False
                resolved_any = False
                unresolved_any = False
                unresolved_guarded = False
                for cand_owner in bound_owners:
                    has_pr, t_ptr = _resolve_target_ptr(cand_owner, mod_dp)
                    if not has_pr:
                        continue
                    any_bound_has_pr = True
                    if t_ptr is not None:
                        resolved_any = True
                        if t_ptr in guarded_mod_ptrs:
                            return True, False
                    else:
                        unresolved_any = True
                        if _obj_ptr(cand_owner) in seen_guarded_obj_ptrs:
                            unresolved_guarded = True

                if not is_direct_single and not is_direct_active:
                    for anim_owner in all_anim_owners:
                        _h, a_ptr = _resolve_target_ptr(anim_owner, mod_dp)
                        if a_ptr is not None and a_ptr in guarded_mod_ptrs:
                            return True, False

                if any_bound_has_pr:
                    if is_direct_single:
                        if not unresolved_guarded:
                            return False, False
                        return bool(guarded_mod_ptrs), False
                    if resolved_any and not unresolved_any:
                        return False, False
                    if _any_suffix_hits_guarded(mod_dp):
                        return True, False
                    return bool(guarded_mod_ptrs), False

                return _mock_fallback_is_guarded(mod_dp), False

            # Unattached / orphan Action OR pure-Python unit mock without owner bindings.
            any_resolved_obj = False
            for g_obj in guarded_objs:
                has_pr, t_ptr = _resolve_target_ptr(g_obj, mod_dp)
                if has_pr:
                    any_resolved_obj = True
                    if t_ptr is not None and t_ptr in guarded_mod_ptrs:
                        return True, False

            if not is_direct_single:
                for anim_owner in all_anim_owners:
                    has_pr, a_ptr = _resolve_target_ptr(anim_owner, mod_dp)
                    if has_pr:
                        any_resolved_obj = True
                        if a_ptr is not None and a_ptr in guarded_mod_ptrs:
                            return True, False
                if _any_suffix_hits_guarded(mod_dp):
                    return True, False

            if any_resolved_obj:
                if is_direct_single:
                    return False, False
                return bool(guarded_mod_ptrs), False

            return _mock_fallback_is_guarded(mod_dp), False

        if not clear_meta_driver_paths and (
            guarded_mod_ptrs or guarded_mod_names or guarded_mod_indices
        ):
            for id_item in all_anim_owners:
                ad = getattr(id_item, "animation_data", None)
                if ad is not None:
                    for drv in getattr(ad, "drivers", ()) or ():
                        if _is_meta_anim_path(
                            getattr(drv, "data_path", "") or "", owner=id_item
                        ):
                            has_unblanked_meta_anim = True
                            break
                if has_unblanked_meta_anim:
                    break
            if not has_unblanked_meta_anim:
                for act in all_actions:
                    for slot_handle, fc in _iter_action_fcurves_with_slot(act):
                        if _is_meta_anim_path(
                            getattr(fc, "data_path", "") or "",
                            owner=None,
                            action=act,
                            slot_handle=slot_handle,
                        ):
                            has_unblanked_meta_anim = True
                            break
                    if has_unblanked_meta_anim:
                        break

        cleared_any_meta_path = False
        seen_muted_fc_ptrs: set[int] = set()
        for act in all_actions:
            for slot_handle, fc in _iter_action_fcurves_with_slot(act):
                fc_ptr = _obj_ptr(fc)
                if fc_ptr in seen_muted_fc_ptrs:
                    continue
                is_guarded, is_meta = _classify_guarded_anim_path(
                    getattr(fc, "data_path", "") or "",
                    owner=None,
                    action=act,
                    slot_handle=slot_handle,
                )
                if is_guarded:
                    seen_muted_fc_ptrs.add(fc_ptr)
                    _save_set(fc, "mute", True)
                    if is_meta and clear_meta_driver_paths:
                        _save_set(fc, "data_path", "")
                        cleared_any_meta_path = True

        for id_item in all_anim_owners:
            ad = getattr(id_item, "animation_data", None)
            if ad is not None:
                for drv in getattr(ad, "drivers", ()) or ():
                    is_guarded, is_meta = _classify_guarded_anim_path(
                        getattr(drv, "data_path", "") or "", owner=id_item
                    )
                    if is_guarded:
                        _save_set(drv, "mute", True)
                        if is_meta and clear_meta_driver_paths:
                            _save_set(drv, "data_path", "")
                            cleared_any_meta_path = True

        if cleared_any_meta_path:
            vl = getattr(getattr(bpy_mod, "context", None), "view_layer", None)
            vl_update = getattr(vl, "update", None)
            if callable(vl_update):
                try:
                    vl_update()
                except Exception:
                    pass

        yield
    finally:
        for target_obj, attr_name, prev_val in reversed(saved):
            try:
                setattr(target_obj, attr_name, prev_val)
            except Exception:
                pass


def _is_path_within(root_real: str, target_real: str) -> bool:
    """Return True iff `target_real` is strictly inside or equal to `root_real`."""
    try:
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _has_symlink_loop_at(path: str) -> bool:
    """Return True if resolving `path` encounters an OS symlink loop (`errno.ELOOP`)."""
    try:
        os.stat(path)
    except OSError as exc:
        return exc.errno == errno.ELOOP
    return False


def _assert_no_escaping_symlinks_in_dir(
    real_dir: str,
    allowed_root: str,
    *,
    reject_all_symlinks: bool = False,
    context: str = "output",
) -> None:
    """Scan `real_dir` via `os.scandir` and refuse escaping symlinks, symlink loops, or any symlink."""
    if not os.path.isdir(real_dir):
        return
    try:
        with os.scandir(real_dir) as it:
            for entry in it:
                if not entry.is_symlink():
                    continue
                if reject_all_symlinks:
                    raise CommandError(
                        ERROR_SANDBOX_VIOLATION,
                        f"Symlink {entry.name!r} is forbidden inside {context} directory {real_dir!r}",
                    )
                if _has_symlink_loop_at(entry.path):
                    raise CommandError(
                        ERROR_SANDBOX_VIOLATION,
                        f"Symlink loop {entry.name!r} is forbidden inside {context} directory {real_dir!r}",
                    )
                resolved = os.path.realpath(entry.path)
                if not _is_path_within(allowed_root, resolved):
                    raise CommandError(
                        ERROR_SANDBOX_VIOLATION,
                        f"Escaping symlink {entry.name!r} -> {resolved!r} is forbidden inside {context} directory {real_dir!r}",
                    )
    except CommandError:
        raise
    except OSError as exc:
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Failed to validate {context} directory {real_dir!r}: {exc}",
        ) from exc


def _resolve_allowed_read_root(real_output_dir: str) -> str:
    """Return the trusted artifacts root containing `real_output_dir`, falling back to `real_output_dir`."""
    env_artifacts = os.environ.get("BLENDER_MCP_ARTIFACTS_DIR")
    if env_artifacts:
        real_env_art = os.path.realpath(env_artifacts)
        if _is_path_within(real_env_art, real_output_dir):
            return real_env_art
    try:
        real_repo_art = os.path.realpath(
            os.path.join(str(ensure_repo_root_on_sys_path()), "artifacts")
        )
        if _is_path_within(real_repo_art, real_output_dir):
            return real_repo_art
    except Exception:
        pass
    return real_output_dir


def _resolve_blender_path(bpy_mod: Any, fp: str, library: Any = None) -> str:
    """Resolve a Blender `//`-relative or host path, preserving `library=` for linked datablocks."""
    bpy_path = getattr(bpy_mod, "path", None)
    abspath_fn = getattr(bpy_path, "abspath", None)
    if not callable(abspath_fn):
        return fp
    try:
        return str(abspath_fn(fp, library=library))
    except TypeError:
        try:
            return str(abspath_fn(fp))
        except Exception:
            return fp
    except Exception:
        return fp


def _assert_safe_output_path_pre_mkdir(output_path: str, context: str) -> tuple[str, str]:
    """Validate an output path and its parent directory BEFORE `os.makedirs` is called."""
    if "\x00" in output_path or "\r" in output_path or "\n" in output_path:
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Unsafe output path for {context}: {output_path!r}",
        )
    abs_out = os.path.abspath(output_path)
    output_dir = os.path.dirname(abs_out)
    base_out = os.path.basename(abs_out)
    if not base_out or base_out in (".", ".."):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Unsafe output filename for {context}: {output_path!r}",
        )
    if os.path.islink(abs_out):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink output target is forbidden for {context}: {output_path!r}",
        )
    if os.path.islink(output_dir):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink output directory is forbidden for {context}: {output_path!r}",
        )
    if _has_symlink_loop_at(abs_out) or _has_symlink_loop_at(output_dir):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink loop in output path for {context}: {output_path!r}",
        )
    real_output_dir = os.path.realpath(output_dir)
    real_out = os.path.realpath(abs_out)
    if os.path.dirname(real_out) != real_output_dir or real_out == real_output_dir:
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Output path escapes target directory for {context}: {output_path!r}",
        )

    # Prevent `os.makedirs` from creating directories outside a trusted artifacts root via symlinked parents.
    trusted_roots: list[str] = []
    env_artifacts = os.environ.get("BLENDER_MCP_ARTIFACTS_DIR")
    if env_artifacts:
        trusted_roots.append(env_artifacts)
    try:
        trusted_roots.append(os.path.join(str(ensure_repo_root_on_sys_path()), "artifacts"))
    except Exception:
        pass
    for root_candidate in trusted_roots:
        abs_root = os.path.abspath(root_candidate)
        real_root = os.path.realpath(root_candidate)
        if (
            _is_path_within(abs_root, abs_out) or _is_path_within(real_root, abs_out)
        ) and not _is_path_within(real_root, real_output_dir):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Output parent directory escapes artifacts root for {context}: {output_path!r}",
            )
    return abs_out, output_dir


def _is_safe_export_filename(candidate: str, real_output_dir: str) -> bool:
    """Verify a datablock/image filename cannot escape `real_output_dir` when emitted as a sidecar."""
    if not isinstance(candidate, str) or not candidate or not candidate.strip():
        return False
    stripped = candidate.strip()
    if candidate in (".", "..") or stripped in (".", ".."):
        return False
    if (
        "/" in candidate
        or "\\" in candidate
        or "\x00" in candidate
        or "\r" in candidate
        or "\n" in candidate
        or ".." in candidate
    ):
        return False
    stem, _ = os.path.splitext(candidate)
    if not stem or not stem.strip() or stem in (".", "..") or ".." in stem:
        return False
    probe_names = {candidate, stem}
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        probe_names.add(f"{candidate}{ext}")
        probe_names.add(f"{stem}{ext}")
    for probe_name in probe_names:
        joined = os.path.join(real_output_dir, probe_name)
        if os.path.islink(joined) or _has_symlink_loop_at(joined):
            return False
        resolved = os.path.realpath(joined)
        if not _is_path_within(real_output_dir, resolved):
            return False
        if os.path.dirname(resolved) != real_output_dir or resolved == real_output_dir:
            return False
    return True


def _assert_safe_export_datablock_names(bpy_mod: Any, output_path: str, fmt: str) -> None:
    """Ensure export directory, sidecars, temp files, and referenced image reads stay strictly confined."""
    abs_out, output_dir = _assert_safe_output_path_pre_mkdir(output_path, f"{fmt} export")
    real_output_dir = os.path.realpath(output_dir)

    # Whole-directory symlink confinement across ALL 5 export formats:
    # - Sidecar/temp-file formats (`gltf`, `obj`, `blend` -> `.blend@`/`.blend1`) forbid ANY symlink in `real_output_dir`.
    # - Single-file formats (`glb`, `stl`) forbid any escaping symlink or symlink loop in `real_output_dir`.
    _assert_no_escaping_symlinks_in_dir(
        real_output_dir,
        real_output_dir,
        reject_all_symlinks=(fmt in ("gltf", "obj", "blend")),
        context=f"{fmt} export",
    )

    # Explicit sidecar & temp-file defense-in-depth (.bin for glTF, .mtl for OBJ, .blend@/.blend1 for blend).
    stem_no_ext = os.path.splitext(abs_out)[0]
    sidecar_paths: list[tuple[str, str]] = []
    if fmt == "gltf":
        sidecar_paths.append(("glTF binary sidecar", f"{stem_no_ext}.bin"))
    elif fmt == "obj":
        sidecar_paths.append(("OBJ material sidecar", f"{stem_no_ext}.mtl"))
    elif fmt == "blend":
        sidecar_paths.append(("blend temp file", f"{abs_out}@"))
        sidecar_paths.append(("blend backup file", f"{abs_out}1"))
    for label, sidecar in sidecar_paths:
        if (
            os.path.islink(sidecar)
            or _has_symlink_loop_at(sidecar)
            or os.path.dirname(os.path.realpath(sidecar)) != real_output_dir
        ):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Unsafe {label} path: {sidecar!r}",
            )

    allowed_read_root = _resolve_allowed_read_root(real_output_dir)
    multires_root = real_output_dir if fmt == "blend" else allowed_read_root

    def _get_override_ref_lib(item: Any) -> Any:
        ov = getattr(item, "override_library", None)
        ref = getattr(ov, "reference", None) if ov is not None else None
        return getattr(ref, "library", None) if ref is not None else None

    def _validate_external_multires_path(fp: Any, *, libs: tuple[Any, ...]) -> None:
        if (
            not isinstance(fp, str)
            or not fp.strip()
            or "\x00" in fp
            or "\r" in fp
            or "\n" in fp
        ):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Unsafe external Multires filepath for {fmt} export: {fp!r}",
            )
        resolved_paths: list[str] = []

        def _add_resolved(candidate: str) -> None:
            if candidate not in resolved_paths:
                resolved_paths.append(candidate)

        for lib in libs:
            if lib is not None:
                _add_resolved(_resolve_blender_path(bpy_mod, fp, library=lib))
        _add_resolved(_resolve_blender_path(bpy_mod, fp, library=None))
        if fp.startswith("//"):
            _add_resolved(os.path.join(real_output_dir, fp[2:]))

        for abs_fp in resolved_paths:
            if os.path.islink(abs_fp) or _has_symlink_loop_at(abs_fp):
                raise CommandError(
                    ERROR_SANDBOX_VIOLATION,
                    f"Symlink in external Multires filepath for {fmt} export: {fp!r}",
                )
            real_fp = os.path.realpath(abs_fp)
            if not _is_path_within(multires_root, real_fp) or real_fp == multires_root:
                raise CommandError(
                    ERROR_SANDBOX_VIOLATION,
                    f"External Multires filepath escapes {fmt} export boundary: {fp!r}",
                )

    for obj in getattr(bpy_mod.data, "objects", ()) or ():
        obj_lib = getattr(obj, "library", None)
        obj_ov_lib = _get_override_ref_lib(obj)
        obj_data = getattr(obj, "data", None)
        data_lib = getattr(obj_data, "library", None) if obj_data is not None else None
        data_ov_lib = _get_override_ref_lib(obj_data) if obj_data is not None else None
        cand_libs = (obj_lib, data_lib, data_ov_lib, obj_ov_lib)
        for mod in getattr(obj, "modifiers", ()) or ():
            if getattr(mod, "type", "") != "MULTIRES":
                continue
            fp = getattr(mod, "filepath", "") or ""
            is_ext = bool(getattr(mod, "is_external", False))
            if not is_ext and not (isinstance(fp, str) and fp.strip()):
                continue
            _validate_external_multires_path(fp, libs=cand_libs)

    # Blender stores external Multires CustomData (.btx) on the Mesh datablock itself, which
    # survives Object deletion (orphan Mesh) and persists on plain Objects with 0 modifiers.
    # Collect via Blender's C-level `file_path_foreach` without raising across the C callback
    # boundary, then validate every Mesh external path immediately after return.
    file_path_foreach = getattr(bpy_mod.data, "file_path_foreach", None)
    if callable(file_path_foreach):
        mesh_external_paths: list[tuple[Any, Any]] = []

        def _collect_mesh_external_path(*args: Any) -> None:
            if len(args) < 2:
                return
            id_block, path_val = args[0], args[1]
            if id_block is None:
                return
            rna_ident = getattr(getattr(id_block, "bl_rna", None), "identifier", None)
            if rna_ident == "Mesh" or type(id_block).__name__ == "Mesh":
                mesh_external_paths.append((id_block, path_val))

        file_path_foreach(_collect_mesh_external_path)
        for mesh_id, mesh_fp in mesh_external_paths:
            mesh_libs = (
                getattr(mesh_id, "library", None),
                _get_override_ref_lib(mesh_id),
            )
            _validate_external_multires_path(mesh_fp, libs=mesh_libs)

    if fmt in ("gltf", "glb"):
        for img in getattr(bpy_mod.data, "images", ()):
            img_name = getattr(img, "name", "")
            if fmt == "gltf" and not _is_safe_export_filename(img_name, real_output_dir):
                raise CommandError(
                    ERROR_SANDBOX_VIOLATION,
                    f"Unsafe image name for glTF export: {img_name!r}",
                )

            img_source = str(getattr(img, "source", "") or "")
            is_packed = getattr(img, "packed_file", None) is not None
            img_lib = getattr(img, "library", None)
            must_check_read = (not is_packed) or img_source in ("TILED", "SEQUENCE", "MOVIE")

            for fp_attr in ("filepath", "filepath_raw"):
                fp = getattr(img, fp_attr, "") or ""
                if not isinstance(fp, str) or not fp.strip():
                    continue
                if "\x00" in fp or "\r" in fp or "\n" in fp:
                    raise CommandError(
                        ERROR_SANDBOX_VIOLATION,
                        f"Unsafe image {fp_attr} for {fmt} export: {fp!r}",
                    )
                if fmt == "gltf":
                    fp_base = os.path.basename(fp)
                    if fp_base and not _is_safe_export_filename(fp_base, real_output_dir):
                        raise CommandError(
                            ERROR_SANDBOX_VIOLATION,
                            f"Unsafe image {fp_attr} basename for glTF export: {fp!r}",
                        )
                if must_check_read:
                    # Khronos io_scene_gltf2 encode_image.py calls `bpy.path.abspath(image.filepath_raw)`
                    # WITHOUT `library=`, resolving `//...` against `bpy.data.filepath` or `os.getcwd()`.
                    # Validate BOTH library-relative AND mainfile/CWD-relative resolutions!
                    resolved_bases: list[str] = [
                        _resolve_blender_path(bpy_mod, fp, library=img_lib)
                    ]
                    if img_lib is not None:
                        no_lib_fp = _resolve_blender_path(bpy_mod, fp, library=None)
                        if no_lib_fp not in resolved_bases:
                            resolved_bases.append(no_lib_fp)
                    for abs_fp in resolved_bases:
                        candidates = [abs_fp]
                        if img_source == "TILED":
                            tiles = [
                                str(getattr(t, "number", 1001))
                                for t in getattr(img, "tiles", ())
                            ] or ["1001"]
                            abs_dir = os.path.dirname(abs_fp)
                            abs_base = os.path.basename(abs_fp)
                            for t_str in tiles:
                                if "<UDIM>" in abs_fp:
                                    candidates.append(abs_fp.replace("<UDIM>", t_str))
                                else:
                                    candidates.append(
                                        os.path.join(abs_dir, _UDIM_NUM_RE.sub(t_str, abs_base))
                                    )
                        for cand_path in candidates:
                            if _has_symlink_loop_at(cand_path):
                                raise CommandError(
                                    ERROR_SANDBOX_VIOLATION,
                                    f"Symlink loop in image {fp_attr} for {fmt} export: {fp!r}",
                                )
                            real_fp = os.path.realpath(cand_path)
                            if not _is_path_within(allowed_read_root, real_fp):
                                raise CommandError(
                                    ERROR_SANDBOX_VIOLATION,
                                    f"Unsafe non-packed image {fp_attr} outside export directory: {fp!r}",
                                )
                        if img_source in ("TILED", "SEQUENCE"):
                            parent_real = os.path.realpath(os.path.dirname(abs_fp) or ".")
                            if not _is_path_within(allowed_read_root, parent_real):
                                raise CommandError(
                                    ERROR_SANDBOX_VIOLATION,
                                    f"Unsafe {img_source.lower()} image source directory for {fmt} export: {fp!r}",
                                )
                            _assert_no_escaping_symlinks_in_dir(
                                parent_real,
                                allowed_read_root,
                                reject_all_symlinks=False,
                                context=f"{img_source.lower()} image source",
                            )


def _render_still(
    params: dict[str, Any],
    *,
    default_width: int,
    default_height: int,
    default_samples: int,
    default_adaptive_threshold: float,
    default_glare_quality: str,
) -> dict[str, Any]:
    bpy = _import_bpy()
    scene = bpy.context.scene
    t0 = time.monotonic()

    engine = str(params.get("engine", "CYCLES"))
    if engine == "BLENDER_EEVEE_NEXT":
        raise CommandError(
            ERROR_INVALID_PARAMS,
            "BLENDER_EEVEE_NEXT was removed in Blender 5.0; use 'BLENDER_EEVEE' or 'CYCLES'",
        )
    if engine not in _VALID_ENGINES:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsupported render engine {engine!r}; expected one of {sorted(_VALID_ENGINES)}",
        )

    output_path = params.get("output_path")
    if not isinstance(output_path, str) or not output_path.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'output_path' must be provided")
    width = int(params.get("width", default_width))
    height = int(params.get("height", default_height))
    samples = int(params.get("samples", default_samples))
    if width < 16 or height < 16 or width > 8192 or height > 8192:
        raise CommandError(ERROR_INVALID_PARAMS, f"Invalid render resolution: {width}x{height}")
    if samples < 1 or samples > 4096:
        raise CommandError(ERROR_INVALID_PARAMS, f"Invalid sample count: {samples}")
    frame_raw = params.get("frame")
    if frame_raw is not None:
        if isinstance(frame_raw, bool) or not isinstance(frame_raw, int) or frame_raw < 0 or frame_raw > 1_048_574:
            raise CommandError(ERROR_INVALID_PARAMS, f"Invalid render frame: {frame_raw!r}")

    output_path, output_dir = _assert_safe_output_path_pre_mkdir(output_path, "render output")
    os.makedirs(output_dir, exist_ok=True)
    real_output_dir = os.path.realpath(output_dir)
    _assert_no_escaping_symlinks_in_dir(
        real_output_dir,
        real_output_dir,
        reject_all_symlinks=False,
        context="render output",
    )
    if not output_path.lower().endswith(".png"):
        png_out = f"{output_path}.png"
        if (
            os.path.islink(png_out)
            or _has_symlink_loop_at(png_out)
            or os.path.dirname(os.path.realpath(png_out)) != real_output_dir
        ):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Render output path escapes target directory via file extension: {png_out!r}",
            )

    _assert_no_forbidden_compositor_output_nodes(bpy)

    with _guard_simulation_disk_caches(bpy):
        # Defense-in-depth: disable all sidecar/cache/multiview/sequencer/placeholder/preview
        # write flags across every scene BEFORE `scene.frame_set()` and `render()`, and restore
        # them faithfully in `finally`.
        saved_flags: list[tuple[Any, str, Any]] = []
        scenes_to_guard = list(getattr(bpy.data, "scenes", ()))
        if scene not in scenes_to_guard:
            scenes_to_guard.append(scene)
        try:
            for sc in scenes_to_guard:
                sc_render = getattr(sc, "render", None)
                if sc_render is not None:
                    for flag in _RENDER_DISABLE_FLAGS:
                        if hasattr(sc_render, flag):
                            saved_flags.append((sc_render, flag, getattr(sc_render, flag)))
                            setattr(sc_render, flag, False)
                    img_settings = getattr(sc_render, "image_settings", None)
                    if img_settings is not None and hasattr(img_settings, "use_preview"):
                        saved_flags.append(
                            (img_settings, "use_preview", getattr(img_settings, "use_preview"))
                        )
                        img_settings.use_preview = False
                sc_cycles = getattr(sc, "cycles", None)
                if sc_cycles is not None:
                    for flag in ("use_texture_cache", "use_auto_generate_texture_cache"):
                        if hasattr(sc_cycles, flag):
                            saved_flags.append((sc_cycles, flag, getattr(sc_cycles, flag)))
                            setattr(sc_cycles, flag, False)
            for flag in ("use_file_extension", "use_overwrite"):
                if hasattr(scene.render, flag):
                    saved_flags.append((scene.render, flag, getattr(scene.render, flag)))
                    setattr(scene.render, flag, True)

            frame = params.get("frame")
            if frame is not None:
                scene.frame_set(int(frame))

            camera_param = params.get("camera")
            if camera_param:
                cam_obj = _find_camera_object(bpy, str(camera_param))
                if cam_obj is not None:
                    scene.camera = cam_obj
                elif str(camera_param) in DEFAULT_CAMERA_PRESETS:
                    _cmd_set_camera_view({"preset": str(camera_param)})
                else:
                    raise CommandError(
                        ERROR_INVALID_PARAMS,
                        f"Camera not found: {camera_param!r}",
                    )
            elif scene.camera is None:
                _cmd_set_camera_view({"preset": "hero_wide"})

            scene.render.engine = engine
            scene.render.resolution_x = width
            scene.render.resolution_y = height
            scene.render.resolution_percentage = 100
            if hasattr(scene.render.image_settings, "media_type"):
                scene.render.image_settings.media_type = "IMAGE"
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGBA"
            if hasattr(scene.render.image_settings, "use_preview"):
                scene.render.image_settings.use_preview = False

            denoise_req = bool(params.get("denoise", True))
            denoise_used = False
            if engine == "CYCLES":
                scene.cycles.device = "CPU"
                scene.cycles.samples = samples
                scene.cycles.use_adaptive_sampling = True
                scene.cycles.adaptive_threshold = float(
                    params.get("adaptive_threshold", default_adaptive_threshold)
                )
                if denoise_req and _oidn_available(bpy):
                    scene.cycles.use_denoising = True
                    scene.cycles.denoiser = "OPENIMAGEDENOISE"
                    if hasattr(scene.cycles, "denoising_input_passes"):
                        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                    denoise_used = True
                else:
                    scene.cycles.use_denoising = False

            # Color Management: AgX + AgX - Punchy (direct assignment; Blender 5.2
            # bl_rna.properties["look"].enum_items only reports static ['NONE']).
            try:
                scene.view_settings.view_transform = "AgX"
            except (TypeError, ValueError):
                pass
            try:
                scene.view_settings.look = "AgX - Punchy"
            except (TypeError, ValueError):
                pass

            glare_req = bool(params.get("glare", True))
            glare_used = _configure_blender_52_compositor_glare(
                bpy,
                scene,
                enabled=glare_req,
                quality=default_glare_quality,
            )

            _assert_no_forbidden_compositor_output_nodes(bpy)
            scene.render.filepath = output_path

            render_kwargs: dict[str, Any] = {
                "animation": False,
                "write_still": True,
            }
            try:
                render_props = bpy.ops.render.render.get_rna_type().properties
            except Exception:
                render_props = ()
            if "use_viewport" in render_props:
                render_kwargs["use_viewport"] = False
            if "use_sequencer_scene" in render_props:
                render_kwargs["use_sequencer_scene"] = False
            bpy.ops.render.render(**render_kwargs)
        finally:
            for target_obj, attr_name, prev_val in reversed(saved_flags):
                try:
                    setattr(target_obj, attr_name, prev_val)
                except Exception:
                    pass

    if not os.path.isfile(output_path):
        raise CommandError(
            ERROR_EXECUTION_ERROR,
            f"Render finished without writing output file: {output_path}",
        )

    duration_ms = int((time.monotonic() - t0) * 1000)
    size_bytes = os.path.getsize(output_path)
    digest = _sha256_file(output_path)
    return {
        "output_path": output_path,
        "camera": scene.camera.name if scene.camera else None,
        "frame": int(scene.frame_current),
        "width": width,
        "height": height,
        "samples": samples,
        "engine": engine,
        "view_transform": str(scene.view_settings.view_transform),
        "look": str(scene.view_settings.look),
        "denoise_used": denoise_used,
        "glare_used": glare_used,
        "glare": glare_used,
        "bytes": size_bytes,
        "sha256": digest,
        "duration_ms": duration_ms,
    }


def _cmd_render_preview(params: dict[str, Any]) -> dict[str, Any]:
    return _render_still(
        params,
        default_width=640,
        default_height=360,
        default_samples=24,
        default_adaptive_threshold=0.03,
        default_glare_quality="Medium",
    )


def _cmd_render_final(params: dict[str, Any]) -> dict[str, Any]:
    return _render_still(
        params,
        default_width=1280,
        default_height=720,
        default_samples=64,
        default_adaptive_threshold=0.015,
        default_glare_quality="High",
    )


def _cmd_export_scene(params: dict[str, Any]) -> dict[str, Any]:
    bpy = _import_bpy()
    fmt = str(params.get("format", "")).lower().lstrip(".")
    if fmt not in _VALID_EXPORT_FORMATS:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsupported export format {fmt!r}; expected one of {sorted(_VALID_EXPORT_FORMATS)}",
        )
    output_path = params.get("output_path")
    if not isinstance(output_path, str) or not output_path.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'output_path' must be provided")
    output_path, output_dir = _assert_safe_output_path_pre_mkdir(output_path, f"{fmt} export")
    os.makedirs(output_dir, exist_ok=True)
    _assert_safe_export_datablock_names(bpy, output_path, fmt)

    apply_modifiers = bool(params.get("apply_modifiers", True))
    draco = bool(params.get("draco", False))

    with _guard_simulation_disk_caches(bpy, clear_meta_driver_paths=(fmt != "blend")):
        if fmt in ("glb", "gltf"):
            export_fmt = "GLB" if fmt == "glb" else "GLTF_SEPARATE"
            gltf_kwargs: dict[str, Any] = {
                "filepath": output_path,
                "export_format": export_fmt,
                "export_apply": apply_modifiers,
                "export_draco_mesh_compression_enable": draco,
                "export_materials": "EXPORT",
                "export_cameras": True,
                "export_lights": True,
            }
            try:
                gltf_props = bpy.ops.export_scene.gltf.get_rna_type().properties
            except Exception:
                gltf_props = ()
            for key, val in (
                ("export_keep_originals", False),
                ("export_texture_dir", ""),
                ("export_use_gltfpack", False),
                ("export_image_format", "AUTO"),
                ("export_image_add_webp", False),
                ("export_image_webp_fallback", False),
                ("export_unused_images", False),
                ("export_unused_textures", False),
                ("export_animations", True),
                ("will_save_settings", False),
            ):
                if key in gltf_props:
                    gltf_kwargs[key] = val
            proxy_cm: Any = contextlib.nullcontext()
            try:
                from scene_builder.vfx import temporary_gltf_vfx_proxies  # type: ignore[import-not-found]

                proxy_cm = temporary_gltf_vfx_proxies(bpy)
            except Exception:
                proxy_cm = contextlib.nullcontext()
            with proxy_cm:
                bpy.ops.export_scene.gltf(**gltf_kwargs)
        elif fmt == "blend":
            bpy.ops.wm.save_as_mainfile(filepath=output_path, copy=True)
        elif fmt == "obj":
            obj_kwargs: dict[str, Any] = {
                "filepath": output_path,
                "apply_modifiers": apply_modifiers,
                "export_materials": True,
            }
            try:
                obj_props = bpy.ops.wm.obj_export.get_rna_type().properties
            except Exception:
                obj_props = ()
            for key, val in (
                ("path_mode", "AUTO"),
                ("export_animation", False),
                ("export_selected_objects", False),
            ):
                if key in obj_props:
                    obj_kwargs[key] = val
            bpy.ops.wm.obj_export(**obj_kwargs)
        elif fmt == "stl":
            stl_kwargs: dict[str, Any] = {
                "filepath": output_path,
                "apply_modifiers": apply_modifiers,
            }
            try:
                stl_props = bpy.ops.wm.stl_export.get_rna_type().properties
            except Exception:
                stl_props = ()
            for key, val in (
                ("use_batch", False),
                ("export_selected_objects", False),
            ):
                if key in stl_props:
                    stl_kwargs[key] = val
            bpy.ops.wm.stl_export(**stl_kwargs)

    if not os.path.isfile(output_path):
        raise CommandError(
            ERROR_EXECUTION_ERROR,
            f"Export finished without writing expected file: {output_path}",
        )
    return {
        "format": fmt,
        "output_path": output_path,
        "bytes": os.path.getsize(output_path),
        "sha256": _sha256_file(output_path),
        "object_count": len(bpy.data.objects),
    }


def _extract_rna_properties(rna_type: Any) -> list[dict[str, Any]]:
    props_out: list[dict[str, Any]] = []
    for prop in getattr(rna_type, "properties", []):
        entry: dict[str, Any] = {
            "identifier": prop.identifier,
            "name": prop.name,
            "type": prop.type,
            "description": getattr(prop, "description", ""),
        }
        if hasattr(prop, "default"):
            try:
                entry["default"] = _json_safe_value(prop.default)
            except Exception:
                pass
        if prop.type == "ENUM" and hasattr(prop, "enum_items"):
            entry["enum_items"] = [
                {"identifier": item.identifier, "name": item.name}
                for item in prop.enum_items
            ]
        props_out.append(entry)
    return props_out


def _cmd_inspect_bpy_api(params: dict[str, Any]) -> dict[str, Any]:
    symbol = params.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'symbol' must be a non-empty dotted path")

    cleaned = symbol.strip()
    parts = cleaned.split(".")
    if parts[0] not in _INSPECT_ROOT_MODULES:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Symbol root {parts[0]!r} not allowed; must start with one of {sorted(_INSPECT_ROOT_MODULES)}",
        )
    for seg in parts:
        if not seg or seg.startswith("__") or seg.endswith("__"):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Invalid or forbidden symbol segment {seg!r} in {cleaned!r}",
            )

    try:
        cur: Any = importlib.import_module(parts[0])
    except ImportError as exc:
        raise CommandError(ERROR_EXECUTION_ERROR, f"Failed to import {parts[0]!r}: {exc}") from exc

    walked = parts[0]
    for seg in parts[1:]:
        if hasattr(cur, seg):
            cur = getattr(cur, seg)
            walked = f"{walked}.{seg}"
            continue
        public_attrs = [a for a in dir(cur) if not a.startswith("_")]
        hints = difflib.get_close_matches(seg, public_attrs, n=8)
        hint_msg = f"; closest matches: {hints}" if hints else ""
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Attribute {seg!r} not found on {walked!r}{hint_msg}",
            details={"closest_matches": hints},
        )

    doc = (inspect.getdoc(cur) or "")[:4000]
    sig: str | None = None
    if callable(cur):
        try:
            sig = str(inspect.signature(cur))
        except (TypeError, ValueError):
            sig = None

    rna_identifier: str | None = None
    properties: list[dict[str, Any]] = []
    if hasattr(cur, "get_rna_type"):
        try:
            rna = cur.get_rna_type()
            rna_identifier = getattr(rna, "identifier", None)
            if not doc:
                doc = getattr(rna, "description", "")[:4000]
            properties = _extract_rna_properties(rna)
        except Exception:
            pass
    elif hasattr(cur, "bl_rna"):
        try:
            rna = cur.bl_rna
            rna_identifier = getattr(rna, "identifier", None)
            properties = _extract_rna_properties(rna)
        except Exception:
            pass

    members = sorted(m for m in dir(cur) if not m.startswith("_"))[:200]
    kind = "operator" if hasattr(cur, "get_rna_type") else type(cur).__name__
    return {
        "symbol": cleaned,
        "kind": kind,
        "type": type(cur).__name__,
        "rna_identifier": rna_identifier,
        "doc": doc,
        "signature": sig,
        "properties": properties,
        "members": members,
    }


def _make_m3_lazy_stub(registry: CommandRegistry, command_name: str) -> CommandHandler:
    def _stub(params: dict[str, Any]) -> Any:
        loaded = registry.load_plugin_module("scene_builder.assemble")
        if loaded and registry.get(command_name) is not _stub:
            return registry.dispatch(command_name, params)
        raise SceneBuilderNotInstalledError(
            f"Command {command_name!r} requires scene_builder.assemble (Milestone M3), which is not installed yet."
        )

    return _stub


def register_builtin_commands(registry: CommandRegistry) -> None:
    """Register all M1 core commands, M3 lazy stubs, and auto-bind M3 if present."""
    registry.register(
        "blender_health",
        lambda _params: _health_payload(registry),
        description="Return Blender 5.2 runtime version, OIDN status, and registered commands.",
    )
    registry.register("get_scene_info", _cmd_get_scene_info)
    registry.register("get_object_info", _cmd_get_object_info)
    registry.register("get_material_info", _cmd_get_material_info)
    registry.register("create_or_update_object", _cmd_create_or_update_object)
    registry.register("set_material", _cmd_set_material)
    registry.register("set_camera_view", _cmd_set_camera_view)
    registry.register("render_preview", _cmd_render_preview)
    registry.register("render_final", _cmd_render_final)
    registry.register("export_scene", _cmd_export_scene)
    registry.register("inspect_bpy_api", _cmd_inspect_bpy_api)

    # M3 forward-compatible stubs that lazily attempt plugin loading before raising.
    registry.register("build_elements_lab", _make_m3_lazy_stub(registry, "build_elements_lab"))
    registry.register(
        "configure_element_station",
        _make_m3_lazy_stub(registry, "configure_element_station"),
    )

    # Eagerly bind M3 `scene_builder.assemble.register_commands(registry)` when present.
    registry.load_plugin_module("scene_builder.assemble")


def create_default_registry() -> CommandRegistry:
    """Instantiate a CommandRegistry populated with M1 builtins + M3 plugin hook."""
    registry = CommandRegistry()
    register_builtin_commands(registry)
    return registry


def handle_request(
    request: dict[str, Any],
    registry: CommandRegistry,
    *,
    use_log: bool = False,
) -> dict[str, Any]:
    """Dispatch a decoded, authenticated TCP bridge request to a response envelope."""
    t0 = time.monotonic()
    req_type = request.get("type")

    if req_type == "ping":
        try:
            payload = _health_payload(registry)
        except ImportError:
            payload = {
                "pong": True,
                "connected": True,
                "blender_version": "mock",
                "background": True,
                "oidn_available": False,
                "commands": registry.list_commands(),
            }
        duration_ms = int((time.monotonic() - t0) * 1000)
        return ok_response(payload, duration_ms=duration_ms)

    if req_type == "command":
        cmd_name = request.get("command")
        params = request.get("params", {})
        if not isinstance(cmd_name, str) or not cmd_name:
            return error_response(
                ERROR_INVALID_JSON,
                "Request of type 'command' requires non-empty string 'command'",
            )
        if not isinstance(params, dict):
            return error_response(
                ERROR_INVALID_JSON,
                "Request 'params' must be a JSON object",
            )
        with CaptureOutput(forward_to_stderr=use_log) as cap:
            try:
                result = registry.dispatch(cmd_name, params)
            except CommandError as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    exc.error_code,
                    exc.message,
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                    details=exc.details or None,
                )
            except SandboxViolationError as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    ERROR_SANDBOX_VIOLATION,
                    str(exc),
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
            except Exception as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    ERROR_EXECUTION_ERROR,
                    str(exc),
                    traceback_str=traceback.format_exc(),
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
        duration_ms = int((time.monotonic() - t0) * 1000)
        return ok_response(result, stdout=cap.stdout, stderr=cap.stderr, duration_ms=duration_ms)

    if req_type == "execute":
        code = request.get("code")
        if not isinstance(code, str):
            return error_response(
                ERROR_INVALID_JSON,
                "Request of type 'execute' requires string 'code'",
            )
        strict_json = request.get("strict_json", False)
        if not isinstance(strict_json, bool):
            return error_response(
                ERROR_INVALID_JSON,
                "'strict_json' must be a boolean",
            )

        namespace: dict[str, Any] = {"result": {}, "__builtins__": __builtins__}
        try:
            namespace["bpy"] = _import_bpy()
        except ImportError:
            pass

        with CaptureOutput(forward_to_stderr=use_log) as cap, WeakSandboxForLLM():
            try:
                exec(compile(code, "<blender_mcp_execute>", "exec"), namespace)
            except SandboxViolationError as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    ERROR_SANDBOX_VIOLATION,
                    str(exc),
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
            except (SystemExit, KeyboardInterrupt) as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    ERROR_SANDBOX_VIOLATION,
                    f"Raising {type(exc).__name__} is forbidden in executed Blender code: {exc}",
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
            except Exception as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                return error_response(
                    ERROR_EXECUTION_ERROR,
                    str(exc),
                    traceback_str=traceback.format_exc(),
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
            except BaseException as exc:
                duration_ms = int((time.monotonic() - t0) * 1000)
                msg = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                return error_response(
                    ERROR_EXECUTION_ERROR,
                    msg,
                    traceback_str=traceback.format_exc(),
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )

        raw_result = namespace.get("result")
        duration_ms = int((time.monotonic() - t0) * 1000)
        if strict_json:
            try:
                json.dumps(raw_result, ensure_ascii=True, allow_nan=False)
            except (TypeError, ValueError) as exc:
                return error_response(
                    ERROR_EXECUTION_ERROR,
                    f"Executed code produced non-JSON-serializable 'result' under strict_json=True: {exc}",
                    stdout=cap.stdout,
                    stderr=cap.stderr,
                    duration_ms=duration_ms,
                )
            normalized_result = raw_result
        else:
            normalized_result = json.loads(json.dumps(raw_result, ensure_ascii=True, default=repr))

        return ok_response(
            normalized_result,
            stdout=cap.stdout,
            stderr=cap.stderr,
            duration_ms=duration_ms,
        )

    return error_response(
        ERROR_INVALID_JSON,
        f"Unsupported request type: {req_type!r} (expected 'ping', 'command', or 'execute')",
    )
