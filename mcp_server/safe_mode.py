"""Airtight deny-by-default AST validator (`BLENDER_MCP_SAFE_MODE=1` default).

Validates Python source submitted to `execute_blender_code` BEFORE sending
anything over TCP to Blender. Enforces strict per-module symbol allowlists for
permitted stdlib modules, `bmesh`/`mathutils`, `bpy.utils`, and `bpy.path`,
plus defenses against dangerous builtins, dunder/private attribute escapes,
format-string traversal, namespace laundering (`o = bpy.ops`), pre-import
binding collisions, and destructive/unjailed `bpy.ops.*` / `bpy.data.*` /
`bpy.app.*` / `bpy.msgbus` paths.
"""

from __future__ import annotations

import ast
import os
import string
import unicodedata
from typing import Any, Final

MAX_CODE_BYTES: Final[int] = 200_000
MAX_AST_NODES: Final[int] = 20_000
MAX_NESTING_DEPTH: Final[int] = 24


class SandboxViolation(Exception):
    """Raised when code violates AST safe-mode security rules."""

    def __init__(
        self,
        message: str,
        line: int | None = None,
        *,
        rule: str = "SANDBOX_VIOLATION",
    ) -> None:
        self.message = message
        self.line = line
        self.rule = rule
        super().__init__(f"line {line}: {message}" if line is not None else message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": "SANDBOX_VIOLATION",
            "rule": self.rule,
            "line": self.line,
            "message": self.message,
        }


SafeModeViolation = SandboxViolation


def safe_mode_enabled() -> bool:
    """Return True unless `BLENDER_MCP_SAFE_MODE` explicitly disables safe mode."""
    raw = os.environ.get("BLENDER_MCP_SAFE_MODE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_ALLOWED_STDLIB_SYMBOLS: Final[dict[str, frozenset[str]]] = {
    "math": frozenset(
        {
            "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh",
            "cbrt", "ceil", "comb", "copysign", "cos", "cosh",
            "degrees", "dist", "e", "erf", "erfc", "exp", "exp2", "expm1",
            "fabs", "factorial", "floor", "fma", "fmod", "frexp", "fsum",
            "gamma", "gcd", "hypot", "inf", "isclose", "isfinite", "isinf",
            "isnan", "isqrt", "lcm", "ldexp", "lgamma", "log", "log10",
            "log1p", "log2", "modf", "nan", "nextafter", "perm", "pi",
            "pow", "prod", "radians", "remainder", "sin", "sinh", "sqrt",
            "sumprod", "tan", "tanh", "tau", "trunc", "ulp",
        }
    ),
    "json": frozenset({"dumps", "loads", "JSONDecodeError"}),
    "random": frozenset(
        {
            "random", "uniform", "randint", "randrange", "choice", "choices",
            "sample", "shuffle", "gauss", "normalvariate", "triangular",
            "betavariate", "expovariate", "gammavariate", "lognormvariate",
            "paretovariate", "vonmisesvariate", "weibullvariate",
            "binomialvariate", "getrandbits", "randbytes", "seed", "Random",
        }
    ),
    "colorsys": frozenset(
        {
            "hls_to_rgb", "hsv_to_rgb",
            "rgb_to_hls", "rgb_to_hsv",
            "rgb_to_yiq", "yiq_to_rgb",
        }
    ),
    "itertools": frozenset(
        {
            "accumulate", "batched", "chain", "combinations",
            "combinations_with_replacement", "compress", "count", "cycle",
            "dropwhile", "filterfalse", "groupby", "islice", "pairwise",
            "permutations", "product", "repeat", "starmap", "takewhile",
            "tee", "zip_longest",
        }
    ),
    "functools": frozenset({"reduce", "partial", "cmp_to_key", "lru_cache", "cache"}),
    "collections": frozenset({"Counter", "OrderedDict", "defaultdict", "deque", "ChainMap"}),
    "typing": frozenset(
        {
            "Any", "Annotated", "Callable", "Dict", "Final", "FrozenSet",
            "Generic", "Iterable", "Iterator", "List", "Literal", "Mapping",
            "Optional", "Sequence", "Set", "Tuple", "TypeVar", "Union", "cast",
        }
    ),
}

_ALLOWED_BLENDER_MODULES: Final[frozenset[str]] = frozenset({"bpy", "bmesh", "mathutils"})

_ALLOWED_BLENDER_TOP_SYMBOLS: Final[dict[str, frozenset[str]]] = {
    "bmesh": frozenset(
        {"from_edit_mesh", "geometry", "new", "ops", "types", "update_edit_mesh", "utils"}
    ),
    "mathutils": frozenset(
        {
            "Color", "Euler", "Matrix", "MatrixAccess", "Quaternion", "Vector",
            "bvhtree", "geometry", "interpolate", "kdtree", "noise",
        }
    ),
}

_ALLOWED_BLENDER_SUBMODULES: Final[dict[str, frozenset[str]]] = {
    "bmesh": frozenset({"geometry", "ops", "types", "utils"}),
    "mathutils": frozenset({"bvhtree", "geometry", "interpolate", "kdtree", "noise"}),
}

ALLOWED_MODULES: Final[frozenset[str]] = (
    _ALLOWED_BLENDER_MODULES | frozenset(_ALLOWED_STDLIB_SYMBOLS)
)

_ALLOWED_BPY_UTILS_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "units",
        "time_from_frame",
        "time_to_frame",
        "smpte_from_frame",
        "smpte_from_seconds",
        "flip_name",
        "escape_identifier",
        "unescape_identifier",
        "make_rna_paths",
    }
)

_ALLOWED_BPY_UTILS_UNITS_ATTRS: Final[frozenset[str]] = frozenset(
    {"categories", "systems", "to_string", "to_value"}
)

_ALLOWED_BPY_PATH_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "basename",
        "clean_name",
        "display_name",
        "display_name_from_filepath",
        "display_name_to_filepath",
        "ensure_ext",
        "native_pathsep",
        "extensions_audio",
        "extensions_image",
        "extensions_movie",
    }
)

# Narrow stdlib-module re-export guard for Blender/from-imported roots only
# (excludes Blender RNA names like copy/collections/types/random/math/time/render/image/file/text).
_BPY_FORBIDDEN_REEXPORT_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "sys", "os", "codecs", "inspect", "operator", "contextlib", "warnings",
        "abc", "builtins", "importlib", "subprocess", "stdlib_re", "copyreg",
        "keyword", "threading", "signal", "ctypes", "shutil", "pathlib", "io",
        "marshal", "pickle", "gc", "weakref", "reprlib", "heapq", "bisect",
        "struct", "logging", "traceback", "socket", "urllib", "http", "tempfile",
        "atexit", "runpy", "posix", "nt",
    }
)

ALLOWED_BUILTINS: Final[frozenset[str]] = frozenset(
    {
        "bool",
        "int",
        "float",
        "complex",
        "str",
        "bytes",
        "bytearray",
        "list",
        "tuple",
        "set",
        "frozenset",
        "dict",
        "slice",
        "abs",
        "round",
        "min",
        "max",
        "sum",
        "pow",
        "divmod",
        "hex",
        "oct",
        "bin",
        "ord",
        "chr",
        "len",
        "range",
        "enumerate",
        "zip",
        "map",
        "filter",
        "reversed",
        "sorted",
        "all",
        "any",
        "iter",
        "next",
        "isinstance",
        "issubclass",
        "callable",
        "repr",
        "format",
        "hash",
        "id",
        "print",
        "type",
        "hasattr",
        # Standard non-system exceptions
        "Exception",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "RuntimeError",
        "AttributeError",
        "ZeroDivisionError",
        "StopIteration",
        "NotImplementedError",
        "ArithmeticError",
        "OverflowError",
        "LookupError",
        "AssertionError",
        "FloatingPointError",
        # Constants
        "True",
        "False",
        "None",
        "NotImplemented",
        "Ellipsis",
    }
)

_DIRECT_CALL_ONLY_BUILTINS: Final[frozenset[str]] = frozenset({"type", "hasattr"})

_READONLY_TYPE_INSPECTORS: Final[frozenset[str]] = frozenset(
    {"str", "repr", "print", "issubclass", "isinstance", "id", "hash", "bool"}
)

_CLASSINFO_INSPECTORS: Final[frozenset[str]] = frozenset({"isinstance", "issubclass"})

_ALLOWED_BPY_TYPE_ATTRS: Final[frozenset[str]] = frozenset({"bl_rna"})

_WRAPPER_FACTORIES: Final[frozenset[str]] = frozenset(
    {"partial", "lru_cache", "cache", "cmp_to_key"}
)

_INSTANCE_HIGHER_ORDER_ATTRS: Final[frozenset[str]] = frozenset({"sort", "find"})

_HIGHER_ORDER_CALLABLES: Final[frozenset[str]] = frozenset(
    {
        "map",
        "filter",
        "reduce",
        "starmap",
        "partial",
        "cmp_to_key",
        "lru_cache",
        "cache",
        "defaultdict",
        "accumulate",
        "dropwhile",
        "takewhile",
        "filterfalse",
        "groupby",
        "sorted",
        "min",
        "max",
        "sort",
        "find",
        "iter",
        "dumps",
        "loads",
    }
)

# Empirically verified mutable heap classes in _ALLOWED_STDLIB_SYMBOLS (Py 3.12 & Py 3.13).
_MUTABLE_STDLIB_CLASSES: Final[dict[str, frozenset[str]]] = {
    "collections": frozenset({"Counter", "ChainMap"}),
    "random": frozenset({"Random"}),
    "json": frozenset({"JSONDecodeError"}),
}

# Only dict-subclass mutable stdlib classes support direct `.fromkeys(...)` calls.
_FROMKEYS_MUTABLE_STDLIB_CLASSES: Final[frozenset[str]] = frozenset({"Counter", "ChainMap"})

# Safe unshadowed single-arg iteration/sizing builtins that never escape a `Nodes` collection.
_NODES_SAFE_SINGLE_ARG_BUILTINS: Final[frozenset[str]] = frozenset(
    {"len", "list", "tuple", "bool", "iter", "reversed", "any", "all"}
)

# Blender 5.2.5 LTS file-I/O, baking, and external-script node types forbidden under safe_mode.
_FORBIDDEN_NODE_TYPES: Final[frozenset[str]] = frozenset(
    {
        "GeometryNodeImportText",
        "GeometryNodeImportCSV",
        "GeometryNodeImportOBJ",
        "GeometryNodeImportSTL",
        "GeometryNodeImportPLY",
        "GeometryNodeImportVDB",
        "GeometryNodeBake",
        "CompositorNodeOutputFile",
        "ShaderNodeScript",
        "ShaderNodeTexIES",
    }
)
_FORBIDDEN_NODE_TYPES_LOWER: Final[frozenset[str]] = frozenset(
    name.lower() for name in _FORBIDDEN_NODE_TYPES
)

# Blender 5.2.5 LTS modifiers with default-REPLAY tempdir disk caches or tempdir-leaking filepath defaults.
_FORBIDDEN_MODIFIER_TYPES: Final[frozenset[str]] = frozenset({"FLUID", "OCEAN"})

# Type-annotation-only forms in typing (covers all mutable/origin-forwarding forms:
# Any, Generic, Annotated, Literal, Callable, Iterable, Iterator, Mapping, Sequence).
_TYPING_ANNOTATION_ONLY_SYMBOLS: Final[frozenset[str]] = frozenset(
    {
        "Any",
        "Annotated",
        "Callable",
        "Dict",
        "Final",
        "FrozenSet",
        "Generic",
        "Iterable",
        "Iterator",
        "List",
        "Literal",
        "Mapping",
        "Optional",
        "Sequence",
        "Set",
        "Tuple",
        "Union",
    }
)

# Pure-Python functions with writable __dict__ in allowed stdlib / bpy.utils / bpy.path
# (functools.{cache,lru_cache} and json.{dumps,loads} are already strictly direct-call-only).
_MUTABLE_STDLIB_FUNCTIONS: Final[dict[str, frozenset[str]]] = {
    "colorsys": _ALLOWED_STDLIB_SYMBOLS["colorsys"],
    "typing": frozenset({"cast"}),
}

_MUTABLE_BPY_FUNCTIONS: Final[dict[str, frozenset[str]]] = {
    "utils": frozenset(
        {
            "make_rna_paths",
            "smpte_from_frame",
            "smpte_from_seconds",
            "time_from_frame",
            "time_to_frame",
        }
    ),
    "path": frozenset(
        {
            "basename",
            "clean_name",
            "display_name",
            "display_name_from_filepath",
            "display_name_to_filepath",
            "ensure_ext",
            "native_pathsep",
        }
    ),
}

_BUILTIN_GENERIC_TYPES: Final[frozenset[str]] = frozenset(
    {"list", "tuple", "dict", "set", "frozenset"}
)

_FORBIDDEN_EXCEPTIONS: Final[frozenset[str]] = frozenset(
    {
        "BaseException",
        "SystemExit",
        "KeyboardInterrupt",
        "GeneratorExit",
        "BaseExceptionGroup",
    }
)

_FORBIDDEN_CALLABLES: Final[frozenset[str]] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "help",
        "exit",
        "quit",
        "super",
        "object",
        "staticmethod",
        "classmethod",
        "property",
        "copyright",
        "credits",
        "license",
        *_FORBIDDEN_EXCEPTIONS,
    }
)

_FORBIDDEN_INTERPRETER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "mro",
        "func_globals",
        "func_code",
        "func_closure",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
    }
)

_FORBIDDEN_BPY_OPS_PREFIXES: Final[tuple[str, ...]] = (
    "bpy.ops.script",
    "bpy.ops.text",
    "bpy.ops.text_editor",
    "bpy.ops.preferences",
    "bpy.ops.extensions",
    "bpy.ops.console",
    "bpy.ops.export_scene",
    "bpy.ops.import_scene",
    "bpy.ops.export_mesh",
    "bpy.ops.import_mesh",
    "bpy.ops.export_anim",
    "bpy.ops.import_anim",
    "bpy.ops.import_curve",
    "bpy.ops.file",
    "bpy.ops.wm",
    "bpy.ops.render",
    "bpy.ops.clip",
    "bpy.ops.asset",
    "bpy.ops.sound",
    "bpy.ops.font",
    "bpy.ops.cachefile",
    "bpy.ops.workspace",
    "bpy.ops.buttons",
    "bpy.ops.ptcache",
    "bpy.ops.info",
    "bpy.ops.cycles",
    "bpy.ops.fluid",
    "bpy.ops.dpaint",
    "bpy.ops.poselib",
)

_FORBIDDEN_BPY_PATHS: Final[tuple[str, ...]] = (
    # Unjailed file-I/O & script operators inside otherwise-allowed submodules
    "bpy.ops.image.open",
    "bpy.ops.image.open_images",
    "bpy.ops.image.replace",
    "bpy.ops.image.save",
    "bpy.ops.image.save_as",
    "bpy.ops.image.save_all_modified",
    "bpy.ops.image.save_sequence",
    "bpy.ops.image.external_edit",
    "bpy.ops.image.project_edit",
    "bpy.ops.image.clipboard_copy",
    "bpy.ops.image.clipboard_paste",
    "bpy.ops.image.import_as_mesh_planes",
    "bpy.ops.image.file_browse",
    "bpy.ops.image.unpack",
    "bpy.ops.image.reload",
    "bpy.ops.image.read_viewlayers",
    "bpy.ops.uv.export_layout",
    "bpy.ops.collection.export_all",
    "bpy.ops.collection.exporter_add",
    "bpy.ops.collection.exporter_export",
    "bpy.ops.collection.exporter_move",
    "bpy.ops.collection.exporter_remove",
    "bpy.ops.collection.importer_add",
    "bpy.ops.collection.importer_remove",
    "bpy.ops.scene.freestyle_module_open",
    "bpy.ops.scene.drop_scene_asset",
    "bpy.ops.object.multires_external_save",
    "bpy.ops.object.volume_import",
    "bpy.ops.object.empty_image_add",
    "bpy.ops.object.collection_external_asset_drop",
    "bpy.ops.object.bake",
    "bpy.ops.object.geometry_node_bake_single",
    "bpy.ops.object.geometry_node_bake_pack_single",
    "bpy.ops.object.geometry_node_bake_unpack_single",
    "bpy.ops.object.geometry_node_bake_delete_single",
    "bpy.ops.object.simulation_nodes_cache_bake",
    "bpy.ops.object.ocean_bake",
    "bpy.ops.object.bake_image",
    "bpy.ops.object.lightprobe_cache_bake",
    "bpy.ops.object.multires_external_pack",
    "bpy.ops.object.simulation_nodes_cache_calculate_to_frame",
    "bpy.ops.object.simulation_nodes_cache_delete",
    "bpy.ops.object.modifier_add_node_group",
    "bpy.ops.object.copy_global_transform",
    "bpy.ops.object.copy_relative_transform",
    "bpy.ops.object.paste_transform",
    "bpy.ops.object.quick_smoke",
    "bpy.ops.object.quick_liquid",
    "bpy.ops.object.quick_fur",
    "bpy.ops.node.add_image",
    "bpy.ops.node.add_import_node",
    "bpy.ops.node.add_node",
    "bpy.ops.node.add_and_link_node",
    "bpy.ops.node.add_file",
    "bpy.ops.node.swap_node",
    "bpy.ops.node.add_zone",
    "bpy.ops.node.swap_zone",
    "bpy.ops.node.add_group_asset",
    "bpy.ops.node.swap_group_asset",
    "bpy.ops.node.shader_script_update",
    "bpy.ops.node.read_viewlayers",
    "bpy.ops.node.clipboard_copy",
    "bpy.ops.node.clipboard_paste",
    "bpy.ops.node.delete_copy_reconnect",
    "bpy.ops.node.nw_save_viewer",
    "bpy.ops.sequencer.export_subtitles",
    "bpy.ops.sequencer.movie_strip_add",
    "bpy.ops.sequencer.movieclip_strip_add",
    "bpy.ops.sequencer.sound_strip_add",
    "bpy.ops.sequencer.image_strip_add",
    "bpy.ops.sequencer.change_path",
    "bpy.ops.sequencer.reload",
    "bpy.ops.sequencer.add_scene_strip_from_scene_asset",
    "bpy.ops.sequencer.strip_modifier_add_node_group",
    "bpy.ops.sequencer.copy",
    "bpy.ops.sequencer.paste",
    "bpy.ops.sequencer.text_edit_copy",
    "bpy.ops.sequencer.text_edit_cut",
    "bpy.ops.sequencer.text_edit_paste",
    "bpy.ops.anim.keying_set_export",
    "bpy.ops.anim.copy_driver_button",
    "bpy.ops.anim.paste_driver_button",
    "bpy.ops.brush.asset_activate",
    "bpy.ops.brush.asset_load_preview",
    "bpy.ops.brush.asset_save",
    "bpy.ops.brush.asset_save_as",
    "bpy.ops.brush.asset_revert",
    "bpy.ops.brush.asset_delete",
    "bpy.ops.brush.asset_edit_metadata",
    "bpy.ops.ed.lib_id_load_custom_preview",
    "bpy.ops.graph.sound_to_samples",
    "bpy.ops.material.copy",
    "bpy.ops.material.paste",
    "bpy.ops.outliner.id_copy",
    "bpy.ops.outliner.id_paste",
    "bpy.ops.outliner.id_linked_relocate",
    "bpy.ops.outliner.lib_operation",
    "bpy.ops.outliner.lib_relocate",
    "bpy.ops.paint.image_from_view",
    "bpy.ops.pose.copy",
    "bpy.ops.pose.paste",
    "bpy.ops.pose.selection_set_copy",
    "bpy.ops.pose.selection_set_paste",
    "bpy.ops.screen.screenshot",
    "bpy.ops.screen.screenshot_area",
    "bpy.ops.view3d.camera_background_image_add",
    "bpy.ops.view3d.copybuffer",
    "bpy.ops.view3d.pastebuffer",
    "bpy.ops.ui.button_execute",
    "bpy.ops.ui.editsource",
    "bpy.ops.ui.reloadtranslation",
    "bpy.ops.ui.copy_as_driver_button",
    "bpy.ops.ui.copy_data_path_button",
    "bpy.ops.ui.copy_python_command_button",
    "bpy.ops.ui.i18n_updatetranslation_work_repo",
    "bpy.ops.ui.i18n_updatetranslation_blender_repo",
    # bpy.data file-I/O & scripts
    "bpy.data.libraries",
    "bpy.data.texts",
    "bpy.data.scripts",
    "bpy.data.temp_data",
    "bpy.data.cache_files",
    "bpy.data.window_managers",
    "bpy.data.file_path_foreach",
    "bpy.data.file_path_map",
    "bpy.data.pack_linked_ids_hierarchy",
    "bpy.data.images.load",
    "bpy.data.fonts.load",
    "bpy.data.sounds.load",
    "bpy.data.movieclips.load",
    # bpy.app / bpy.msgbus / bpy.props / bpy.types / bpy.context
    "bpy.app.driver_namespace",
    "bpy.app.handlers",
    "bpy.app.timers",
    "bpy.app.icons",
    "bpy.app.translations",
    "bpy.app.binary_path",
    "bpy.app.tempdir",
    "bpy.app.cachedir",
    "bpy.app.python_args",
    "bpy.msgbus",
    "bpy.props",
    "bpy.types.Operator",
    "bpy.types.Panel",
    "bpy.types.AddonPreferences",
    "bpy.types.Macro",
    "bpy.context.preferences",
    "bpy.context.window",
    "bpy.context.window_manager",
    "bpy.context.blend_data",
    "bpy.context.copy",
    "bpy.data.all_ids",
    "bpy.data.user_map",
    "bpy.ops.sequencer.rebuild_proxy",
)

_MODULE_NAVIGATION: Final[frozenset[str]] = frozenset(
    {
        "ops",
        "utils",
        "app",
        "path",
        "msgbus",
        "props",
        "wm",
        "script",
        "preferences",
        "extensions",
        "console",
        "export_scene",
        "import_scene",
    }
)

_FORBIDDEN_BARE_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "driver_namespace",
        "handlers",
        "timers",
        "app_handlers",
        "libraries",
        "texts",
        "scripts",
        "register_class",
        "unregister_class",
        "execfile",
        "load_scripts",
        "open_mainfile",
        "read_homefile",
        "save_as_mainfile",
        "save_mainfile",
        "quit_blender",
        "read_factory_settings",
        "read_factory_userpref",
        "read_userpref",
        "save_userpref",
        "save_homefile",
        "url_open",
        "path_open",
        "console_toggle",
        "python_file_run",
        "run_script",
        "addon_install",
        "addon_enable",
        "addon_disable",
        "addon_remove",
        "repo_sync",
        "script_paths",
        "script_directories",
        "user_resource",
        "modules_from_path",
        "binary_path",
        "as_pointer",
        "driver_add",
        "driver_remove",
        "preferences",
        "filepaths",
        "load",
        "save",
        "save_as",
        "save_render",
        "unpack",
        "obj_export",
        "stl_export",
        "ply_export",
        "usd_export",
        "alembic_export",
        "collada_export",
        "obj_import",
        "stl_import",
        "ply_import",
        "usd_import",
        "alembic_import",
        "collada_import",
        "play_rendered_anim",
        "format_map",
        "make_dataclass",
        "namedtuple",
        # Defense-in-depth against OS/process execution & sys.modules access
        "modules",
        "popen",
        "system",
        "spawn",
        "execv",
        "execl",
        # Stdlib RCE / dynamic-class / descriptor defense-in-depth
        "get_type_hints",
        "ForwardRef",
        "singledispatch",
        "singledispatchmethod",
        "ABCMeta",
        "NamedTuple",
        "NamedTupleMeta",
        "TypedDict",
        "FunctionType",
        "MethodDescriptorType",
        "MethodWrapperType",
        "WrapperDescriptorType",
        "GenericAlias",
        "TypeAliasType",
        "NewType",
        "dataclass",
        "wraps",
        "update_wrapper",
        "cached_property",
        "total_ordering",
        "SystemRandom",
        # bpy.utils / bpy.path / bpy.app / bpy.msgbus / bpy.data defense-in-depth
        "subscribe_rna",
        "temp_data",
        "cache_files",
        "window_managers",
        "file_path_foreach",
        "file_path_map",
        "register_classes_factory",
        "register_submodule_factory",
        "register_cli_command",
        "unregister_cli_command",
        "register_preset_path",
        "unregister_preset_path",
        "register_tool",
        "unregister_tool",
        "register_manual_map",
        "unregister_manual_map",
        "load_scripts_extensions",
        "keyconfig_set",
        "keyconfig_init",
        "expose_bundled_modules",
        "refresh_script_paths",
        "preset_find",
        "preset_paths",
        "resource_path",
        "system_resource",
        "script_path_user",
        "script_paths_pref",
        "script_paths_system_environment",
        "app_template_paths",
        "extension_path_user",
        "blend_paths",
        "module_names",
        "resolve_ncase",
        "tempdir",
        "cachedir",
        "load_from_file",
        "new_triangles_from_file",
        "reload",
        "tag_script_reload",
        "fileselect_add",
        # bpy.ops file-I/O defense-in-depth
        "save_auto_save",
        "revert_mainfile",
        "recover_last_session",
        "recover_auto_save",
        "read_history",
        "url_open_preset",
        "execute_preset",
        "save_sequence",
        "fbx_import",
        "grease_pencil_export_svg",
        "grease_pencil_export_pdf",
        "grease_pencil_import_svg",
        "collection_export_all",
        "export_all",
        "exporter_export",
        "export_layout",
        "export_subtitles",
        "open_images",
        "import_as_mesh_planes",
        "drop_import_file",
        "drop_blend_file",
        "freestyle_module_open",
        "multires_external_save",
        "volume_import",
        "append_activate",
        "sysinfo",
        "mixdown",
        "screenshot",
        "screenshot_area",
        "keying_set_export",
        "asset_download",
        "assets_download",
        "bundle_install",
        "catalogs_save",
        "open_containing_blend_file",
        # Iter 4 defense-in-depth: operator callables, RNA reflection/context escape, remaining I/O ops & RNA funcs
        "attrgetter",
        "methodcaller",
        "path_resolve",
        "bl_rna_get_subclass",
        "bl_rna_get_subclass_py",
        "bl_system_properties_get",
        "blend_data",
        "window_manager",
        "keyconfigs",
        "clipboard",
        "modal_handler_add",
        "event_timer_add",
        "register_node_group_operators",
        "draw_cursor_add",
        "draw_handler_add",
        "pack_linked_ids_hierarchy",
        "as_module",
        "autoexec_paths",
        "use_preferences_save",
        "addons",
        "denoise_animation",
        "merge_images",
        "asset_save",
        "asset_save_as",
        "asset_revert",
        "asset_delete",
        "bake_image",
        "lightprobe_cache_bake",
        "multires_external_pack",
        "reloadtranslation",
        "bake_all",
        "bake_data",
        "bake_guides",
        "bake_mesh",
        "bake_noise",
        "bake_particles",
        "debug_relations_graphviz",
        "debug_stats_gnuplot",
        "new_image",
        "new_movie",
        "new_sound",
        # Iter 5 defense-in-depth: wrapper class leaks, Preferences/BlendData escapes, RNA _PropertyDeferred leaks
        "default_factory",
        "func",
        "studio_lights",
        "asset_libraries",
        "extensions",
        "all_ids",
        "user_map",
        "rna_type",
        "fixed_type",
        "srna",
        "nested",
        "function",
        "keywords",
        # Iter 6 defense-in-depth: PEP 657 AttributeError.obj receiver laundering
        "obj",
        # Iter 7 defense-in-depth: hidden-I/O copybuffer, clipboard, poselib, project_edit & preset writers
        # (empirically verified 0 collisions across all bpy.types.*.bl_rna.properties in Blender 5.2.5 LTS)
        "copybuffer",
        "pastebuffer",
        "copy_as_asset",
        "paste_asset",
        "create_pose_asset",
        "project_edit",
        "clipboard_copy",
        "clipboard_paste",
        "delete_copy_reconnect",
        "id_copy",
        "id_paste",
        "copy_global_transform",
        "copy_relative_transform",
        "paste_transform",
        "selection_set_copy",
        "selection_set_paste",
        "i18n_updatetranslation_work_repo",
        "preset_add",
        "safe_areas_preset_add",
        "node_color_preset_add",
        "hair_dynamics_preset_add",
        "gpencil_brush_preset_add",
        "gpencil_material_preset_add",
        "text_strip_style_preset_add",
        # Iter 8 defense-in-depth: Mantaflow FLUID replay/tempdir leaks, quick_* ops, DynamicPaint
        # tempdir leak, SpaceFileBrowser host-path leaks, Sound.factory aud gateway & remaining I/O ops
        # (empirically verified 0 Dead End #2 collisions across all bpy.types.*.bl_rna.properties)
        "quick_smoke",
        "quick_liquid",
        "quick_fur",
        "editsource",
        "i18n_updatetranslation_blender_repo",
        "nw_save_viewer",
        "domain_settings",
        "cache_directory",
        "image_output_path",
        "factory",
        "system_folders",
        "system_bookmarks",
        "bookmarks",
        "recent_folders",
        "directory",
    }
)

_FORBIDDEN_ASSIGN_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "expression",
        "script",
        "use_self",
        "script_directory",
        "use_scripts_auto_execute",
        "filepath",
        "filepath_raw",
        "directory",
        "base_path",
        # Iter 6 exhaustive Blender 5.2.5 LTS writable FILE_PATH/DIR_PATH/FILE_NAME RNA props
        "file_name",
        "filename",
        "custom_filepath",
        "bake_directory",
        "cache_directory",
        "image_output_path",
        "proxy_dir",
        "custom_directory",
        "render_output_directory",
        "render_cache_directory",
        "temporary_directory",
        "font_directory",
        "sound_directory",
        "texture_directory",
        "texture_cache_directory",
        "i18n_branches_directory",
        "font_path_ui",
        "font_path_ui_mono",
        "image_editor",
        "text_editor",
        "animation_player",
        "active_keyconfig",
        # Iter 7 multiview, render-cache, texture-cache, placeholder & preview sidecar write flags
        "file_suffix",
        "use_multiview",
        "use_render_cache",
        "use_texture_cache",
        "use_auto_generate_texture_cache",
        "use_placeholder",
        "use_save_buffers",
        "use_preview",
        # Iter 8 physics/simulation/cache/proxy disk-write switches
        "fluid_type",
        "export_manta_script",
        "cache_type",
        "use_disk_cache",
        "use_external",
        "bake_target",
        "surface_format",
        "use_custom_path",
        "use_proxy_custom_directory",
        "use_proxy_custom_file",
        # Iter 12 autopack switch (verified 0 collisions: only BlendData.use_autopack in Blender 5.2.5 LTS)
        "use_autopack",
    }
)

_EXPLICITLY_FORBIDDEN_NODES: Final[dict[type[ast.AST], str]] = {
    ast.Lambda: "lambda expressions are forbidden in safe mode (use def instead)",
    ast.ClassDef: "class definitions are forbidden in safe mode",
    ast.Global: "'global' statements are forbidden in safe mode",
    ast.Nonlocal: "'nonlocal' statements are forbidden in safe mode",
    ast.AsyncFunctionDef: "async function definitions are forbidden in safe mode",
    ast.AsyncFor: "async for loops are forbidden in safe mode",
    ast.AsyncWith: "async with statements are forbidden in safe mode",
    ast.Await: "await expressions are forbidden in safe mode",
    ast.Yield: "generator 'yield' expressions are forbidden in safe mode",
    ast.YieldFrom: "generator 'yield from' expressions are forbidden in safe mode",
    ast.NamedExpr: "assignment expressions (':=') are forbidden in safe mode",
    ast.Match: "'match' statements are forbidden in safe mode",
}

_ALLOWED_NODE_TYPES: Final[tuple[type[ast.AST], ...]] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Delete,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.If,
    ast.For,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.ExceptHandler,
    ast.Raise,
    ast.Assert,
    ast.With,
    ast.withitem,
    ast.FunctionDef,
    ast.Return,
    ast.arguments,
    ast.arg,
    ast.keyword,
    ast.Call,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.Constant,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.Starred,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Import,
    ast.ImportFrom,
    # Pure operator leaves
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.MatMult,
    ast.And,
    ast.Or,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Invert,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)


_STRING_FORMATTER = string.Formatter()


def _nfkc(name: str) -> str:
    return unicodedata.normalize("NFKC", name)


def _is_dunder(name: str) -> bool:
    norm = _nfkc(name)
    return len(norm) >= 4 and norm.startswith("__") and norm.endswith("__")


def _validate_format_string(fmt_str: str, lineno: int | None, _depth: int = 0) -> None:
    """Recursively validate a static str.format() template using string.Formatter."""
    if _depth > 4:
        raise SandboxViolation(
            "Nested format string depth exceeded in safe mode",
            lineno,
            rule="FORBIDDEN_FORMAT",
        )
    try:
        parsed_fields = list(_STRING_FORMATTER.parse(fmt_str))
    except ValueError as exc:
        raise SandboxViolation(
            f"Invalid format string: {exc}",
            lineno,
            rule="FORBIDDEN_FORMAT",
        ) from exc

    for _literal_text, field_name, format_spec, _conversion in parsed_fields:
        if field_name is not None:
            norm_field = _nfkc(field_name)
            if "." in norm_field or "[" in norm_field or "]" in norm_field:
                raise SandboxViolation(
                    "Format string attribute/index traversal is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_FORMAT",
                )
            if norm_field.startswith("_"):
                raise SandboxViolation(
                    "Format string private field access is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_FORMAT",
                )
        if format_spec:
            _validate_format_string(format_spec, lineno, _depth + 1)


def _attr_chain(node: ast.AST) -> list[str] | None:
    """Return dotted name segments for pure `Name(.attr)*` chains, else None."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(_nfkc(cur.attr))
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(_nfkc(cur.id))
        parts.reverse()
        return parts
    return None


def _matches_dotted_prefix(dotted: str, prefix: str) -> bool:
    return dotted == prefix or dotted.startswith(prefix + ".")


def _index_tree_and_check_limits(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    """Iteratively verify node count, nesting depth, and build parent lookup map."""
    parents: dict[ast.AST, ast.AST] = {}
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > MAX_AST_NODES:
            raise SandboxViolation(
                f"Code exceeds maximum AST complexity ({MAX_AST_NODES} nodes)",
                getattr(node, "lineno", 1),
                rule="AST_NODE_LIMIT",
            )
        if depth > MAX_NESTING_DEPTH:
            raise SandboxViolation(
                f"Code exceeds maximum AST nesting depth ({MAX_NESTING_DEPTH})",
                getattr(node, "lineno", 1),
                rule="AST_DEPTH_LIMIT",
            )
        for child in ast.iter_child_nodes(node):
            parents[child] = node
            stack.append((child, depth + 1))
    return parents


def _is_one_arg_type_call(node: ast.AST | None) -> bool:
    """Return True if `node` is a direct 1-argument `type(x)` call expression."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and _nfkc(node.func.id) == "type"
        and len(node.args) == 1
        and not node.keywords
        and not isinstance(node.args[0], ast.Starred)
    )


def _is_nodes_attr_load(node: ast.AST | None) -> bool:
    """Return True if `node` is an `<expr>.nodes` attribute load expression."""
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and _nfkc(node.attr) == "nodes"
    )


def _is_modifiers_attr_load(node: ast.AST | None) -> bool:
    """Return True if `node` is an `<expr>.modifiers` attribute load expression."""
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and _nfkc(node.attr) == "modifiers"
    )


def _collect_aliases_and_bindings(
    tree: ast.AST,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Pre-collect plain `type(x)` / `<expr>.nodes` / `<expr>.modifiers` alias variables and ALL bound/deleted names.

    Returns `(type_alias_vars, nodes_alias_vars, modifiers_alias_vars, all_bound_names)`:
      - `type_alias_vars`: NFKC-normalized variable names bound ONLY via single
        plain-variable `Assign` (`kind = type(x)`) or `AnnAssign` (`kind: T = type(x)`),
        with zero other bindings or deletions anywhere in `tree`.
      - `nodes_alias_vars`: NFKC-normalized variable names bound ONLY via single
        plain-variable `Assign` (`nodes = expr.nodes`) or `AnnAssign` (`nodes: T = expr.nodes`),
        with zero other bindings or deletions anywhere in `tree`.
      - `modifiers_alias_vars`: NFKC-normalized variable names bound ONLY via single
        plain-variable `Assign` (`mods = expr.modifiers`) or `AnnAssign` (`mods: T = expr.modifiers`),
        with zero other bindings or deletions anywhere in `tree`.
      - `all_bound_names`: every NFKC-normalized identifier bound or deleted
        anywhere in `tree` (order-independent shadowing guard for observer builtins).
    """
    type_alias_target_nodes: set[ast.Name] = set()
    candidate_type_aliases: set[str] = set()
    nodes_alias_target_nodes: set[ast.Name] = set()
    candidate_nodes_aliases: set[str] = set()
    modifiers_alias_target_nodes: set[ast.Name] = set()
    candidate_modifiers_aliases: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            if _is_one_arg_type_call(node.value):
                type_alias_target_nodes.add(node.targets[0])
                candidate_type_aliases.add(_nfkc(node.targets[0].id))
            elif _is_nodes_attr_load(node.value):
                nodes_alias_target_nodes.add(node.targets[0])
                candidate_nodes_aliases.add(_nfkc(node.targets[0].id))
            elif _is_modifiers_attr_load(node.value):
                modifiers_alias_target_nodes.add(node.targets[0])
                candidate_modifiers_aliases.add(_nfkc(node.targets[0].id))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if _is_one_arg_type_call(node.value):
                type_alias_target_nodes.add(node.target)
                candidate_type_aliases.add(_nfkc(node.target.id))
            elif _is_nodes_attr_load(node.value):
                nodes_alias_target_nodes.add(node.target)
                candidate_nodes_aliases.add(_nfkc(node.target.id))
            elif _is_modifiers_attr_load(node.value):
                modifiers_alias_target_nodes.add(node.target)
                candidate_modifiers_aliases.add(_nfkc(node.target.id))

    other_bound_type: set[str] = set()
    other_bound_nodes: set[str] = set()
    other_bound_modifiers: set[str] = set()
    all_bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            norm = _nfkc(node.id)
            all_bound.add(norm)
            if node not in type_alias_target_nodes:
                other_bound_type.add(norm)
            if node not in nodes_alias_target_nodes:
                other_bound_nodes.add(norm)
            if node not in modifiers_alias_target_nodes:
                other_bound_modifiers.add(norm)
        elif isinstance(node, ast.FunctionDef):
            norm = _nfkc(node.name)
            all_bound.add(norm)
            other_bound_type.add(norm)
            other_bound_nodes.add(norm)
            other_bound_modifiers.add(norm)
        elif isinstance(node, ast.arg):
            norm = _nfkc(node.arg)
            all_bound.add(norm)
            other_bound_type.add(norm)
            other_bound_nodes.add(norm)
            other_bound_modifiers.add(norm)
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            norm = _nfkc(node.name)
            all_bound.add(norm)
            other_bound_type.add(norm)
            other_bound_nodes.add(norm)
            other_bound_modifiers.add(norm)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                norm = _nfkc(alias.asname or alias.name.split(".")[0])
                all_bound.add(norm)
                other_bound_type.add(norm)
                other_bound_nodes.add(norm)
                other_bound_modifiers.add(norm)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    norm = _nfkc(alias.asname or alias.name)
                    all_bound.add(norm)
                    other_bound_type.add(norm)
                    other_bound_nodes.add(norm)
                    other_bound_modifiers.add(norm)

    return (
        candidate_type_aliases - other_bound_type,
        candidate_nodes_aliases - other_bound_nodes,
        candidate_modifiers_aliases - other_bound_modifiers,
        all_bound,
    )


def _is_int_or_none_constant(expr: ast.AST) -> bool:
    return isinstance(expr, ast.Constant) and (
        expr.value is None or isinstance(expr.value, int)
    )


class _SafeModeValidator(ast.NodeVisitor):
    """Deny-by-default AST validator."""

    def __init__(
        self,
        parents: dict[ast.AST, ast.AST],
        declared_functions: set[str],
        all_imported: set[str],
        all_from_imported: set[str],
        all_from_import_targets: dict[str, set[tuple[str, str]]],
        type_alias_vars: set[str],
        nodes_alias_vars: set[str],
        modifiers_alias_vars: set[str],
        all_bound_names: set[str],
    ) -> None:
        self._parents = parents
        self.functions: set[str] = {_nfkc(fn) for fn in declared_functions}
        self._all_imported: set[str] = {"bpy"} | {_nfkc(name) for name in all_imported}
        self._all_from_imported: set[str] = {_nfkc(name) for name in all_from_imported}
        self._all_from_import_targets: dict[str, set[tuple[str, str]]] = (
            all_from_import_targets
        )
        self._type_alias_vars: set[str] = type_alias_vars
        self._nodes_alias_vars: set[str] = nodes_alias_vars
        self._modifiers_alias_vars: set[str] = modifiers_alias_vars
        self._all_bound_names: set[str] = all_bound_names

    def _is_attr_receiver(self, node: ast.AST) -> bool:
        parent = self._parents.get(node)
        return isinstance(parent, ast.Attribute) and parent.value is node

    def _is_direct_call_target(self, node: ast.AST) -> bool:
        parent = self._parents.get(node)
        return isinstance(parent, ast.Call) and parent.func is node

    def _is_unshadowed_builtin(self, func: ast.expr, names: frozenset[str]) -> bool:
        """Return True iff `func` is a bare builtin `Name` in `names` never bound in this AST."""
        if not isinstance(func, ast.Name):
            return False
        fname = _nfkc(func.id)
        return (
            fname in names
            and fname not in self._all_bound_names
            and fname not in self._all_imported
            and fname not in self._all_from_imported
            and fname not in self.functions
        )

    def _is_readonly_type_inspection(self, node: ast.AST) -> bool:
        """Allow a type/class/symbol reference strictly in pure read-only inspection contexts."""
        parent = self._parents.get(node)
        if isinstance(parent, ast.Compare) and (
            parent.left is node or any(comp is node for comp in parent.comparators)
        ):
            return True
        if isinstance(parent, ast.FormattedValue) and parent.value is node:
            return True
        if (
            isinstance(parent, ast.Call)
            and self._is_unshadowed_builtin(parent.func, _READONLY_TYPE_INSPECTORS)
            and any(arg is node for arg in parent.args)
        ):
            return True
        # Allow nested `Tuple` / chained `BitOr` classinfo trees strictly as `args[1]` of `isinstance`/`issubclass`.
        cur: ast.AST = node
        climbed = False
        while (
            isinstance(parent, ast.Tuple)
            and any(elt is cur for elt in parent.elts)
        ) or (
            isinstance(parent, ast.BinOp)
            and isinstance(parent.op, ast.BitOr)
            and (parent.left is cur or parent.right is cur)
        ):
            climbed = True
            cur = parent
            parent = self._parents.get(cur)
        return (
            climbed
            and isinstance(parent, ast.Call)
            and self._is_unshadowed_builtin(parent.func, _CLASSINFO_INSPECTORS)
            and len(parent.args) == 2
            and not parent.keywords
            and parent.args[1] is cur
        )

    def _is_allowed_bpy_type_ref(self, node: ast.Attribute) -> bool:
        """Allow `bpy.types.<Type>` only in read-only inspection contexts or `.bl_rna` metadata access."""
        parent = self._parents.get(node)
        if (
            isinstance(parent, ast.Attribute)
            and parent.value is node
            and _nfkc(parent.attr) in _ALLOWED_BPY_TYPE_ATTRS
        ):
            return True
        return self._is_readonly_type_inspection(node)

    def _is_allowed_type_alias_assign(self, node: ast.Call) -> bool:
        """Allow 1-arg `type(x)` on the RHS of a plain `kind = type(x)` alias assignment."""
        parent = self._parents.get(node)
        if (
            isinstance(parent, ast.Assign)
            and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.targets[0].id) in self._type_alias_vars
        if (
            isinstance(parent, ast.AnnAssign)
            and isinstance(parent.target, ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.target.id) in self._type_alias_vars
        return False

    def _is_nodes_expr(self, expr: ast.AST) -> bool:
        """Return True iff `expr` is `<expr>.nodes` or a tracked plain `.nodes` alias."""
        if _is_nodes_attr_load(expr):
            return True
        return (
            isinstance(expr, ast.Name)
            and isinstance(expr.ctx, ast.Load)
            and _nfkc(expr.id) in self._nodes_alias_vars
        )

    def _is_allowed_nodes_alias_assign(self, node: ast.Attribute) -> bool:
        """Allow `<expr>.nodes` on the RHS of a plain `nodes = <expr>.nodes` alias assignment."""
        parent = self._parents.get(node)
        if (
            isinstance(parent, ast.Assign)
            and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.targets[0].id) in self._nodes_alias_vars
        if (
            isinstance(parent, ast.AnnAssign)
            and isinstance(parent.target, ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.target.id) in self._nodes_alias_vars
        return False

    def _is_allowed_nodes_ref(
        self, node: ast.AST, *, allow_alias_assign: bool
    ) -> bool:
        """Confine `<expr>.nodes` and tracked `.nodes` aliases strictly to non-escaping contexts."""
        if (
            allow_alias_assign
            and isinstance(node, ast.Attribute)
            and self._is_allowed_nodes_alias_assign(node)
        ):
            return True
        if self._is_attr_receiver(node):
            return True
        parent = self._parents.get(node)
        if isinstance(parent, ast.Subscript) and parent.value is node:
            return True
        if isinstance(parent, ast.For) and parent.iter is node:
            return True
        if isinstance(parent, ast.comprehension) and (
            parent.iter is node or any(if_expr is node for if_expr in parent.ifs)
        ):
            return True
        if (
            isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.Assert))
            and parent.test is node
        ):
            return True
        if (
            isinstance(parent, ast.UnaryOp)
            and isinstance(parent.op, ast.Not)
            and parent.operand is node
        ):
            return True
        if isinstance(parent, ast.Call):
            if (
                self._is_unshadowed_builtin(parent.func, _NODES_SAFE_SINGLE_ARG_BUILTINS)
                and len(parent.args) == 1
                and not parent.keywords
                and parent.args[0] is node
            ):
                return True
            if (
                self._is_unshadowed_builtin(parent.func, frozenset({"enumerate"}))
                and len(parent.args) >= 1
                and parent.args[0] is node
                and not any(isinstance(a, ast.Starred) for a in parent.args)
            ):
                return True
        return self._is_readonly_type_inspection(node)

    def _validate_nodes_new_call(self, node: ast.Call, lineno: int | None) -> None:
        """Require a single static non-forbidden string literal node type on `<nodes>.new(...)`."""
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            raise SandboxViolation(
                "Unpacking '*args'/'**kwargs' into '.nodes.new()' is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_NODE_TYPE",
            )
        type_expr: ast.expr | None = None
        if len(node.args) == 1 and not node.keywords:
            type_expr = node.args[0]
        elif (
            len(node.args) == 0
            and len(node.keywords) == 1
            and node.keywords[0].arg is not None
            and _nfkc(node.keywords[0].arg) == "type"
        ):
            type_expr = node.keywords[0].value
        else:
            raise SandboxViolation(
                "'.nodes.new()' requires exactly one static node type string literal (positional or 'type=...') in safe mode",
                lineno,
                rule="FORBIDDEN_NODE_TYPE",
            )
        if not isinstance(type_expr, ast.Constant) or not isinstance(type_expr.value, str):
            raise SandboxViolation(
                "'.nodes.new()' requires a static string literal node type in safe mode",
                lineno,
                rule="FORBIDDEN_NODE_TYPE",
            )
        raw_type = type_expr.value
        norm_type = _nfkc(raw_type).strip()
        if (
            raw_type in _FORBIDDEN_NODE_TYPES
            or norm_type in _FORBIDDEN_NODE_TYPES
            or norm_type.lower() in _FORBIDDEN_NODE_TYPES_LOWER
        ):
            raise SandboxViolation(
                f"Creating node type {raw_type!r} is forbidden in safe mode (unjailed file I/O or external script)",
                lineno,
                rule="FORBIDDEN_NODE_TYPE",
            )

    def _validate_foreach_set_call(self, node: ast.Call, lineno: int | None) -> None:
        """Allow 1-arg array foreach_set(seq) and 2-arg collection foreach_set(static_safe_attr, seq)."""
        if any(isinstance(a, ast.Starred) for a in node.args) or bool(node.keywords):
            raise SandboxViolation(
                "'.foreach_set()' does not permit '*args' or keyword arguments in safe mode",
                lineno,
                rule="FORBIDDEN_ASSIGN_ATTR",
            )
        if len(node.args) == 1:
            # 1-argument `bpy_prop_array.foreach_set(seq)` (e.g. `img.pixels.foreach_set(rgba)`).
            return
        if len(node.args) != 2:
            raise SandboxViolation(
                "'.foreach_set()' requires 1 argument (array) or 2 arguments (static attribute name, sequence) in safe mode",
                lineno,
                rule="FORBIDDEN_ASSIGN_ATTR",
            )
        attr_arg = node.args[0]
        if not isinstance(attr_arg, ast.Constant) or not isinstance(attr_arg.value, str):
            raise SandboxViolation(
                "2-argument '.foreach_set(attr, seq)' requires a static string literal attribute name in safe mode",
                lineno,
                rule="FORBIDDEN_ASSIGN_ATTR",
            )
        raw_attr = attr_arg.value
        norm_attr = _nfkc(raw_attr)
        segments = norm_attr.split(".")
        if not norm_attr or any(not seg for seg in segments):
            raise SandboxViolation(
                f"Invalid attribute name {raw_attr!r} in '.foreach_set()' in safe mode",
                lineno,
                rule="FORBIDDEN_ASSIGN_ATTR",
            )
        for seg in segments:
            if (
                _is_dunder(seg)
                or seg.startswith("_")
                or seg in _FORBIDDEN_ASSIGN_ATTRS
                or seg in _FORBIDDEN_BARE_ATTRS
                or seg in _FORBIDDEN_INTERPRETER_ATTRS
                or seg in _MODULE_NAVIGATION
                or seg in _BPY_FORBIDDEN_REEXPORT_ATTRS
            ):
                raise SandboxViolation(
                    f"Modifying attribute {raw_attr!r} via '.foreach_set()' is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_ASSIGN_ATTR",
                )

    def _is_in_boolean_test(self, node: ast.AST) -> bool:
        """Return True iff `node` (optionally inside BoolOp chains) is consumed strictly as a boolean test."""
        cur: ast.AST = node
        while True:
            parent = self._parents.get(cur)
            if (
                isinstance(parent, (ast.If, ast.IfExp, ast.While, ast.Assert))
                and parent.test is cur
            ):
                return True
            if isinstance(parent, ast.comprehension) and any(
                if_expr is cur for if_expr in parent.ifs
            ):
                return True
            if (
                isinstance(parent, ast.UnaryOp)
                and isinstance(parent.op, ast.Not)
                and parent.operand is cur
            ):
                return True
            if (
                isinstance(parent, ast.Call)
                and self._is_unshadowed_builtin(parent.func, frozenset({"bool"}))
                and len(parent.args) == 1
                and not parent.keywords
                and parent.args[0] is cur
            ):
                return True
            if isinstance(parent, ast.BoolOp) and any(v is cur for v in parent.values):
                cur = parent
                continue
            return False

    def _is_modifiers_expr(self, expr: ast.AST) -> bool:
        """Return True iff `expr` is `<expr>.modifiers` or a tracked plain `.modifiers` alias."""
        if _is_modifiers_attr_load(expr):
            return True
        return (
            isinstance(expr, ast.Name)
            and isinstance(expr.ctx, ast.Load)
            and _nfkc(expr.id) in self._modifiers_alias_vars
        )

    def _is_allowed_modifiers_alias_assign(self, node: ast.Attribute) -> bool:
        """Allow `<expr>.modifiers` on the RHS of a plain `mods = <expr>.modifiers` alias assignment."""
        parent = self._parents.get(node)
        if (
            isinstance(parent, ast.Assign)
            and len(parent.targets) == 1
            and isinstance(parent.targets[0], ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.targets[0].id) in self._modifiers_alias_vars
        if (
            isinstance(parent, ast.AnnAssign)
            and isinstance(parent.target, ast.Name)
            and parent.value is node
        ):
            return _nfkc(parent.target.id) in self._modifiers_alias_vars
        return False

    def _is_allowed_modifiers_ref(
        self, node: ast.AST, *, allow_alias_assign: bool
    ) -> bool:
        """Confine `<expr>.modifiers` and tracked `.modifiers` aliases strictly to non-escaping contexts."""
        if (
            allow_alias_assign
            and isinstance(node, ast.Attribute)
            and self._is_allowed_modifiers_alias_assign(node)
        ):
            return True
        if self._is_attr_receiver(node):
            return True
        parent = self._parents.get(node)
        if isinstance(parent, ast.Subscript) and parent.value is node:
            return True
        if isinstance(parent, ast.For) and parent.iter is node:
            return True
        if isinstance(parent, ast.comprehension) and (
            parent.iter is node or any(if_expr is node for if_expr in parent.ifs)
        ):
            return True
        if self._is_in_boolean_test(node):
            return True
        if isinstance(parent, ast.Call):
            if (
                self._is_unshadowed_builtin(parent.func, _NODES_SAFE_SINGLE_ARG_BUILTINS)
                and len(parent.args) == 1
                and not parent.keywords
                and parent.args[0] is node
            ):
                return True
            if (
                self._is_unshadowed_builtin(parent.func, frozenset({"enumerate"}))
                and len(parent.args) >= 1
                and parent.args[0] is node
                and not any(isinstance(a, ast.Starred) for a in parent.args)
            ):
                return True
        return self._is_readonly_type_inspection(node)

    def _validate_modifier_creation_call(
        self, node: ast.Call, func_attr: str, lineno: int | None
    ) -> None:
        """Require static non-forbidden string literal modifier types in modifier_add() / <modifiers>.new()."""
        if any(isinstance(a, ast.Starred) for a in node.args) or any(
            kw.arg is None for kw in node.keywords
        ):
            raise SandboxViolation(
                f"Unpacking '*args'/'**kwargs' into '.{func_attr}()' is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIER_TYPE",
            )

        type_expr: ast.expr | None = None
        if func_attr == "modifier_add":
            if len(node.args) > 2:
                raise SandboxViolation(
                    "'.modifier_add()' accepts at most operator execution context positional arguments in safe mode",
                    lineno,
                    rule="FORBIDDEN_MODIFIER_TYPE",
                )
            if len(node.args) >= 1:
                arg0 = node.args[0]
                if (
                    not isinstance(arg0, ast.Constant)
                    or not isinstance(arg0.value, str)
                    or not _nfkc(arg0.value).strip().upper().startswith(("EXEC_", "INVOKE_"))
                ):
                    raise SandboxViolation(
                        "'.modifier_add()' requires a static non-forbidden 'type=' string literal in safe mode",
                        lineno,
                        rule="FORBIDDEN_MODIFIER_TYPE",
                    )
            if len(node.args) == 2:
                arg1 = node.args[1]
                if not isinstance(arg1, ast.Constant) or not isinstance(arg1.value, bool):
                    raise SandboxViolation(
                        "'.modifier_add()' requires a static boolean undo flag when passing 2 positional arguments in safe mode",
                        lineno,
                        rule="FORBIDDEN_MODIFIER_TYPE",
                    )
            seen_type = False
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                kname = _nfkc(kw.arg)
                if kname == "type":
                    if seen_type:
                        raise SandboxViolation(
                            "Duplicate 'type=' argument in '.modifier_add()' is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_MODIFIER_TYPE",
                        )
                    seen_type = True
                    type_expr = kw.value
                elif kname != "use_selected_objects":
                    raise SandboxViolation(
                        f"Unexpected keyword argument {kw.arg!r} in '.modifier_add()' in safe mode",
                        lineno,
                        rule="FORBIDDEN_MODIFIER_TYPE",
                    )
            if type_expr is None:
                # Blender `bpy.ops.object.modifier_add()` defaults `type='SUBSURF'`, which is safe.
                return
        elif func_attr == "new":
            kw_name_seen = False
            kw_type_expr: ast.expr | None = None
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                kname = _nfkc(kw.arg)
                if kname == "name":
                    if kw_name_seen:
                        raise SandboxViolation(
                            "Duplicate 'name=' argument in '.modifiers.new()' is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_MODIFIER_TYPE",
                        )
                    kw_name_seen = True
                elif kname == "type":
                    if kw_type_expr is not None:
                        raise SandboxViolation(
                            "Duplicate 'type=' argument in '.modifiers.new()' is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_MODIFIER_TYPE",
                        )
                    kw_type_expr = kw.value
                else:
                    raise SandboxViolation(
                        f"Unexpected keyword argument {kw.arg!r} in '.modifiers.new()' in safe mode",
                        lineno,
                        rule="FORBIDDEN_MODIFIER_TYPE",
                    )
            if len(node.args) == 2:
                if kw_name_seen or kw_type_expr is not None:
                    raise SandboxViolation(
                        "Duplicate positional and keyword arguments in '.modifiers.new()' are forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_MODIFIER_TYPE",
                    )
                type_expr = node.args[1]
            elif len(node.args) == 1:
                if kw_type_expr is not None:
                    if kw_name_seen:
                        raise SandboxViolation(
                            "Duplicate 'name' argument in '.modifiers.new()' is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_MODIFIER_TYPE",
                        )
                    type_expr = kw_type_expr
                elif not kw_name_seen:
                    # Supports single-argument `FCurve.modifiers.new("NOISE")`.
                    type_expr = node.args[0]
            elif len(node.args) == 0:
                type_expr = kw_type_expr
            else:
                raise SandboxViolation(
                    "'.modifiers.new()' requires a static string literal modifier type in safe mode",
                    lineno,
                    rule="FORBIDDEN_MODIFIER_TYPE",
                )
            if type_expr is None:
                raise SandboxViolation(
                    "'.modifiers.new()' requires a static string literal modifier type in safe mode",
                    lineno,
                    rule="FORBIDDEN_MODIFIER_TYPE",
                )
        else:
            return

        if not isinstance(type_expr, ast.Constant) or not isinstance(type_expr.value, str):
            raise SandboxViolation(
                f"'.{func_attr}()' requires a static string literal modifier type in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIER_TYPE",
            )
        norm_val = _nfkc(type_expr.value).strip().upper()
        if norm_val in _FORBIDDEN_MODIFIER_TYPES:
            raise SandboxViolation(
                f"Creating modifier type {type_expr.value!r} is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIER_TYPE",
            )

    def _is_higher_order_name(self, name: str) -> bool:
        if name in ALLOWED_BUILTINS and name in _HIGHER_ORDER_CALLABLES:
            return True
        if name in self._all_from_imported:
            return any(
                mod in _ALLOWED_STDLIB_SYMBOLS and orig in _HIGHER_ORDER_CALLABLES
                for mod, orig in self._all_from_import_targets.get(name, set())
            )
        return False

    def _resolve_genuine_higher_order_call(self, func: ast.expr) -> str | None:
        """Return canonical higher-order name ONLY for genuine builtin/stdlib call targets (anti-spoofing)."""
        if isinstance(func, ast.Name):
            fname = _nfkc(func.id)
            if fname in ALLOWED_BUILTINS and fname in _HIGHER_ORDER_CALLABLES:
                return fname
            if fname in self._all_from_imported:
                targets = self._all_from_import_targets.get(fname, set())
                if len(targets) == 1:
                    mod, orig = next(iter(targets))
                    if mod in _ALLOWED_STDLIB_SYMBOLS and orig in _HIGHER_ORDER_CALLABLES:
                        return orig
            return None
        if isinstance(func, ast.Attribute):
            chain = _attr_chain(func)
            if (
                chain is not None
                and len(chain) == 2
                and chain[0] in _ALLOWED_STDLIB_SYMBOLS
                and chain[0] in self._all_imported
                and chain[1] in _HIGHER_ORDER_CALLABLES
            ):
                return chain[1]
        return None

    def _is_direct_higher_order_callable_slot(
        self, node: ast.AST, *, allow_cache_wrappers: bool = True
    ) -> bool:
        """Return True iff `node` sits directly in a validated callable slot of a genuine higher-order call."""
        parent = self._parents.get(node)
        kw_name: str | None = None
        if isinstance(parent, ast.keyword) and parent.value is node:
            if parent.arg is None:
                return False
            kw_name = _nfkc(parent.arg)
            call = self._parents.get(parent)
        elif isinstance(parent, ast.Call):
            call = parent
        else:
            return False
        if not isinstance(call, ast.Call):
            return False
        ho_name = self._resolve_genuine_higher_order_call(call.func)
        if ho_name is None:
            return False
        if not allow_cache_wrappers and ho_name in {"cache", "lru_cache"}:
            return False
        if kw_name is None:
            if ho_name in {
                "map",
                "filter",
                "partial",
                "reduce",
                "starmap",
                "dropwhile",
                "takewhile",
                "filterfalse",
                "cmp_to_key",
                "cache",
                "lru_cache",
                "defaultdict",
            }:
                return bool(call.args) and call.args[0] is node
            if ho_name == "iter":
                return len(call.args) >= 2 and call.args[0] is node
            if ho_name in {"accumulate", "groupby"}:
                return len(call.args) >= 2 and call.args[1] is node
            return False
        if ho_name == "cmp_to_key":
            return kw_name == "mycmp"
        if ho_name == "lru_cache":
            return kw_name == "maxsize"
        if ho_name == "accumulate":
            return kw_name == "func"
        if ho_name in {"groupby", "sorted", "min", "max"}:
            return kw_name == "key"
        if ho_name == "dumps":
            return kw_name in {"default", "cls"}
        if ho_name == "loads":
            return kw_name in {
                "object_hook",
                "object_pairs_hook",
                "parse_float",
                "parse_int",
                "parse_constant",
                "cls",
            }
        return False

    def _is_typing_cast_call(self, call: ast.Call) -> bool:
        func = call.func
        if isinstance(func, ast.Name):
            fname = _nfkc(func.id)
            if fname in self._all_from_imported:
                targets = self._all_from_import_targets.get(fname, set())
                return len(targets) == 1 and next(iter(targets)) == ("typing", "cast")
            return False
        if isinstance(func, ast.Attribute):
            chain = _attr_chain(func)
            return chain == ["typing", "cast"] and "typing" in self._all_imported
        return False

    def _is_annotation_generic_root(self, expr: ast.expr) -> bool:
        """Allow Subscript traversal in annotations ONLY through genuine typing/stdlib/builtin generic roots."""
        if isinstance(expr, ast.Name):
            name = _nfkc(expr.id)
            if name in _BUILTIN_GENERIC_TYPES:
                return True
            if name in self._all_from_imported:
                targets = self._all_from_import_targets.get(name, set())
                if len(targets) == 1:
                    mod, orig = next(iter(targets))
                    return (mod == "typing" and orig in _TYPING_ANNOTATION_ONLY_SYMBOLS) or (
                        mod == "collections" and orig in _ALLOWED_STDLIB_SYMBOLS["collections"]
                    )
            return False
        if isinstance(expr, ast.Attribute):
            chain = _attr_chain(expr)
            if chain is not None and len(chain) == 2 and chain[0] in self._all_imported:
                return (
                    chain[0] == "typing" and chain[1] in _TYPING_ANNOTATION_ONLY_SYMBOLS
                ) or (
                    chain[0] == "collections" and chain[1] in _ALLOWED_STDLIB_SYMBOLS["collections"]
                )
        return False

    def _is_in_type_annotation(self, node: ast.AST) -> bool:
        """Return True iff `node` sits inside a static type annotation or 1st arg (`typ`) of genuine typing.cast()."""
        cur: ast.AST = node
        while True:
            parent = self._parents.get(cur)
            if parent is None:
                return False
            if isinstance(parent, ast.arg) and parent.annotation is cur:
                return True
            if isinstance(parent, ast.FunctionDef) and parent.returns is cur:
                return True
            if isinstance(parent, ast.AnnAssign) and parent.annotation is cur:
                return True
            if isinstance(parent, ast.Call):
                return (
                    self._is_typing_cast_call(parent)
                    and bool(parent.args)
                    and parent.args[0] is cur
                )
            if isinstance(parent, ast.keyword) and parent.value is cur and parent.arg is not None:
                gp = self._parents.get(parent)
                return (
                    isinstance(gp, ast.Call)
                    and self._is_typing_cast_call(gp)
                    and _nfkc(parent.arg) == "typ"
                )
            if isinstance(parent, (ast.Tuple, ast.List)):
                cur = parent
                continue
            if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.BitOr):
                cur = parent
                continue
            if isinstance(parent, ast.Subscript) and self._is_annotation_generic_root(parent.value):
                cur = parent
                continue
            return False

    def _is_except_handler_type(self, node: ast.AST) -> bool:
        parent = self._parents.get(node)
        if isinstance(parent, ast.ExceptHandler) and parent.type is node:
            return True
        if isinstance(parent, ast.Tuple):
            gp = self._parents.get(parent)
            if isinstance(gp, ast.ExceptHandler) and gp.type is parent:
                return True
        return False

    def _is_allowed_mutable_stdlib_class_ref(
        self, node: ast.AST, *, allow_fromkeys: bool = False
    ) -> bool:
        if self._is_direct_call_target(node):
            return True
        if allow_fromkeys:
            parent = self._parents.get(node)
            if (
                isinstance(parent, ast.Attribute)
                and parent.value is node
                and isinstance(parent.ctx, ast.Load)
                and _nfkc(parent.attr) == "fromkeys"
                and self._is_direct_call_target(parent)
            ):
                return True
        return (
            self._is_readonly_type_inspection(node)
            or self._is_except_handler_type(node)
            or self._is_in_type_annotation(node)
            or self._is_direct_higher_order_callable_slot(node, allow_cache_wrappers=False)
        )

    def _is_allowed_mutable_func_ref(self, node: ast.AST) -> bool:
        return (
            self._is_direct_call_target(node)
            or self._is_direct_higher_order_callable_slot(node)
            or self._is_readonly_type_inspection(node)
        )

    def _is_allowed_typing_annotation_ref(self, node: ast.AST) -> bool:
        return (
            self._is_in_type_annotation(node)
            or self._is_readonly_type_inspection(node)
        )

    def _check_binding_name(
        self,
        name: str,
        lineno: int | None,
        *,
        allow_function_def: bool = False,
        allow_from_import: bool = False,
    ) -> None:
        norm = _nfkc(name)
        if _is_dunder(norm):
            raise SandboxViolation(
                f"Binding dunder name {name!r} is forbidden",
                lineno,
                rule="DUNDER_NAME",
            )
        if norm in _FORBIDDEN_CALLABLES:
            raise SandboxViolation(
                f"Binding forbidden builtin name {name!r} is not allowed",
                lineno,
                rule="SHADOWING_FORBIDDEN",
            )
        if norm in ALLOWED_BUILTINS:
            raise SandboxViolation(
                f"Shadowing builtin {name!r} is forbidden in safe mode",
                lineno,
                rule="SHADOWING_BUILTIN",
            )
        if norm in self._all_imported:
            raise SandboxViolation(
                f"Rebinding imported module {name!r} is forbidden in safe mode",
                lineno,
                rule="SHADOWING_MODULE",
            )
        if not allow_from_import and norm in self._all_from_imported:
            raise SandboxViolation(
                f"Rebinding or deleting imported symbol {name!r} is forbidden in safe mode",
                lineno,
                rule="SHADOWING_IMPORT",
            )
        if not allow_function_def and norm in self.functions:
            raise SandboxViolation(
                f"Rebinding or deleting declared function {name!r} is forbidden in safe mode",
                lineno,
                rule="REBINDING_FUNCTION",
            )

    def generic_visit(self, node: ast.AST) -> None:
        if type(node) in _EXPLICITLY_FORBIDDEN_NODES:
            raise SandboxViolation(
                _EXPLICITLY_FORBIDDEN_NODES[type(node)],
                getattr(node, "lineno", None),
                rule="FORBIDDEN_SYNTAX",
            )
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise SandboxViolation(
                f"AST node {type(node).__name__!r} is not permitted in safe mode",
                getattr(node, "lineno", None),
                rule="DISALLOWED_AST_NODE",
            )
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        lineno = node.lineno
        for alias in node.names:
            if alias.asname is not None:
                raise SandboxViolation(
                    f"Import aliasing ('import {alias.name} as {alias.asname}') is forbidden in safe mode",
                    lineno,
                    rule="IMPORT_ALIAS",
                )
            norm_name = _nfkc(alias.name)
            parts = norm_name.split(".")
            root = parts[0]
            if root not in ALLOWED_MODULES:
                raise SandboxViolation(
                    f"Importing module {alias.name!r} is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_IMPORT",
                )
            if len(parts) > 1:
                if root == "bpy" or root in _ALLOWED_STDLIB_SYMBOLS:
                    raise SandboxViolation(
                        f"Importing submodule {alias.name!r} is forbidden in safe mode (use 'import {root}')",
                        lineno,
                        rule="FORBIDDEN_IMPORT",
                    )
                if len(parts) != 2 or parts[1] not in _ALLOWED_BLENDER_SUBMODULES.get(
                    root, frozenset()
                ):
                    raise SandboxViolation(
                        f"Importing submodule {alias.name!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_IMPORT",
                    )
            if root in self.functions or root in self._all_from_imported:
                raise SandboxViolation(
                    f"Importing module {root!r} conflicts with an existing binding in safe mode",
                    lineno,
                    rule="SHADOWING_MODULE",
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        lineno = node.lineno
        if node.level and node.level > 0:
            raise SandboxViolation(
                "Relative imports are forbidden in safe mode",
                lineno,
                rule="RELATIVE_IMPORT",
            )
        mod_name = _nfkc(node.module or "")
        parts = mod_name.split(".") if mod_name else []
        root = parts[0] if parts else ""
        if root == "bpy":
            raise SandboxViolation(
                "Use 'import bpy' and full dotted paths instead of 'from bpy import ...'",
                lineno,
                rule="FROM_BPY_FORBIDDEN",
            )
        if root not in ALLOWED_MODULES:
            raise SandboxViolation(
                f"Importing from module {mod_name!r} is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_IMPORT",
            )
        if root in _ALLOWED_STDLIB_SYMBOLS:
            if len(parts) > 1:
                raise SandboxViolation(
                    f"Importing from submodule {mod_name!r} is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_IMPORT",
                )
        else:
            if len(parts) > 2 or (
                len(parts) == 2
                and parts[1] not in _ALLOWED_BLENDER_SUBMODULES.get(root, frozenset())
            ):
                raise SandboxViolation(
                    f"Importing from submodule {mod_name!r} is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_IMPORT",
                )

        for alias in node.names:
            if alias.name == "*":
                raise SandboxViolation(
                    "Wildcard imports ('from ... import *') are forbidden in safe mode",
                    lineno,
                    rule="WILDCARD_IMPORT",
                )
            full_target = f"{mod_name}.{alias.name}"
            norm_alias = _nfkc(alias.name)
            if root in _ALLOWED_STDLIB_SYMBOLS:
                if norm_alias not in _ALLOWED_STDLIB_SYMBOLS[root]:
                    raise SandboxViolation(
                        f"Importing symbol {full_target!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_IMPORT",
                    )
            else:
                if len(parts) == 1:
                    if norm_alias not in _ALLOWED_BLENDER_TOP_SYMBOLS.get(root, frozenset()):
                        raise SandboxViolation(
                            f"Importing symbol {full_target!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_IMPORT",
                        )
                elif (
                    norm_alias.startswith("_")
                    or norm_alias in _BPY_FORBIDDEN_REEXPORT_ATTRS
                    or norm_alias in _FORBIDDEN_BARE_ATTRS
                ):
                    raise SandboxViolation(
                        f"Importing symbol {full_target!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_IMPORT",
                    )
            bound_name = _nfkc(alias.asname or alias.name)
            self._check_binding_name(bound_name, lineno, allow_from_import=True)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.decorator_list:
            raise SandboxViolation(
                f"Decorated function {node.name!r} is forbidden in safe mode",
                node.lineno,
                rule="FORBIDDEN_DECORATOR",
            )
        self._check_binding_name(node.name, node.lineno, allow_function_def=True)
        self.functions.add(_nfkc(node.name))
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
            + ([node.args.vararg] if node.args.vararg else [])
            + ([node.args.kwarg] if node.args.kwarg else [])
        )
        for arg in all_args:
            self._check_binding_name(arg.arg, getattr(arg, "lineno", node.lineno))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self._check_binding_name(node.name, node.lineno)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        lineno = node.lineno
        name = _nfkc(node.id)
        if _is_dunder(name):
            raise SandboxViolation(
                f"Dunder identifier {node.id!r} is forbidden in safe mode",
                lineno,
                rule="DUNDER_NAME",
            )
        if name in _FORBIDDEN_CALLABLES:
            raise SandboxViolation(
                f"Access to forbidden builtin {node.id!r} is not allowed in safe mode",
                lineno,
                rule="FORBIDDEN_BUILTIN",
            )
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._check_binding_name(name, lineno)
            return

        # Restrict type/hasattr and ALL higher-order callables strictly to direct validated call targets.
        if (
            name in _DIRECT_CALL_ONLY_BUILTINS or self._is_higher_order_name(name)
        ) and not self._is_direct_call_target(node):
            raise SandboxViolation(
                f"Callable {node.id!r} may only be invoked directly as '{name}(...)' in safe mode",
                lineno,
                rule="FIRST_CLASS_BUILTIN_ESCAPE",
            )

        # Module value escape defense (order-independent across the entire AST):
        # imported modules and from-imported Blender submodules may ONLY appear as attribute receivers.
        if (
            name in self._all_imported
            or (
                name in self._all_from_imported
                and any(
                    orig in _ALLOWED_BLENDER_SUBMODULES.get(mod, frozenset())
                    for mod, orig in self._all_from_import_targets.get(name, set())
                )
            )
        ) and not self._is_attr_receiver(node):
            raise SandboxViolation(
                f"Using imported module {node.id!r} as a standalone value is forbidden (prevents namespace laundering)",
                lineno,
                rule="MODULE_VALUE_ESCAPE",
            )

        # Prevent aliasing/escaping mutable imported stdlib classes, typing forms, or pure-Python functions.
        if name in self._all_from_imported:
            targets = self._all_from_import_targets.get(name, set())
            if any(
                orig in _MUTABLE_STDLIB_CLASSES.get(mod, frozenset())
                for mod, orig in targets
            ):
                allow_fromkeys = bool(targets) and all(
                    mod == "collections" and orig in _FROMKEYS_MUTABLE_STDLIB_CLASSES
                    for mod, orig in targets
                )
                if not self._is_allowed_mutable_stdlib_class_ref(
                    node, allow_fromkeys=allow_fromkeys
                ):
                    raise SandboxViolation(
                        f"Escaping mutable stdlib class {node.id!r} outside direct call / read-only inspection is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                    )
            if any(
                mod == "typing" and orig in _TYPING_ANNOTATION_ONLY_SYMBOLS
                for mod, orig in targets
            ) and not self._is_allowed_typing_annotation_ref(node):
                raise SandboxViolation(
                    f"Using typing form {node.id!r} outside type annotations / read-only inspection is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                )
            if any(
                orig in _MUTABLE_STDLIB_FUNCTIONS.get(mod, frozenset())
                for mod, orig in targets
            ) and not self._is_allowed_mutable_func_ref(node):
                raise SandboxViolation(
                    f"Escaping stdlib function {node.id!r} outside direct call / higher-order slot is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                )

        # Restrict plain `kind = type(x)` alias loads strictly to read-only inspection contexts.
        if name in self._type_alias_vars and not self._is_readonly_type_inspection(node):
            raise SandboxViolation(
                f"Using type alias {node.id!r} outside read-only inspection is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_TYPE_ESCAPE",
            )

        # Restrict plain `nodes = expr.nodes` alias loads strictly to safe non-escaping contexts.
        if name in self._nodes_alias_vars and not self._is_allowed_nodes_ref(
            node, allow_alias_assign=False
        ):
            raise SandboxViolation(
                f"Escaping node collection alias {node.id!r} outside safe direct operations is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_NODES_ESCAPE",
            )

        # Restrict plain `mods = expr.modifiers` alias loads strictly to safe non-escaping contexts.
        if name in self._modifiers_alias_vars and not self._is_allowed_modifiers_ref(
            node, allow_alias_assign=False
        ):
            raise SandboxViolation(
                f"Escaping modifier collection alias {node.id!r} outside safe direct operations is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIERS_ESCAPE",
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        lineno = node.lineno
        attr = _nfkc(node.attr)

        # 1. Block ALL dunder attributes unconditionally
        if _is_dunder(attr):
            raise SandboxViolation(
                f"Dunder attribute '.{node.attr}' is forbidden in safe mode",
                lineno,
                rule="DUNDER_ATTRIBUTE",
            )

        # 2. Block ALL private / leading-underscore attributes unconditionally on ANY receiver
        if attr.startswith("_"):
            raise SandboxViolation(
                f"Private attribute '.{node.attr}' is forbidden in safe mode",
                lineno,
                rule="PRIVATE_ATTRIBUTE",
            )

        # 3. Block interpreter / frame / generator escape attributes
        if attr in _FORBIDDEN_INTERPRETER_ATTRS:
            raise SandboxViolation(
                f"Interpreter introspection attribute '.{node.attr}' is forbidden in safe mode",
                lineno,
                rule="INTERPRETER_ATTR",
            )

        # 4. Block dangerous bare attributes on ANY receiver (prevents alias laundering)
        if attr in _FORBIDDEN_BARE_ATTRS:
            raise SandboxViolation(
                f"Attribute '.{node.attr}' is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_ATTRIBUTE",
            )

        # 5. Prevent .format and instance higher-order method extraction (.sort, .find)
        if attr == "format" and not self._is_direct_call_target(node):
            raise SandboxViolation(
                "'.format' may only be called directly on a static string literal in safe mode",
                lineno,
                rule="FORBIDDEN_FORMAT",
            )
        if attr in _INSTANCE_HIGHER_ORDER_ATTRS and not self._is_direct_call_target(node):
            raise SandboxViolation(
                f"'.{node.attr}' may only be called directly in safe mode",
                lineno,
                rule="FIRST_CLASS_BUILTIN_ESCAPE",
            )
        if attr == "foreach_set" and not self._is_direct_call_target(node):
            raise SandboxViolation(
                "'.foreach_set' may only be called directly in safe mode",
                lineno,
                rule="FIRST_CLASS_BUILTIN_ESCAPE",
            )
        if attr == "modifier_add" and not self._is_direct_call_target(node):
            raise SandboxViolation(
                "'.modifier_add' may only be called directly in safe mode",
                lineno,
                rule="FIRST_CLASS_BUILTIN_ESCAPE",
            )

        # 5b. Confine `.nodes` collections and enforce direct-call-only for `<nodes>.new(...)`
        if (
            attr == "nodes"
            and isinstance(node.ctx, ast.Load)
            and not self._is_allowed_nodes_ref(node, allow_alias_assign=True)
        ):
            raise SandboxViolation(
                "Escaping '.nodes' collection outside safe direct operations or a plain alias assignment is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_NODES_ESCAPE",
            )
        if (
            attr == "new"
            and self._is_nodes_expr(node.value)
            and not self._is_direct_call_target(node)
        ):
            raise SandboxViolation(
                "'.nodes.new' may only be called directly with a static node type literal in safe mode",
                lineno,
                rule="FORBIDDEN_NODES_ESCAPE",
            )

        # 5c. Confine `.modifiers` collections and enforce direct-call-only for `<modifiers>.new(...)`
        if (
            attr == "modifiers"
            and isinstance(node.ctx, ast.Load)
            and not self._is_allowed_modifiers_ref(node, allow_alias_assign=True)
        ):
            raise SandboxViolation(
                "Escaping '.modifiers' collection outside safe direct operations or a plain alias assignment is forbidden in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIERS_ESCAPE",
            )
        if (
            attr == "new"
            and self._is_modifiers_expr(node.value)
            and not self._is_direct_call_target(node)
        ):
            raise SandboxViolation(
                "'.modifiers.new' may only be called directly with a static modifier type literal in safe mode",
                lineno,
                rule="FORBIDDEN_MODIFIERS_ESCAPE",
            )

        # 6. Block assignment/deletion to dangerous attributes
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if attr in _FORBIDDEN_ASSIGN_ATTRS:
                raise SandboxViolation(
                    f"Modifying attribute '.{node.attr}' is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_ASSIGN_ATTR",
                )

        chain = _attr_chain(node)
        if chain is None:
            # Unrooted expression like [bpy][0].ops
            if attr in _MODULE_NAVIGATION:
                raise SandboxViolation(
                    f"Accessing navigation attribute '.{node.attr}' on a dynamic expression is forbidden",
                    lineno,
                    rule="UNROOTED_NAVIGATION",
                )
        else:
            root = chain[0]
            dotted = ".".join(chain)

            if isinstance(node.ctx, (ast.Store, ast.Del)):
                if root in self.functions:
                    raise SandboxViolation(
                        f"Mutating attribute on declared function {root!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_FUNCTION_MUTATION",
                    )
                if (
                    (root in self._all_imported and root != "bpy")
                    or root in self._all_from_imported
                ):
                    raise SandboxViolation(
                        f"Mutating attribute on imported symbol {dotted!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_IMPORT_MUTATION",
                    )

            # 7. Strict order-independent per-module allowlists for stdlib & Blender C modules,
            #    plus surgical stdlib re-export guard for bpy / from-imported roots
            if root in _ALLOWED_STDLIB_SYMBOLS and root in self._all_imported:
                if chain[1] not in _ALLOWED_STDLIB_SYMBOLS[root]:
                    raise SandboxViolation(
                        f"Accessing non-allowlisted stdlib symbol {dotted!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_STDLIB_SYMBOL",
                    )
                if len(chain) == 2:
                    sym = chain[1]
                    if sym in _HIGHER_ORDER_CALLABLES and not self._is_direct_call_target(node):
                        raise SandboxViolation(
                            f"Higher-order callable {dotted!r} may only be invoked directly as '{dotted}(...)' in safe mode",
                            lineno,
                            rule="FIRST_CLASS_BUILTIN_ESCAPE",
                        )
                    if sym in _MUTABLE_STDLIB_CLASSES.get(
                        root, frozenset()
                    ) and not self._is_allowed_mutable_stdlib_class_ref(
                        node,
                        allow_fromkeys=(
                            root == "collections"
                            and sym in _FROMKEYS_MUTABLE_STDLIB_CLASSES
                        ),
                    ):
                        raise SandboxViolation(
                            f"Escaping mutable stdlib class {dotted!r} outside direct call / read-only inspection is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                        )
                    if (
                        root == "typing"
                        and sym in _TYPING_ANNOTATION_ONLY_SYMBOLS
                        and not self._is_allowed_typing_annotation_ref(node)
                    ):
                        raise SandboxViolation(
                            f"Using typing form {dotted!r} outside type annotations / read-only inspection is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                        )
                    if sym in _MUTABLE_STDLIB_FUNCTIONS.get(
                        root, frozenset()
                    ) and not self._is_allowed_mutable_func_ref(node):
                        raise SandboxViolation(
                            f"Escaping stdlib function {dotted!r} outside direct call / higher-order slot is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                        )
                for seg in chain[2:]:
                    if seg in _BPY_FORBIDDEN_REEXPORT_ATTRS:
                        raise SandboxViolation(
                            f"Accessing re-exported stdlib module attribute {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="STDLIB_REEXPORT_ESCAPE",
                        )
            elif root in _ALLOWED_BLENDER_TOP_SYMBOLS and root in self._all_imported:
                if chain[1] not in _ALLOWED_BLENDER_TOP_SYMBOLS[root]:
                    raise SandboxViolation(
                        f"Accessing non-allowlisted attribute {dotted!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_ATTRIBUTE",
                    )
                if (
                    len(chain) == 2
                    and chain[1] in _ALLOWED_BLENDER_SUBMODULES.get(root, frozenset())
                    and not self._is_attr_receiver(node)
                ):
                    raise SandboxViolation(
                        f"Using submodule {dotted!r} as a standalone value is forbidden (prevents namespace laundering)",
                        lineno,
                        rule="NAMESPACE_LAUNDERING",
                    )
                for seg in chain[2:]:
                    if seg in _BPY_FORBIDDEN_REEXPORT_ATTRS:
                        raise SandboxViolation(
                            f"Accessing re-exported stdlib module attribute {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="STDLIB_REEXPORT_ESCAPE",
                        )
            elif root in self._all_imported or root in self._all_from_imported:
                for seg in chain[1:]:
                    if seg in _BPY_FORBIDDEN_REEXPORT_ATTRS:
                        raise SandboxViolation(
                            f"Accessing re-exported stdlib module attribute {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="STDLIB_REEXPORT_ESCAPE",
                        )

            # Namespace laundering check on imported module chains (order-independent)
            if (
                root in self._all_imported
                and attr in _MODULE_NAVIGATION
                and not self._is_attr_receiver(node)
            ):
                raise SandboxViolation(
                    f"Using namespace {dotted!r} as a standalone value is forbidden (prevents operator laundering)",
                    lineno,
                    rule="NAMESPACE_LAUNDERING",
                )

            # 8. Blender `bpy.*` deny-by-default allowlists & explicit blocklists
            if root == "bpy":
                if chain == ["bpy", "types"] and not self._is_attr_receiver(node):
                    raise SandboxViolation(
                        "Using 'bpy.types' as a standalone value is forbidden in safe mode",
                        lineno,
                        rule="NAMESPACE_LAUNDERING",
                    )
                if chain == ["bpy", "context"] and not self._is_attr_receiver(node):
                    raise SandboxViolation(
                        "Using 'bpy.context' as a standalone value is forbidden in safe mode",
                        lineno,
                        rule="NAMESPACE_LAUNDERING",
                    )
                if len(chain) >= 3 and chain[1] == "utils":
                    if chain[2] not in _ALLOWED_BPY_UTILS_ATTRS:
                        raise SandboxViolation(
                            f"Blender utility path {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_BPY_UTILS",
                        )
                    if chain == ["bpy", "utils", "units"] and not self._is_attr_receiver(node):
                        raise SandboxViolation(
                            "Using 'bpy.utils.units' as a standalone value is forbidden in safe mode",
                            lineno,
                            rule="NAMESPACE_LAUNDERING",
                        )
                    if (
                        len(chain) >= 4
                        and chain[2] == "units"
                        and chain[3] not in _ALLOWED_BPY_UTILS_UNITS_ATTRS
                    ):
                        raise SandboxViolation(
                            f"Blender utility path {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_BPY_UTILS",
                        )
                if len(chain) >= 3 and chain[1] == "path":
                    if chain[2] not in _ALLOWED_BPY_PATH_ATTRS:
                        raise SandboxViolation(
                            f"Blender path utility {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_BPY_PATH",
                        )
                if len(chain) == 3 and chain[1] == "ops" and not self._is_attr_receiver(node):
                    raise SandboxViolation(
                        f"Using Blender operator submodule {dotted!r} as a standalone value is forbidden (prevents operator laundering)",
                        lineno,
                        rule="NAMESPACE_LAUNDERING",
                    )
                if len(chain) >= 4 and chain[1] == "ops" and (
                    chain[3] == "preset_add" or chain[3].endswith("_preset_add")
                ):
                    raise SandboxViolation(
                        f"Unjailed Blender preset operator {dotted!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_BPY_IO",
                    )
                for prefix in _FORBIDDEN_BPY_OPS_PREFIXES:
                    if _matches_dotted_prefix(dotted, prefix):
                        raise SandboxViolation(
                            f"Blender operator namespace {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_BPY_OPS",
                        )
                for forbidden_path in _FORBIDDEN_BPY_PATHS:
                    if _matches_dotted_prefix(dotted, forbidden_path):
                        raise SandboxViolation(
                            f"Blender API path {dotted!r} is forbidden in safe mode",
                            lineno,
                            rule="FORBIDDEN_BPY_PATH",
                        )
                if isinstance(node.ctx, (ast.Store, ast.Del)) and (
                    len(chain) == 2
                    or any(
                        _matches_dotted_prefix(dotted, pfx)
                        for pfx in ("bpy.types", "bpy.utils", "bpy.path", "bpy.ops", "bpy.app")
                    )
                ):
                    raise SandboxViolation(
                        f"Mutating {dotted!r} is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_BPY_TYPES_MUTATION"
                        if _matches_dotted_prefix(dotted, "bpy.types")
                        else "FORBIDDEN_IMPORT_MUTATION",
                    )
                if (
                    len(chain) == 3
                    and chain[1] == "types"
                    and not self._is_allowed_bpy_type_ref(node)
                ):
                    raise SandboxViolation(
                        f"Escaping Blender RNA type {dotted!r} outside read-only inspection is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_BPY_TYPES_ESCAPE",
                    )
                if (
                    len(chain) == 3
                    and chain[1] in _MUTABLE_BPY_FUNCTIONS
                    and chain[2] in _MUTABLE_BPY_FUNCTIONS[chain[1]]
                    and not self._is_allowed_mutable_func_ref(node)
                ):
                    raise SandboxViolation(
                        f"Escaping Blender utility function {dotted!r} outside direct call / higher-order slot is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_STDLIB_CLASS_ESCAPE",
                    )

        self.generic_visit(node)

    def _wrapper_factory_kind(self, func: ast.expr) -> str | None:
        """Identify genuine functools wrapper factories (`partial`/`lru_cache`/`cache`/`cmp_to_key`)."""
        if isinstance(func, ast.Name):
            fname = _nfkc(func.id)
            if fname in self._all_from_imported:
                targets = self._all_from_import_targets.get(fname, set())
                if len(targets) == 1:
                    mod, orig = next(iter(targets))
                    if mod == "functools" and orig in _WRAPPER_FACTORIES:
                        return orig
            return None
        if isinstance(func, ast.Attribute):
            chain = _attr_chain(func)
            if (
                chain is not None
                and len(chain) == 2
                and chain[0] == "functools"
                and chain[0] in self._all_imported
                and chain[1] in _WRAPPER_FACTORIES
            ):
                return chain[1]
        return None

    def _validate_callable_arg(
        self,
        expr: ast.expr,
        lineno: int | None,
        *,
        allow_none: bool = False,
        depth: int = 0,
    ) -> None:
        """Enforce the exact call-target discipline of `visit_Call` on higher-order callable args."""
        if allow_none and isinstance(expr, ast.Constant) and expr.value is None:
            return
        if isinstance(expr, ast.Name):
            name = _nfkc(expr.id)
            if name in _FORBIDDEN_CALLABLES:
                raise SandboxViolation(
                    f"Passing forbidden builtin {expr.id!r} as a higher-order callable is not allowed in safe mode",
                    lineno,
                    rule="FORBIDDEN_CALL",
                )
            if name in self._all_imported:
                raise SandboxViolation(
                    f"Passing imported module {expr.id!r} as a higher-order callable is forbidden in safe mode",
                    lineno,
                    rule="MODULE_VALUE_ESCAPE",
                )
            if name in _DIRECT_CALL_ONLY_BUILTINS or self._is_higher_order_name(name):
                raise SandboxViolation(
                    f"Passing higher-order or direct-call-only target {expr.id!r} as a higher-order callable is forbidden in safe mode",
                    lineno,
                    rule="FIRST_CLASS_BUILTIN_ESCAPE",
                )
            if (
                name in self.functions
                or name in self._all_from_imported
                or name in (ALLOWED_BUILTINS - _DIRECT_CALL_ONLY_BUILTINS)
            ):
                return
            raise SandboxViolation(
                f"Passing dynamic or non-allowlisted target {expr.id!r} as a higher-order callable is forbidden in safe mode",
                lineno,
                rule="UNALLOWED_CALL_TARGET",
            )
        if isinstance(expr, ast.Attribute):
            attr = _nfkc(expr.attr)
            if attr in {"format", "format_map"}:
                raise SandboxViolation(
                    f"Passing '.{expr.attr}' as a higher-order callable is forbidden in safe mode",
                    lineno,
                    rule="FORBIDDEN_FORMAT",
                )
            if attr in _HIGHER_ORDER_CALLABLES:
                raise SandboxViolation(
                    f"Passing higher-order attribute '.{expr.attr}' as a higher-order callable is forbidden in safe mode",
                    lineno,
                    rule="FIRST_CLASS_BUILTIN_ESCAPE",
                )
            if attr in {"foreach_set", "modifier_add"} or (
                attr == "new"
                and (
                    self._is_nodes_expr(expr.value)
                    or self._is_modifiers_expr(expr.value)
                )
            ):
                raise SandboxViolation(
                    f"Passing '.{expr.attr}' as a higher-order callable is forbidden in safe mode",
                    lineno,
                    rule="FIRST_CLASS_BUILTIN_ESCAPE",
                )
            return
        if isinstance(expr, ast.Call):
            if depth >= 4:
                raise SandboxViolation(
                    "Nested higher-order callable wrapper depth exceeded in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            wrapper_kind = self._wrapper_factory_kind(expr.func)
            if wrapper_kind is not None:
                self._validate_wrapper_factory_call(
                    expr,
                    wrapper_kind,
                    lineno,
                    require_callable=True,
                    depth=depth + 1,
                )
                return
        raise SandboxViolation(
            f"Passing dynamic expression ({type(expr).__name__}) as a higher-order callable is forbidden in safe mode",
            lineno,
            rule="UNALLOWED_CALL_TARGET",
        )

    def _reject_double_star_kwargs(
        self, node: ast.Call, name: str, lineno: int | None
    ) -> None:
        if any(kw.arg is None for kw in node.keywords):
            raise SandboxViolation(
                f"Unpacking '**kwargs' into higher-order callable '{name}()' is forbidden in safe mode",
                lineno,
                rule="UNALLOWED_CALL_TARGET",
            )

    def _validate_wrapper_factory_call(
        self,
        node: ast.Call,
        kind: str,
        lineno: int | None,
        *,
        require_callable: bool,
        depth: int = 0,
    ) -> None:
        if kind == "partial":
            if not node.args:
                raise SandboxViolation(
                    "partial() requires an explicit statically validated callable target in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            self._validate_callable_arg(
                node.args[0], lineno, allow_none=False, depth=depth
            )
            return

        self._reject_double_star_kwargs(node, kind, lineno)
        if kind == "cmp_to_key":
            target: ast.expr | None = node.args[0] if node.args else None
            if target is None:
                for kw in node.keywords:
                    if kw.arg is not None and _nfkc(kw.arg) == "mycmp":
                        target = kw.value
                        break
            if target is None:
                raise SandboxViolation(
                    "cmp_to_key() requires an explicit statically validated callable target in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            self._validate_callable_arg(target, lineno, allow_none=False, depth=depth)
            return

        if kind == "cache":
            target = node.args[0] if node.args else None
            if target is None:
                for kw in node.keywords:
                    if kw.arg is not None and _nfkc(kw.arg) == "user_function":
                        target = kw.value
                        break
            if target is None:
                raise SandboxViolation(
                    "cache() requires an explicit statically validated callable target in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            self._validate_callable_arg(target, lineno, allow_none=False, depth=depth)
            return

        if kind == "lru_cache":
            validated_callable = False
            if node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Starred):
                    raise SandboxViolation(
                        "Starred argument unpacking into lru_cache() is forbidden in safe mode",
                        lineno,
                        rule="UNALLOWED_CALL_TARGET",
                    )
                if not _is_int_or_none_constant(arg0):
                    self._validate_callable_arg(
                        arg0, lineno, allow_none=False, depth=depth
                    )
                    validated_callable = True
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                kname = _nfkc(kw.arg)
                if kname == "user_function":
                    self._validate_callable_arg(
                        kw.value, lineno, allow_none=False, depth=depth
                    )
                    validated_callable = True
                elif kname == "maxsize" and not _is_int_or_none_constant(kw.value):
                    self._validate_callable_arg(
                        kw.value, lineno, allow_none=False, depth=depth
                    )
                    validated_callable = True
            if require_callable and not validated_callable:
                raise SandboxViolation(
                    "lru_cache() used as a higher-order callable must wrap an explicitly validated callable target",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )

    def _check_higher_order_call(
        self, node: ast.Call, name: str, lineno: int | None
    ) -> None:
        """Structurally validate callable arguments on higher-order functions & hooks."""
        if name in _WRAPPER_FACTORIES:
            self._validate_wrapper_factory_call(
                node, name, lineno, require_callable=False
            )
            return

        if name in {"map", "filter"}:
            self._reject_double_star_kwargs(node, name, lineno)
            if not node.args:
                raise SandboxViolation(
                    f"{name}() requires an explicit statically validated callable target in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            self._validate_callable_arg(
                node.args[0], lineno, allow_none=(name == "filter")
            )
            return

        if name in {"reduce", "starmap", "dropwhile", "takewhile", "filterfalse"}:
            self._reject_double_star_kwargs(node, name, lineno)
            kw_key = "function" if name in {"reduce", "starmap"} else "predicate"
            target: ast.expr | None = node.args[0] if node.args else None
            if target is None:
                for kw in node.keywords:
                    if kw.arg is not None and _nfkc(kw.arg) == kw_key:
                        target = kw.value
                        break
            if target is None:
                raise SandboxViolation(
                    f"{name}() requires an explicit statically validated callable target in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            self._validate_callable_arg(
                target, lineno, allow_none=(name == "filterfalse")
            )
            return

        if name == "defaultdict":
            if node.args:
                self._validate_callable_arg(node.args[0], lineno, allow_none=True)
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) == "default_factory":
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

        if name in {"accumulate", "groupby"}:
            self._reject_double_star_kwargs(node, name, lineno)
            if any(isinstance(a, ast.Starred) for a in node.args[:2]):
                raise SandboxViolation(
                    f"Starred argument unpacking into {name}() is forbidden in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            if len(node.args) >= 2:
                self._validate_callable_arg(node.args[1], lineno, allow_none=True)
            kw_key = "func" if name == "accumulate" else "key"
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) == kw_key:
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

        if name in {"sorted", "min", "max", "sort"}:
            self._reject_double_star_kwargs(node, name, lineno)
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) == "key":
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

        if name == "find":
            self._reject_double_star_kwargs(node, name, lineno)
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) == "filter":
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

        if name == "iter":
            self._reject_double_star_kwargs(node, name, lineno)
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise SandboxViolation(
                    "Starred argument unpacking into iter() is forbidden in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )
            if len(node.args) >= 2:
                self._validate_callable_arg(node.args[0], lineno, allow_none=False)
            return

        if name == "dumps":
            self._reject_double_star_kwargs(node, name, lineno)
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) in {"default", "cls"}:
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

        if name == "loads":
            self._reject_double_star_kwargs(node, name, lineno)
            for kw in node.keywords:
                if kw.arg is not None and _nfkc(kw.arg) in {
                    "object_hook",
                    "object_pairs_hook",
                    "parse_float",
                    "parse_int",
                    "parse_constant",
                    "cls",
                }:
                    self._validate_callable_arg(kw.value, lineno, allow_none=True)
            return

    def visit_Call(self, node: ast.Call) -> None:
        lineno = node.lineno
        func = node.func

        if isinstance(func, ast.Name):
            fname = _nfkc(func.id)
            if fname in _FORBIDDEN_CALLABLES:
                raise SandboxViolation(
                    f"Calling forbidden builtin '{func.id}()' is not allowed in safe mode",
                    lineno,
                    rule="FORBIDDEN_CALL",
                )
            if (
                fname not in self.functions
                and fname not in self._all_from_imported
                and fname not in ALLOWED_BUILTINS
            ):
                raise SandboxViolation(
                    f"Calling dynamic or non-allowlisted target '{func.id}()' is forbidden in safe mode",
                    lineno,
                    rule="UNALLOWED_CALL_TARGET",
                )

            if fname == "type":
                if (
                    len(node.args) != 1
                    or bool(node.keywords)
                    or any(isinstance(a, ast.Starred) for a in node.args)
                ):
                    raise SandboxViolation(
                        "Only 1-argument type(x) is allowed; 3-argument dynamic class creation is forbidden",
                        lineno,
                        rule="FORBIDDEN_TYPE_CALL",
                    )
                if not (
                    self._is_readonly_type_inspection(node)
                    or self._is_allowed_type_alias_assign(node)
                ):
                    raise SandboxViolation(
                        "1-argument type(x) is only permitted in read-only inspection contexts or a plain alias assignment in safe mode",
                        lineno,
                        rule="FORBIDDEN_TYPE_ESCAPE",
                    )

            ho_targets: set[str] = set()
            if fname in ALLOWED_BUILTINS and fname in _HIGHER_ORDER_CALLABLES:
                ho_targets.add(fname)
            if fname in self._all_from_imported:
                for mod, orig in self._all_from_import_targets.get(fname, set()):
                    if mod in _ALLOWED_STDLIB_SYMBOLS and orig in _HIGHER_ORDER_CALLABLES:
                        ho_targets.add(orig)
            for ho_name in ho_targets:
                self._check_higher_order_call(node, ho_name, lineno)

            if fname == "hasattr":
                if (
                    len(node.args) != 2
                    or bool(node.keywords)
                    or any(isinstance(a, ast.Starred) for a in node.args)
                    or not isinstance(node.args[1], ast.Constant)
                    or not isinstance(node.args[1].value, str)
                ):
                    raise SandboxViolation(
                        "hasattr() requires a static string literal attribute name in safe mode",
                        lineno,
                        rule="FORBIDDEN_HASATTR",
                    )
                target_attr = _nfkc(node.args[1].value)
                if (
                    _is_dunder(target_attr)
                    or target_attr.startswith("_")
                    or target_attr in _FORBIDDEN_INTERPRETER_ATTRS
                    or target_attr in _FORBIDDEN_BARE_ATTRS
                    or target_attr in _MODULE_NAVIGATION
                    or target_attr in _BPY_FORBIDDEN_REEXPORT_ATTRS
                ):
                    raise SandboxViolation(
                        f"hasattr(..., {node.args[1].value!r}) is forbidden in safe mode",
                        lineno,
                        rule="FORBIDDEN_HASATTR",
                    )

        elif isinstance(func, ast.Attribute):
            func_attr = _nfkc(func.attr)
            if func_attr == "new" and self._is_nodes_expr(func.value):
                self._validate_nodes_new_call(node, lineno)
            elif func_attr == "modifier_add" or (
                func_attr == "new" and self._is_modifiers_expr(func.value)
            ):
                self._validate_modifier_creation_call(node, func_attr, lineno)
            if func_attr == "foreach_set":
                self._validate_foreach_set_call(node, lineno)
            if func_attr in _HIGHER_ORDER_CALLABLES:
                self._check_higher_order_call(node, func_attr, lineno)
            if func_attr == "format_map":
                raise SandboxViolation(
                    "'.format_map()' is forbidden in safe mode (format-string attribute traversal)",
                    lineno,
                    rule="FORBIDDEN_FORMAT",
                )
            if func_attr == "format":
                if not isinstance(func.value, ast.Constant) or not isinstance(func.value.value, str):
                    raise SandboxViolation(
                        "'.format()' is only permitted on static string literals in safe mode",
                        lineno,
                        rule="FORBIDDEN_FORMAT",
                    )
                _validate_format_string(func.value.value, lineno)
        else:
            raise SandboxViolation(
                f"Computed call target ({type(func).__name__}) is forbidden in safe mode",
                lineno,
                rule="COMPUTED_CALL",
            )

        self.generic_visit(node)


def validate_code(code: str) -> None:
    """Validate Python source against deny-by-default AST safe-mode rules.

    Raises `SandboxViolation` (with 1-based `line` and diagnostic `message`)
    if any unsafe construct is found.
    """
    if not isinstance(code, str):
        raise SandboxViolation("Code must be a string", 1, rule="INVALID_TYPE")
    if "\x00" in code:
        raise SandboxViolation("Code contains forbidden NUL byte", 1, rule="NULL_BYTE")
    encoded_len = len(code.encode("utf-8"))
    if encoded_len > MAX_CODE_BYTES:
        raise SandboxViolation(
            f"Code size ({encoded_len} bytes) exceeds limit ({MAX_CODE_BYTES} bytes)",
            1,
            rule="CODE_TOO_LARGE",
        )

    try:
        tree = ast.parse(code, filename="<execute_blender_code>", mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(
            f"syntax error: {exc.msg}",
            exc.lineno or 1,
            rule="SYNTAX_ERROR",
        ) from exc
    except (ValueError, MemoryError, RecursionError) as exc:
        raise SandboxViolation(
            f"AST parse error: {exc}",
            1,
            rule="PARSE_ERROR",
        ) from exc

    parents = _index_tree_and_check_limits(tree)
    declared_functions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    all_imported: set[str] = set()
    all_from_imported: set[str] = set()
    all_from_import_targets: dict[str, set[tuple[str, str]]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname is None:
                    root = _nfkc(alias.name).split(".")[0]
                    if root in ALLOWED_MODULES:
                        all_imported.add(root)
                else:
                    all_imported.add(_nfkc(alias.asname))
        elif isinstance(node, ast.ImportFrom):
            if not node.level:
                mod_name = _nfkc(node.module or "")
                root = mod_name.split(".")[0] if mod_name else ""
                if root in ALLOWED_MODULES and root != "bpy":
                    for alias in node.names:
                        if alias.name != "*":
                            orig = _nfkc(alias.name)
                            bound = _nfkc(alias.asname or alias.name)
                            all_from_imported.add(bound)
                            all_from_import_targets.setdefault(bound, set()).add(
                                (mod_name, orig)
                            )
    (
        type_alias_vars,
        nodes_alias_vars,
        modifiers_alias_vars,
        all_bound_names,
    ) = _collect_aliases_and_bindings(tree)
    validator = _SafeModeValidator(
        parents,
        declared_functions,
        all_imported,
        all_from_imported,
        all_from_import_targets,
        type_alias_vars,
        nodes_alias_vars,
        modifiers_alias_vars,
        all_bound_names,
    )
    validator.visit(tree)


def is_safe(code: str) -> tuple[bool, str]:
    """Return `(True, '')` if safe, else `(False, diagnostic_reason)`."""
    try:
        validate_code(code)
        return True, ""
    except SandboxViolation as exc:
        return False, str(exc)
