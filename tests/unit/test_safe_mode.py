"""Unit tests for deny-by-default AST safe_mode validator (`mcp_server/safe_mode.py`)."""

from __future__ import annotations

import importlib

import pytest

from mcp_server.safe_mode import (
    _ALLOWED_STDLIB_SYMBOLS,
    SandboxViolation,
    is_safe,
    safe_mode_enabled,
    validate_code,
)


class TestSafeModeAllowed:
    def test_benign_blender_scripts_pass(self) -> None:
        code = """
import bpy
import bmesh
import math
import mathutils
import json
import random
import colorsys
from mathutils import Vector, Euler
from math import sin, cos, pi
from collections import defaultdict

def create_ring(count, radius):
    points = []
    for i in range(count):
        angle = 2.0 * pi * i / count
        v = Vector((radius * cos(angle), radius * sin(angle), 0.1))
        points.append((round(v.x, 4), round(v.y, 4), v.z))
    return points

pts = create_ring(8, 0.25)
label = "station_{:02d}".format(1)
ok_attr = hasattr(bpy.context.scene, "name")
kind = type(pts)
result = {
    "label": label,
    "count": len(pts),
    "ok_attr": ok_attr,
    "kind": str(kind),
    "objects": [o.name for o in bpy.data.objects],
}
"""
        validate_code(code)
        ok, msg = is_safe(code)
        assert ok is True
        assert msg == ""

    def test_safe_mesh_ops_and_material_nodes_pass(self) -> None:
        code = """
import bpy
bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.5))
obj = bpy.context.active_object
obj.name = "SafeCube"
mat = bpy.data.materials.new(name="SafeMat")
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf is not None:
    bsdf.inputs["Base Color"].default_value = (0.1, 0.4, 1.0, 1.0)
result = {"name": obj.name}
"""
        validate_code(code)

    def test_blender_52_in_memory_workflows_and_safe_formats_pass(self) -> None:
        code = """
import bpy
import bmesh
import mathutils
from collections import Counter
from functools import reduce
from itertools import product

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Punchy"

mesh = bpy.data.meshes.new("SafeMesh")
obj = bpy.data.objects.new("SafeObj", mesh)
col = bpy.data.collections.new("SafeCol")
col.objects.link(obj)
scene.collection.children.link(col)
mat = bpy.data.materials.new("SafeMat2")
img = bpy.data.images.new("SafeTex", 64, 64)

bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.1, radius2=0.05, depth=0.3)
bm.to_mesh(mesh)
bm.free()

tree = bpy.data.node_groups.new("SafeComp", "CompositorNodeTree")
scene.compositing_node_group = tree
tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
glare = tree.nodes.new(type="CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"

def add_pair(a, b):
    return a + b

pairs = list(product([1, 2], [3, 4]))
total = reduce(add_pair, [a * b for a, b in pairs])
counts = Counter(["Ar", "Ne", "Ar"])
label = "station_{:02d}_{:.3f}".format(4, 3.14159)
label2 = "{0:.3f}".format(2.71828)
result = {
    "label": label,
    "label2": label2,
    "total": total,
    "ar": counts["Ar"],
    "img": img.name,
    "glare_type": str(bpy.types.CompositorNodeGlare),
}
"""
        validate_code(code)

    def test_iter3_restored_benign_python_and_blender_52_workflows(self) -> None:
        # 1. All 5 regressed benign cases from Iteration 2
        restored_snippets = [
            "import random\nval = random.random()",
            "from random import random\nval = random()",
            "import bpy\nbpy.data.scenes['Scene'].render.engine = 'CYCLES'",
            "import bpy\nr = bpy.context.scene.render\nr.resolution_x = 640",
            "import bpy\nmat = bpy.data.materials['M']\nimg = mat.node_tree.nodes['Image Texture'].image",
            # 2. Safe stdlib usage across every allowed module + mathutils.noise.random()
            "import random\nval = random.Random(42).random()",
            "from random import random as rng_f\nval = rng_f()",
            "import json\ndata = json.loads(json.dumps({'k': [1, 2]}))",
            "import colorsys\nrgb = colorsys.hsv_to_rgb(0.6, 0.8, 1.0)",
            "import itertools\nflat = list(itertools.chain.from_iterable([[1, 2], [3]]))",
            "import functools\nfrom functools import partial, lru_cache, cache\n"
            "def mul(a, b):\n    return a * b\n"
            "x = functools.reduce(mul, [1, 2, 3])\n"
            "ys = list(map(partial(mul, 2), [1, 2, 3]))\n"
            "c1 = lru_cache(mul)\n"
            "c2 = cache(mul)\n",
            "from collections import Counter, OrderedDict, defaultdict, deque, ChainMap\n"
            "c = Counter(['a', 'b', 'a'])\n"
            "d = defaultdict(list)\n"
            "q = deque([1, 2])\n"
            "m = ChainMap({'x': 1}, OrderedDict([('y', 2)]))\n",
            "from typing import Any, Dict, List, Optional, Tuple, Union, cast\n"
            "def f(items: List[Optional[Union[int, float]]]) -> Tuple[int, Dict[str, Any]]:\n"
            "    return len(items), cast(Dict[str, Any], {'n': len(items)})\n",
            "import mathutils\nv = mathutils.noise.random()",
            # 3. Safe bpy.utils, bpy.path, bpy.app, hasattr, and datablock.copy()
            "import bpy\n"
            "m_val = bpy.utils.units.to_value('METRIC', 'LENGTH', '10cm')\n"
            "td = bpy.utils.time_from_frame(24)\n"
            "tc = bpy.utils.smpte_from_frame(48)\n"
            "nm = bpy.utils.flip_name('Bone.L')\n"
            "esc = bpy.utils.escape_identifier('Argon')\n"
            "clean = bpy.path.clean_name('Neon (CH4)')\n"
            "ver = bpy.app.version\n"
            "has_r = hasattr(bpy.context.scene, 'render')\n"
            "obj = bpy.data.objects[0]\n"
            "dup = obj.copy()\n",
        ]
        for snippet in restored_snippets:
            validate_code(snippet)

        # 4. Realistic M2/M3 procedural Blender 5.2 scene, material, compositor & animation script
        realistic_script = """
import bpy
import bmesh
import colorsys
import math
import mathutils
import random
from mathutils import Vector

random.seed(42)
scene = bpy.data.scenes["Scene"]
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Punchy"

r = bpy.context.scene.render
r.resolution_x = 1280
r.resolution_y = 720
r.fps = 24
has_render = hasattr(scene, "render")

mesh = bpy.data.meshes.new("ArgonTubeMesh")
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=0.015, radius2=0.015, depth=0.22)
bm.to_mesh(mesh)
bm.free()

obj = bpy.data.objects.new("Argon_Tube_Glass", mesh)
bpy.context.scene.collection.objects.link(obj)
obj.location = Vector((-0.54, 0.0, 0.14 + 0.001 * random.random()))
obj.keyframe_insert(data_path="location", frame=1)

mat = bpy.data.materials.new("ArgonPlasma")
mat.use_nodes = True
nodes = mat.node_tree.nodes
bsdf = nodes.get("Principled BSDF")
hue = 0.68 + 0.01 * mathutils.noise.random()
rgb = colorsys.hsv_to_rgb(hue, 0.72, 1.0)
if bsdf is not None:
    bsdf.inputs["Emission Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf.inputs["Emission Strength"].default_value = 18.0
tex_node = nodes.new(type="ShaderNodeTexImage")
tex_node.name = "Image Texture"
tex_node.image = bpy.data.images.new(bpy.path.clean_name("ArgonStriations"), 64, 64)
loaded_img = mat.node_tree.nodes["Image Texture"].image
obj.data.materials.append(mat)
clone = obj.copy()

comp = bpy.data.node_groups.new("LabCompositor", "CompositorNodeTree")
scene.compositing_node_group = comp
comp.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
glare = comp.nodes.new(type="CompositorNodeGlare")
glare.inputs["Type"].default_value = "Fog Glow"

result = {
    "has_render": has_render,
    "img": loaded_img.name,
    "clone": clone.name,
    "tc": bpy.utils.smpte_from_frame(24),
    "len_m": bpy.utils.units.to_value("METRIC", "LENGTH", "36cm"),
    "cos0": math.cos(0.0),
}
"""
        validate_code(realistic_script)


class TestSafeModeBlockedImports:
    @pytest.mark.parametrize(
        "code,expected_substr",
        [
            ("import os", "os"),
            ("import subprocess", "subprocess"),
            ("import socket", "socket"),
            ("import shutil", "shutil"),
            ("import pathlib", "pathlib"),
            ("import ctypes", "ctypes"),
            ("import importlib", "importlib"),
            ("import sys", "sys"),
            ("import urllib.request", "urllib"),
            ("import http.client", "http"),
            ("import builtins", "builtins"),
            ("import pickle", "pickle"),
            ("import tempfile", "tempfile"),
            ("import io", "io"),
            ("import codecs", "codecs"),
            ("import operator", "operator"),
            ("import inspect", "inspect"),
            ("from os import system as s", "os"),
            ("import subprocess as sp", "alias"),
            ("import bpy as b", "alias"),
            ("from bpy import ops", "from bpy"),
            ("from bpy.ops import wm", "from bpy"),
            ("from math import *", "Wildcard"),
            ("from . import foo", "Relative"),
            ("import json.codecs", "json.codecs"),
            ("import bpy.utils.previews", "bpy.utils.previews"),
            ("from random import SystemRandom", "SystemRandom"),
            ("from typing import sys", "typing.sys"),
            ("def f():\n    import os\n", "os"),
        ],
    )
    def test_blocked_imports(self, code: str, expected_substr: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1
        assert expected_substr.lower() in str(exc_info.value).lower()


class TestSafeModeStdlibReexportEscapes:
    @pytest.mark.parametrize(
        "code",
        [
            "import random\nrandom._os.system('id')",
            "import collections\ncollections._sys.exit(0)",
            "import typing\ntyping.sys.modules",
            "import typing\ntyping.operator.attrgetter('__class__')",
            "import dataclasses\ndataclasses.sys.exit(0)",
            "import dataclasses\ndataclasses.inspect.currentframe()",
            "import dataclasses\ndataclasses._thread",
            "import json\njson.codecs.open('/etc/passwd')",
        ],
    )
    def test_python312_stdlib_reexport_escapes_blocked(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1


class TestSafeModeBuiltinsAndDunders:
    @pytest.mark.parametrize(
        "code",
        [
            "eval('1+1')",
            "exec('x=1')",
            "compile('x=1', '', 'exec')",
            "__import__('os')",
            "open('/etc/passwd')",
            "getattr(bpy, 'ops')",
            "setattr(bpy, 'x', 1)",
            "delattr(bpy, 'x')",
            "globals()",
            "locals()",
            "vars()",
            "dir(bpy)",
            "breakpoint()",
            "input('prompt')",
            "memoryview(b'abc')",
            "exit(0)",
            "quit()",
            "type('Evil', (), {})",
            "hasattr(bpy, '__class__')",
            "k = 'name'\nhasattr(bpy, k)",
            "().__class__.__bases__[0].__subclasses__()",
            "def f():\n    return 1\nx = f.__globals__",
            "def f():\n    return 1\nx = f.__code__",
            "x = ().__dict__",
            "x = int.__mro__",
            "x = __builtins__",
            "x = f'{().__class__}'",
            "'{0.__class__.__mro__}'.format(1)",
            "'{0[__builtins__]}'.format({})",
            "'hello'.format_map({})",
            "fmt = '{0}'\nfmt.format(1)",
            "x = (1).__class__",
            "fn = [len][0]\nfn([1])",
            "[len][0]([1])",
            "eval = 1",
            "len = 1",
        ],
    )
    def test_blocked_builtins_and_dunders(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1


class TestSafeModeBlenderBlocklistAndLaundering:
    @pytest.mark.parametrize(
        "code",
        [
            "import bpy\nbpy.ops.script.python_file_run(filepath='/tmp/pwn.py')",
            "import bpy\nbpy.ops.script.execute_preset()",
            "import bpy\nbpy.ops.text.run_script()",
            "import bpy\nbpy.ops.preferences.addon_install(filepath='/tmp/a.zip')",
            "import bpy\nbpy.ops.extensions.repo_sync()",
            "import bpy\nbpy.ops.console.execute()",
            "import bpy\nbpy.ops.wm.append(filepath='/tmp/a.blend')",
            "import bpy\nbpy.ops.wm.link(filepath='/tmp/a.blend')",
            "import bpy\nbpy.ops.wm.open_mainfile(filepath='/tmp/a.blend')",
            "import bpy\nbpy.ops.wm.quit_blender()",
            "import bpy\nbpy.ops.wm.read_factory_settings()",
            "import bpy\nbpy.ops.wm.read_factory_userpref()",
            "import bpy\nbpy.ops.wm.read_userpref()",
            "import bpy\nbpy.ops.wm.save_userpref()",
            "import bpy\nbpy.ops.wm.url_open(url='http://evil')",
            "import bpy\nbpy.data.libraries.load('/tmp/a.blend')",
            "import bpy\nbpy.data.texts.new('pwn')",
            "import bpy\nbpy.app.driver_namespace['x'] = 1",
            "import bpy\nbpy.app.handlers.frame_change_pre.append(1)",
            "import bpy\nbpy.app.timers.register(1)",
            "import bpy\nbpy.utils.execfile('/tmp/x.py')",
            "import bpy\nbpy.types.Object.injected = 1",
            # Namespace laundering vectors
            "import bpy\nx = bpy",
            "import bpy\no = bpy.ops",
            "import bpy\nw = bpy.ops.wm",
            "import bpy\nprint(bpy.ops)",
            "import bpy\nd = bpy.data\nd.libraries",
            "import bpy\nobj = bpy.data.objects[0]\nobj.driver_add('location')",
            "drv = {}\ndrv.expression = '1+1'",
            "prefs = {}\nprefs.use_scripts_auto_execute = True",
            # Disallowed syntax constructs
            "f = lambda x: x + 1",
            "class Evil:\n    pass",
            "global x\nx = 1",
            "async def f():\n    return 1",
            "def g():\n    yield 1",
            "if (x := 1):\n    pass",
            "def dec(f):\n    return f\n@dec\ndef f():\n    return 1",
        ],
    )
    def test_blocked_bpy_paths_and_laundering(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1


class TestSafeModeDiagnosticsAndEnv:
    def test_multiline_exact_line_number(self) -> None:
        code = "x = 1\ny = 2\nz = x + y\nimport os\nresult = {'z': z}\n"
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line == 4
        assert "os" in exc_info.value.message
        assert exc_info.value.to_dict()["error_code"] == "SANDBOX_VIOLATION"

    def test_syntax_error_reports_line(self) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code("x = 1\ndef broken(:\n    pass\n")
        assert exc_info.value.line == 2
        assert exc_info.value.rule == "SYNTAX_ERROR"

    def test_nul_byte_rejected(self) -> None:
        with pytest.raises(SandboxViolation):
            validate_code("x = 1\x00")

    def test_safe_mode_enabled_env_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BLENDER_MCP_SAFE_MODE", raising=False)
        assert safe_mode_enabled() is True

        for val in ("0", "false", "FALSE", "no", "off"):
            monkeypatch.setenv("BLENDER_MCP_SAFE_MODE", val)
            assert safe_mode_enabled() is False

        for val in ("1", "true", "yes", ""):
            monkeypatch.setenv("BLENDER_MCP_SAFE_MODE", val)
            assert safe_mode_enabled() is True


class TestSafeModeIter2SecurityRegressions:
    """Regressions for V-01..V-05, Rev1#1, Rev2#3/#4, Chal2#2, and Auditor §6."""

    @pytest.mark.parametrize(
        "code",
        [
            # V-01: typing.collections / dataclasses / json re-exports & private attrs
            'from typing import collections as c\nos_mod = c._sys.modules["os"]',
            'from typing import collections\ncollections._sys.modules["os"]',
            'import typing\nc = typing.collections\nc._sys.modules["os"]',
            "from typing import functools",
            "from dataclasses import copy\ncopy.types",
            "from dataclasses import itertools",
            'from dataclasses import make_dataclass\nC = make_dataclass("Evil", [("x", int)])',
            'import dataclasses\ndataclasses.make_dataclass("Evil", [("x", int)])',
            "from json import scanner\nscanner.re",
            "from json import decoder",
            "from json import encoder",
            'from collections import namedtuple\nT = namedtuple("T", "x")',
            'import collections\ncollections.namedtuple("T", "x")',
            # Unconditional leading-underscore attr block on any receiver
            "x = {}\ny = x._sys",
            "x = {}\ny = x._os",
            "x = {}\ny = x._thread",
            "x = {}\ny = x._op_create_function",
            "x = {}\ny = x._bpy",
            "x = {}\ny = x._addon_utils",
            "x = {}\ny = x.\uff3fos",
            # Defense-in-depth bare attrs & interpreter attrs
            'x = {}\nx.modules["os"]',
            'x = {}\nx.popen("id")',
            'x = {}\nx.system("id")',
            "g = (i for i in [1])\nx = g.gi_yieldfrom",
            "c = {}\nx = c.cr_await",
            "a = {}\nx = a.ag_await",
            # V-02: bpy.path._os and bpy stdlib re-exports
            'import bpy\np = bpy.path\np._os.popen("id")',
            "import bpy\nbpy.path.os",
            "import bpy\nbpy.utils.sys",
            "import bpy\nbpy.ops.sys",
            # Rev2#3 / Chal2#2: BaseException / SystemExit / KeyboardInterrupt
            "raise SystemExit",
            "raise SystemExit(0)",
            "raise KeyboardInterrupt",
            "raise BaseException",
            "raise GeneratorExit",
            'raise BaseExceptionGroup("g", [])',
            "try:\n    pass\nexcept BaseException:\n    pass",
            "SystemExit = 1",
            # V-04 / Rev1#1 / Rev2#4: type/hasattr first-class & def/import rebinding
            'list(map(type, ["Evil"], [()], [{}]))',
            'list(map(hasattr, [1], ["__class__"]))',
            "t = type",
            "h = hasattr",
            'import functools\nfunctools.partial(type, "Evil")',
            'def f():\n    pass\nf = type\nf("Evil", (), {})',
            "def f():\n    pass\nf = [len][0]\nf([1])",
            'def h():\n    pass\nh = hasattr\nh(1, "__class__")',
            "def f():\n    pass\ndel f",
            "def f():\n    pass\ndef g(f):\n    return f([1])",
            "from math import sin\nsin = [len][0]",
            "from math import sin\ndel sin",
            # V-03 / Auditor §6: str.format non-dunder & nested format_spec traversal + NFKC
            'g = (x for x in [1, 2])\n"{0.gi_frame.f_globals}".format(g)',
            'g = (x for x in [1, 2])\n"{0.gi_frame.f_builtins}".format(g)',
            'g = (x for x in [1, 2])\n"{0:{1.gi_frame.f_globals}}".format(1, g)',
            'x = 1\n"{0._os}".format(x)',
            'g = (x for x in [1, 2])\n"{0.gi_frame.f_locals!r}".format(g)',
            'g = (x for x in [1, 2])\n"{0.gi_frame.f_globals}".\uff46\uff4f\uff52\uff4d\uff41\uff54(g)',
            'g = (x for x in [1, 2])\nfm = "{0.gi_frame}".format\nlist(map(fm, [g]))',
            '"{0}".\uff46\uff4f\uff52\uff4d\uff41\uff54\uff3f\uff4d\uff41\uff50({})',
            # V-05: Unjailed bpy filesystem I/O & namespace laundering
            "import bpy\nbpy.ops.wm.read_homefile(use_empty=True)",
            'import bpy\nbpy.ops.wm.save_as_mainfile(filepath="/tmp/escape.blend")',
            "import bpy\nbpy.ops.wm.save_mainfile()",
            'import bpy\nbpy.ops.export_scene.gltf(filepath="/tmp/escape.glb")',
            'import bpy\nbpy.ops.import_scene.fbx(filepath="/tmp/a.fbx")',
            'import bpy\nbpy.ops.wm.obj_export(filepath="/tmp/escape.obj")',
            'import bpy\nbpy.ops.wm.stl_export(filepath="/tmp/escape.stl")',
            'import bpy\nbpy.ops.wm.ply_export(filepath="/tmp/escape.ply")',
            'import bpy\nbpy.ops.wm.usd_export(filepath="/tmp/escape.usd")',
            'import bpy\nbpy.ops.wm.alembic_export(filepath="/tmp/escape.abc")',
            'import bpy\nbpy.ops.wm.obj_import(filepath="/tmp/a.obj")',
            'import bpy\nbpy.data.images.load("/etc/passwd")',
            'import bpy\nbpy.data.texts.load("/etc/passwd")',
            'import bpy\nbpy.ops.text.open(filepath="/etc/passwd")',
            'import bpy\nbpy.ops.image.open(filepath="/etc/passwd")',
            "import bpy\nbpy.ops.image.save()",
            'import bpy\nbpy.ops.image.save_as(filepath="/tmp/escape.png")',
            "import bpy\nbpy.ops.render.render(write_still=True)",
            "import bpy\nbpy.ops.render.opengl()",
            'import bpy\nimg = bpy.data.images.new("E", 4, 4)\nimg.filepath = "/tmp/e.png"\nimg.save()',
            "import bpy\np = bpy.path",
            "import bpy\nu = bpy.utils",
            "import bpy\na = bpy.app",
            "import bpy\nr = bpy.ops.render\nr.play_rendered_anim()",
            "import bpy\nm = bpy.ops.mesh",
            "import bpy\nc = bpy.context\np = c.preferences",
            "import bpy\nbpy.context.preferences.filepaths",
        ],
    )
    def test_iter2_exploit_vectors_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_raise_system_exit_reports_exact_line_number(self) -> None:
        code = "x = 1\ny = 2\nraise SystemExit\n"
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line == 3
        assert "SystemExit" in exc_info.value.message


class TestSafeModeIter3AllowlistHardening:
    """Strict per-module stdlib/bpy.utils/bpy.path allowlist & Blender 5.2.5 hardening."""

    @pytest.mark.parametrize(
        "code",
        [
            # 1. Stdlib RCE & dynamic class creation (from-import, attribute, aliased, NFKC)
            (
                'from typing import get_type_hints\n'
                'def f(x: "__import__(\'os\').name"):\n'
                '    pass\n'
                'get_type_hints(f)\n'
            ),
            "import typing\ndef f(x: 'int'): pass\ntyping.get_type_hints(f)",
            "from typing import get_type_hints as gth\ngth(object)",
            "from typing import \uff47\uff45\uff54\uff3f\uff54\uff59\uff50\uff45\uff3f\uff48\uff49\uff4e\uff54\uff53",
            (
                'from functools import singledispatch\n'
                'def base(x): return x\n'
                'def impl(x: "__import__(\'os\').name"): return x\n'
                'sd = singledispatch(base)\n'
                'sd.register(impl)\n'
            ),
            "import functools\ndef base(x): return x\nfunctools.singledispatch(base)",
            "from functools import singledispatchmethod",
            "import functools\nfunctools.singledispatchmethod",
            "from typing import ForwardRef\nForwardRef('1+1')",
            "import typing\ntyping.ForwardRef('1+1')",
            "from typing import ABCMeta\nABCMeta('Evil', (), {})",
            "import typing\ntyping.ABCMeta('Evil', (), {})",
            "from typing import NamedTuple",
            "from typing import NamedTupleMeta",
            "from typing import TypedDict",
            "from typing import NewType",
            "from typing import TypeAliasType",
            "from typing import GenericAlias",
            "from typing import MethodDescriptorType",
            "from typing import MethodWrapperType",
            "from typing import WrapperDescriptorType",
            "import typing\ntyping.TypedDict('E', {'x': int})",
            "from functools import wraps",
            "from functools import update_wrapper",
            "from functools import cached_property",
            "from functools import total_ordering",
            "from functools import RLock",
            "import functools\nfunctools.wraps",
            "import dataclasses",
            "from dataclasses import dataclass",
            "from dataclasses import FunctionType",
            "import collections.abc",
            "from collections import abc",
            "from collections.abc import Mapping",
            "import random\nrandom.main()",
            "from random import main",
            "import json\njson.load(None)",
            "import json\njson.dump({}, None)",
            "from json import load",
            "from json import dump",
            "import json.decoder",
            "from json.decoder import JSONDecoder",
            # 2. Deny-by-default bpy.utils & bpy.path
            'import bpy\nbpy.utils.keyconfig_set("/tmp/evil.py")',
            "import bpy\nbpy.utils.keyconfig_init()",
            "import bpy\nbpy.utils.load_scripts_extensions(reload_scripts=True)",
            'import bpy\nbpy.utils.register_submodule_factory("os", ["path"])',
            'import bpy\ndef h(a): return 0\nbpy.utils.register_cli_command("pwn", h)',
            'import bpy\nbpy.utils.unregister_cli_command(None)',
            'import bpy\nbpy.utils.register_preset_path("/tmp")',
            "import bpy\nbpy.utils.register_tool(None)",
            "import bpy\nbpy.utils.expose_bundled_modules()",
            "import bpy\nbpy.utils.manual_language_code()",
            'import bpy\nbpy.utils.extension_path_user("x", create=True)',
            "import bpy\nu = bpy.utils",
            "import bpy\nu = bpy.utils.units",
            "import bpy.utils",
            "import bpy.utils as u",
            "from bpy.utils import keyconfig_set",
            "from bpy.utils import units",
            'import bpy\nbpy.path.module_names("/tmp")',
            'import bpy\nbpy.path.resolve_ncase("/etc/passwd")',
            'import bpy\nbpy.path.abspath("//file.blend")',
            'import bpy\nbpy.path.relpath("/tmp/file.blend")',
            'import bpy\nbpy.path.reduce_dirs(["/tmp"])',
            'import bpy\nbpy.path.is_autoexec("/tmp/a.blend")',
            "import bpy.path",
            "from bpy.path import module_names",
            # 3. Blender 5.2.5 bpy.ops / bpy.app / bpy.data / bpy.msgbus / bpy.types
            "import bpy\nbpy.ops.wm.save_auto_save()",
            "import bpy\nbpy.ops.wm.revert_mainfile(use_scripts=True)",
            "import bpy\nbpy.ops.wm.recover_last_session(use_scripts=True)",
            'import bpy\nbpy.ops.wm.recover_auto_save(filepath="/tmp/a.blend")',
            'import bpy\nbpy.ops.wm.drop_import_file(filepath="/tmp/a.blend")',
            'import bpy\nbpy.ops.wm.grease_pencil_export_pdf(filepath="/tmp/a.pdf")',
            'import bpy\nbpy.ops.wm.grease_pencil_export_svg(filepath="/tmp/a.svg")',
            'import bpy\nbpy.ops.wm.grease_pencil_import_svg(filepath="/tmp/a.svg")',
            "import bpy\nbpy.ops.wm.collection_export_all()",
            "import bpy\nbpy.ops.wm.url_open_preset()",
            'import bpy\nbpy.ops.wm.doc_view(doc_id="x")',
            "import bpy\nbpy.ops.wm.doc_view_manual()",
            "import bpy\nbpy.ops.wm.doc_view_manual_ui_context()",
            'import bpy\nbpy.ops.wm.interface_theme_preset_save(name="x")',
            "import bpy\nbpy.ops.wm.id_linked_relocate()",
            "import bpy\nbpy.ops.wm.read_history()",
            'import bpy\nbpy.ops.wm.sysinfo(filepath="/tmp/sys.txt")',
            'import bpy\nbpy.ops.wm.fbx_import(filepath="/tmp/a.fbx")',
            'import bpy\nbpy.ops.import_curve.svg(filepath="/tmp/a.svg")',
            'import bpy\nbpy.ops.clip.open(filepath="/etc/passwd")',
            "import bpy\nbpy.ops.asset.asset_download()",
            "import bpy\nbpy.ops.asset.assets_download()",
            "import bpy\nbpy.ops.asset.catalogs_save()",
            "import bpy\nbpy.ops.asset.open_containing_blend_file()",
            'import bpy\nbpy.ops.image.open_images(filepath="/etc/passwd")',
            "import bpy\nbpy.ops.image.save_sequence()",
            'import bpy\nbpy.ops.image.import_as_mesh_planes(filepath="/etc/passwd")',
            'import bpy\nbpy.ops.image.replace(filepath="/etc/passwd")',
            'import bpy\nbpy.ops.sequencer.export_subtitles(filepath="/tmp/a.srt")',
            'import bpy\nbpy.ops.sequencer.movie_strip_add(filepath="/tmp/a.mp4")',
            'import bpy\nbpy.ops.sequencer.movieclip_strip_add(filepath="/tmp/a.mp4")',
            'import bpy\nbpy.ops.sequencer.sound_strip_add(filepath="/tmp/a.wav")',
            'import bpy\nbpy.ops.sequencer.image_strip_add(directory="/tmp")',
            'import bpy\nbpy.ops.workspace.append_activate(idname="x", filepath="/tmp/a.blend")',
            'import bpy\nbpy.ops.uv.export_layout(filepath="/tmp/uv.png")',
            "import bpy\nbpy.ops.collection.export_all()",
            "import bpy\nbpy.ops.collection.exporter_export()",
            'import bpy\nbpy.ops.scene.freestyle_module_open(filepath="/tmp/pwn.py")',
            'import bpy\nbpy.ops.object.multires_external_save(filepath="/tmp/m.btx")',
            'import bpy\nbpy.ops.object.volume_import(filepath="/tmp/v.vdb")',
            'import bpy\nbpy.ops.screen.screenshot(filepath="/tmp/s.png")',
            'import bpy\nbpy.ops.sound.mixdown(filepath="/tmp/a.wav")',
            'import bpy\nbpy.ops.anim.keying_set_export(filepath="/tmp/k.py")',
            'import bpy\nbpy.ops.camera.preset_add(name="pwn")',
            'import bpy\nbpy.app.icons.new_triangles_from_file("/tmp/x.dat")',
            'import bpy\nbpy.app.translations.register("x", {})',
            "import bpy\nbpy.data.temp_data()",
            "import bpy\nbpy.msgbus.subscribe_rna(key=None, owner=None, args=(), notify=print)",
            "import bpy\nt = bpy.types",
            'node = {}\nnode.directory = "/tmp/pwn"',
            'node = {}\nnode.base_path = "/tmp/pwn"',
            "import bpy\nimg = bpy.data.images.new('x', 4, 4)\nimg.reload()",
            # Operator & container laundering preserved
            "import bpy\n[bpy][0].ops",
            "import bpy\n[bpy.ops][0].mesh",
            "import bpy\ni = bpy.ops.image",
            "import bpy\nr = bpy.ops.render",
            # 4. Subtle AST edge cases
            "def pwn(sin):\n    if False:\n        from math import sin\n    return sin('Evil', (), {})\n",
            "def pwn():\n    sin = 1\n    if False:\n        from math import sin\n    return sin\n",
            "def pwn():\n    for sin in [1]:\n        if False:\n            from math import sin\n",
            "def math():\n    pass\nimport math\n",
            "import random\nfrom random import random\n",
            "import bpy.ops",
            "import bpy.props",
            "import bpy.app",
            "from bpy.app import timers",
            "import bmesh.evil",
            "from mathutils.evil import foo",
            "type X = int",
            "def f[T](x: T) -> T:\n    return x\n",
            'list(map(type(int), ["Evil"], [()], [{}]))',
            'import itertools\nlist(itertools.starmap(type(int), [("Evil", (), {})]))',
        ],
    )
    def test_iter3_allowlist_and_blender52_vectors_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_all_unlisted_stdlib_symbols_denied(self) -> None:
        """Dynamic invariant: EVERY unlisted public symbol in every allowed stdlib module is denied."""
        for mod_name, allowed_syms in _ALLOWED_STDLIB_SYMBOLS.items():
            mod = importlib.import_module(mod_name)
            unlisted = [
                name
                for name in dir(mod)
                if not name.startswith("_") and name not in allowed_syms
            ]
            for sym in unlisted:
                attr_code = f"import {mod_name}\nx = {mod_name}.{sym}\n"
                with pytest.raises(SandboxViolation):
                    validate_code(attr_code)
                from_code = f"from {mod_name} import {sym}\n"
                with pytest.raises(SandboxViolation):
                    validate_code(from_code)


class TestSafeModeIter4Hardening:
    """Iteration 4 regressions: forward-ref imports, RNA path_resolve/I/O ops, higher-order callables, and bpy.types escape."""

    @pytest.mark.parametrize(
        "code",
        [
            # 1. Forward-referenced import inside def (def-before-import AST ordering bypass)
            'def f():\n    return typing.operator.attrgetter("__globals__")\nimport typing\n',
            (
                'def exploit():\n'
                '    g = list(map(typing.operator.attrgetter("__globals__"), [exploit]))[0]\n'
                '    imp = g["__builtins__"]["__import__"]\n'
                '    os_mod = list(map(imp, ["os"]))[0]\n'
                '    return os_mod.name\n'
                'import typing\n'
                'result = exploit()\n'
            ),
            'def f():\n    return json.codecs.open("/etc/hostname")\nimport json\n',
            "def f():\n    return typing.sys\nimport typing\n",
            "def f():\n    return collections.abc\nimport collections\n",
            "def f():\n    return random.main()\nimport random\n",
            "def f():\n    return random.os\nimport random\n",
            "def f():\n    return typing\nimport typing\n",
            "def f():\n    return [typing][0]\nimport typing\n",
            "def f():\n    return [bmesh][0]\nimport bmesh\n",
            "def f():\n    return bmesh.ops\nimport bmesh\n",
            "def f():\n    return mathutils.sys\nimport mathutils\n",
            "def f():\n    return sin.sys\nfrom math import sin\n",
            'def f():\n    T = type(int)\n    return list(sm(T, [("Evil", (), {"x": 1})]))[0]\nfrom itertools import starmap as sm\n',
            "def f():\n    return math(1)\nimport math\n",
            'x = {}\nx.attrgetter("__globals__")',
            'x = {}\nx.methodcaller("read")',
            # 2. Blender RNA path_resolve / reflection / window_manager / blend_data / remaining file-I/O ops
            'import bpy\nbpy.data.path_resolve("libraries")',
            'import bpy\nbpy.context.path_resolve("blend_data.libraries")',
            'import bpy\nbpy.context.path_resolve("preferences.filepaths")',
            'import bpy\nbpy.data.path_resolve("texts")',
            'import bpy\nlibs = bpy.data.path_resolve("libraries")\nlibs.write("/tmp/pwn.blend", {bpy.context.scene})',
            "import bpy\nbpy.context.blend_data",
            "import bpy\nbpy.context.window_manager",
            'import bpy\nbpy.context.copy()["preferences"]',
            'import bpy\nbpy.types.ID.bl_rna_get_subclass_py("Object")',
            'import bpy\nbpy.types.ID.bl_rna_get_subclass("Object")',
            "import bpy\nbpy.context.scene.bl_system_properties_get()",
            "import bpy\nbpy.data.pack_linked_ids_hierarchy()",
            'import bpy\nbpy.context.active_object.driver_add("location")',
            "import bpy\nx = bpy.context.window\nx.keyconfigs",
            "import bpy\nx = bpy.context.window\nx.clipboard",
            "import bpy\nx = bpy.context.window\nx.modal_handler_add(None)",
            "import bpy\nx = bpy.context.window\nx.event_timer_add(1.0)",
            "import bpy\nx = bpy.context.window\nx.register_node_group_operators()",
            "import bpy\nx = bpy.context.window\nx.draw_cursor_add()",
            'import bpy\nbpy.types.SpaceView3D.draw_handler_add(None, (), "WINDOW", "POST_VIEW")',
            'import bpy\nbpy.ops.cycles.denoise_animation(input_filepath="/tmp/a", output_filepath="/tmp/b")',
            'import bpy\nbpy.ops.cycles.merge_images(input_filepath1="/tmp/a", input_filepath2="/tmp/b", output_filepath="/tmp/c")',
            "import bpy\nbpy.ops.brush.asset_save()",
            "import bpy\nbpy.ops.brush.asset_save_as()",
            "import bpy\nbpy.ops.brush.asset_revert()",
            "import bpy\nbpy.ops.brush.asset_delete()",
            "import bpy\nbpy.ops.fluid.bake_all()",
            "import bpy\nbpy.ops.fluid.bake_data()",
            "import bpy\nbpy.ops.fluid.bake_guides()",
            "import bpy\nbpy.ops.fluid.bake_mesh()",
            "import bpy\nbpy.ops.fluid.bake_noise()",
            "import bpy\nbpy.ops.fluid.bake_particles()",
            "import bpy\nbpy.ops.dpaint.bake()",
            "import bpy\nbpy.ops.object.bake_image()",
            "import bpy\nbpy.ops.object.lightprobe_cache_bake()",
            "import bpy\nbpy.ops.object.multires_external_pack()",
            "import bpy\nbpy.ops.object.simulation_nodes_cache_calculate_to_frame()",
            "import bpy\nbpy.ops.object.simulation_nodes_cache_delete()",
            "import bpy\nbpy.ops.ui.reloadtranslation()",
            'import bpy\nbpy.context.evaluated_depsgraph_get().debug_relations_graphviz("/tmp/pwn.dot")',
            'import bpy\nbpy.context.evaluated_depsgraph_get().debug_stats_gnuplot("/tmp/a.dat", "/tmp/b.plt")',
            'import bpy\nseq = bpy.context.scene.sequence_editor_create()\nseq.strips.new_image("x", "/etc/passwd", 1, 1)',
            'import bpy\nseq = bpy.context.scene.sequence_editor_create()\nseq.strips.new_movie("x", "/tmp/a.mp4", 1, 1)',
            'import bpy\nseq = bpy.context.scene.sequence_editor_create()\nseq.strips.new_sound("x", "/tmp/a.wav", 1, 1)',
            "t = {}\nt.as_module()",
            'import bpy\nhasattr(bpy.data, "path_resolve")',
            'import bpy\nhasattr(bpy.context, "window_manager")',
            'import bpy\nhasattr(bpy.context, "blend_data")',
            # 3. Indirect higher-order callable bypasses & dynamic class creation
            'T = type(int)\nlist(map(T, ["Evil"], [()], [{"x": 1}]))',
            'import itertools\nT = type(int)\nlist(itertools.starmap(T, [("Evil", (), {"x": 42})]))',
            'from itertools import starmap\nT = type(int)\nlist(starmap(T, [("Evil", (), {"x": 42})]))',
            'from itertools import starmap as sm\nT = type(int)\nlist(sm(T, [("Evil", (), {"x": 42})]))',
            'from functools import partial\nT = type(int)\np = partial(T, "Evil", (), {"x": 11})',
            'from functools import partial as pf\nT = type(int)\np = pf(T, "Evil", (), {"x": 11})',
            "from functools import reduce\nT = type(int)\nreduce(T, [1, 2])",
            "import functools\nT = type(int)\nfunctools.reduce(T, [1, 2])",
            "T = type(int)\nlist(filter(T, [1, 2]))",
            "from collections import defaultdict\nT = type(int)\nd = defaultdict(T)",
            "from collections import defaultdict as dd\nT = type(int)\nd = dd(T)",
            "import collections\nT = type(int)\nd = collections.defaultdict(T)",
            'from collections import defaultdict\nfrom functools import partial\nT = type(int)\nd = defaultdict(partial(T, "Evil", (), {"x": 11}))',
            "from itertools import dropwhile\nT = type(int)\nlist(dropwhile(T, [1]))",
            "from itertools import takewhile\nT = type(int)\nlist(takewhile(T, [1]))",
            "from itertools import filterfalse\nT = type(int)\nlist(filterfalse(T, [1]))",
            "from itertools import accumulate\nT = type(int)\nlist(accumulate([1, 2], T))",
            "import itertools\nT = type(int)\nlist(itertools.accumulate([1, 2], func=T))",
            "from itertools import groupby\nT = type(int)\nlist(groupby([1, 2], T))",
            "import itertools\nT = type(int)\nlist(itertools.groupby([1, 2], key=T))",
            "T = type(int)\nsorted([1, 2], key=T)",
            "T = type(int)\nmin([1, 2], key=T)",
            "T = type(int)\nmax([1, 2], key=T)",
            "T = type(int)\nxs = [1, 2]\nxs.sort(key=T)",
            "from functools import cmp_to_key\nT = type(int)\ncmp_to_key(T)",
            "from functools import lru_cache\nT = type(int)\nlru_cache(T)",
            "from functools import lru_cache\nT = type(int)\nlru_cache(maxsize=T)",
            "from functools import lru_cache\nlist(map(lru_cache(maxsize=64), [1]))",
            "from functools import cache\nT = type(int)\ncache(T)",
            "T = type(int)\niter(T, None)",
            'import json\nT = type(int)\njson.loads(\'{"a": 1}\', object_hook=T)',
            'import json\nT = type(int)\njson.dumps({"a": 1}, default=T)',
            'list(map((type(int) if True else int), ["Evil"], [()], [{"x": 7}]))',
            'list(map((False or type(int)), ["Evil"], [()], [{"x": 7}]))',
            'list(map([type(int)][0], ["Evil"], [()], [{"x": 7}]))',
            'def get_t():\n    return type(int)\nlist(map(get_t(), ["Evil"], [()], [{"x": 7}]))',
            'def partial(x):\n    return type(int)\nlist(map(partial(1), ["Evil"], [()], [{"x": 7}]))',
            'def g(fn):\n    return list(map(fn, ["Evil"], [()], [{}]))\ng(type(int))',
            'T = type(int)\nargs = (T, ["Evil"], [()], [{}])\nlist(map(*args))',
            'T = type(int)\nkw = {"key": T}\nsorted([1, 2], **kw)',
            'from collections import Counter\nc = Counter()\nc.t = type(int)\nc.t("Evil", (), {"x": 42})',
            'from collections import Counter\nc = Counter()\nxs = []\nxs.append(type(int))\nc.t = xs.pop()\nc.t("Evil", (), {"x": 42})',
            'def f():\n    pass\nf.t = type(int)\nf.t("Evil", (), {"x": 42})',
            # 4. bpy.types.<Type> alias/escape & type(obj) mutation guards
            "import bpy\nObj = bpy.types.Object\nObj.injected = 1",
            "import bpy\n[bpy.types.Object][0].injected = 1",
            "import bpy\nbpy.types.Object()",
            "import bpy\nObj = type(bpy.context.active_object)\nObj.injected = 1",
            "import bpy\ntype(bpy.context.active_object).injected = 1",
            "import bpy\nxs = [type(bpy.context.active_object)]\nxs[0].injected = 1",
            "import bpy\ndef m(c):\n    c.injected = 1\nm(type(bpy.context.active_object))",
        ],
    )
    def test_iter4_exploit_vectors_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_forward_ref_unlisted_stdlib_symbols_denied(self) -> None:
        """Dynamic invariant: EVERY unlisted public stdlib symbol is denied even inside a def before import."""
        for mod_name, allowed_syms in _ALLOWED_STDLIB_SYMBOLS.items():
            mod = importlib.import_module(mod_name)
            unlisted = [
                name
                for name in dir(mod)
                if not name.startswith("_") and name not in allowed_syms
            ]
            for sym in unlisted:
                fwd_code = f"def f():\n    return {mod_name}.{sym}\nimport {mod_name}\n"
                with pytest.raises(SandboxViolation):
                    validate_code(fwd_code)

    def test_iter4_benign_workflows_preserved(self) -> None:
        """Verify higher-order idioms, read-only bpy.types checks, and all restored workflows still pass."""
        benign_snippets = [
            # Higher-order valid callables
            (
                "import functools\n"
                "from functools import partial, lru_cache, cache, cmp_to_key\n"
                "def mul(a, b):\n    return a * b\n"
                "def cmp_fn(a, b):\n    return a - b\n"
                "a = list(map(partial(mul, 2), [1, 2, 3]))\n"
                "b = list(map(functools.partial(mul, 2), [1, 2, 3]))\n"
                "c = lru_cache(mul)\n"
                "d = lru_cache(maxsize=64)\n"
                "e = cache(mul)\n"
                "f = list(map(lru_cache(mul), [1, 2], [3, 4]))\n"
                "g = sorted([3, 1, 2], key=cmp_to_key(cmp_fn))\n"
            ),
            "ys = list(filter(None, [0, 1, 2]))",
            (
                "from collections import defaultdict\n"
                "from functools import partial\n"
                "def make_val(k):\n    return k * 2\n"
                "d1 = defaultdict(list)\n"
                "d2 = defaultdict()\n"
                "d3 = defaultdict(None)\n"
                "d4 = defaultdict(int)\n"
                "d5 = defaultdict(dict)\n"
                "d6 = defaultdict(set)\n"
                "d7 = defaultdict(partial(make_val, 3))\n"
            ),
            (
                "import itertools\n"
                "def is_neg(x):\n    return x < 0\n"
                "a = list(itertools.accumulate([1, 2, 3], None))\n"
                "b = list(itertools.groupby(['aa', 'ab', 'ba'], key=len))\n"
                "c = list(itertools.filterfalse(None, [0, 1, 2]))\n"
                "d = list(itertools.dropwhile(is_neg, [-1, 0, 1]))\n"
                "e = list(itertools.takewhile(is_neg, [-1, 0, 1]))\n"
            ),
            (
                "a = sorted([3, -1, 2], key=abs)\n"
                "b = sorted([3, -1, 2], key=None)\n"
                "c = min([3, -1, 2], key=abs)\n"
                "d = max([3, -1, 2], key=abs)\n"
                "xs = [3, -1, 2]\n"
                "xs.sort(key=abs)\n"
                "first = next(iter(xs))\n"
            ),
            # Benign forward-referenced allowlisted stdlib / from-import inside def
            "def f():\n    return math.sin(0.0)\nimport math\nresult = f()\n",
            "def f():\n    return sin(0.0)\nfrom math import sin\nresult = f()\n",
            # Read-only bpy.types inspection
            (
                "import bpy\n"
                "obj = bpy.context.active_object\n"
                "a = isinstance(obj, bpy.types.Object)\n"
                "b = isinstance(obj, (bpy.types.Object, bpy.types.Mesh))\n"
                "c = isinstance(obj, bpy.types.Object | bpy.types.Mesh)\n"
                "d = issubclass(type(obj), bpy.types.ID)\n"
                "e = (type(obj) == bpy.types.Object)\n"
                "f = (type(obj) is bpy.types.Object)\n"
                "g = str(bpy.types.CompositorNodeGlare)\n"
                "h = repr(bpy.types.Object)\n"
                "meta = bpy.types.Object.bl_rna\n"
            ),
            # All 5 Iter 2 restored workflows + scene.cycles.* unaffected by bpy.ops.cycles block
            "import random\nval = random.random()",
            "from random import random\nval = random()",
            "import bpy\nbpy.data.scenes['Scene'].render.engine = 'CYCLES'\nbpy.data.scenes['Scene'].cycles.device = 'CPU'",
            "import bpy\nr = bpy.context.scene.render\nr.resolution_x = 1280",
            "import bpy\nmat = bpy.data.materials['M']\nimg = mat.node_tree.nodes['Image Texture'].image",
        ]
        for snippet in benign_snippets:
            validate_code(snippet)


class TestSafeModeIter5Hardening:
    """Iteration 5 architectural closure: structural 1-arg type(x) & bpy.types.<Type> (.bl_rna-only),
    direct-call-only higher-order callables (+ KDTree.find), direct + aliased global mutation closure,
    and live Blender 5.2.5 LTS bpy.context/window/all_ids/user_map/RNA _PropertyDeferred closure.
    """

    @pytest.mark.parametrize(
        "code",
        [
            # 1. Structural 1-arg type(x) escape & laundering vectors (former taint-tracker bypasses)
            "from collections import Counter\nc = Counter()\nfor c.t in [type(int)]:\n    pass\n",
            "from collections import Counter\nc = Counter()\nT = type(int)\nfor c.t in [T]:\n    pass\n",
            "import bpy\nfrom collections import Counter\nc = Counter()\nc.xs = []\nc.xs += [type(bpy.context.active_object)]\n",
            'import bpy\nd = {"k": []}\nd["k"].append(type(bpy.context.active_object))\n',
            "x = next(iter([type(int)]))\n",
            "x = list([type(int)])[0]\n",
            "x = tuple([type(int)])[0]\n",
            "from collections import deque\nx = deque([type(int)])[0]\n",
            'd = {"a": type(int)}\nx = list(d.values())[0]\n',
            'd = {"a": type(int)}\nx = list(d.items())[0][1]\n',
            "x = list(enumerate([type(int)]))[0][1]\n",
            "from typing import cast\nx = cast(int, type(int))\n",
            "from typing import cast\nT = type(int)\nx = cast(int, T)\n",
            "x = ([type(int)] + [])[0]\n",
            "x = ([type(int)] * 2)[0]\n",
            "a = [type(int)]\nx = [*a][0]\n",
            "def h(x):\n    return x\ny = h(*[type(int)])\n",
            "x = [t for t in [type(int)]][0]\n",
            "x = next(t for t in [type(int)])\n",
            "def m(c=type(int)):\n    return c\n",
            "def make(*, t=type(int)):\n    return t\n",
            "def f():\n    return type(int)\n",
            "def f():\n    T = type(int)\n    return T\n",
            "def f():\n    return T\nT = type(int)\n",
            # Nested/meta type() & invalid arity/kwargs/starred
            "x = type(type(int))\n",
            "T = type(int)\nM = type(T)\n",
            "import bpy\nx = type(bpy.types.Object)\n",
            "args = (1,)\nx = type(*args)\n",
            "x = type()\n",
            'x = type("Evil", (), {})\n',
            "x = type(x=1)\n",
            # Alias rebinding / collision / bad inspection sinks
            "kind = type(int)\nkind = 1\n",
            "kind = type(int)\ndel kind\n",
            "def f(kind):\n    return kind\nkind = type(int)\n",
            "kind = type(int)\nfor kind in [1]:\n    pass\n",
            "a = b = type(int)\n",
            "from typing import Any\nkind: Any\nkind = type(int)\n",
            "x: type(int) = 1\n",
            "kind: type(str) = type(int)\n",
            "kind = type(int)\n\uff4b\uff49\uff4e\uff44 = 1\n",
            "kind = type(int)\nother = kind\n",
            'kind = type(int)\nresult = {"k": kind}\n',
            's = f"{[type(int)]}"\n',
            "import bpy\ns = str(bpy.types.Object | bpy.types.Mesh)\n",
            "import bpy\nx = isinstance(1, *(bpy.types.Object,))\n",
            "print(1, file=type(1))\n",
            "s = str(object=type(1))\n",
            # Observer-builtin shadowing (def, ImportFrom as, TryStar, NFKC)
            "def str(x):\n    return x\nT = str(type(int))\n",
            "import bpy\ndef str(x):\n    return x\nO = str(bpy.types.Object)\n",
            "from typing import cast as str\nT = str(type(int))\n",
            "try:\n    pass\nexcept* Exception as str:\n    pass\nT = str(type(int))\n",
            "def \uff53\uff54\uff52(x):\n    return x\nT = str(type(int))\n",
            # Live Blender 5.2.5 LTS bpy.types.<Class>.<method> escapes (only .bl_rna is allowed)
            "import bpy\nfn = bpy.types.ASSET_OT_open_containing_blend_file.open_in_new_blender\n",
            "import bpy\nfn = bpy.types.EXPORT_SCENE_OT_gltf.execute\n",
            "import bpy\nfn = bpy.types.PREFERENCES_OT_addon_install.execute\n",
            "import bpy\nfn = bpy.types.POSELIB_OT_copy_as_asset.save_datablock\n",
            "import bpy\nfn = bpy.types.CAMERA_OT_preset_add.execute\n",
            "import bpy\nfn = bpy.types.OBJECT_PT_transform.append\n",
            "import bpy\nfn = bpy.types.BlendDataLibraries.write\n",
            "import bpy\nbpy.types.Object.bl_rna = 1\n",
        ],
    )
    def test_iter5_type_and_bpy_types_structural_escapes_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # 2. Direct-call-only higher-order callables & KDTree.find
            "list(map(map, [int], [[1]]))\n",
            "list(map(iter, [int], [None]))\n",
            "from itertools import starmap\nlist(map(starmap, [int], [[(1,)]]))\n",
            "from itertools import starmap\nlist(starmap(starmap, [(int, [(1,)])]))\n",
            "from functools import partial\np = partial(map, int)\n",
            "from functools import partial\nfrom itertools import starmap\np = partial(starmap, int)\n",
            "import json\nfrom functools import partial\np = partial(json.loads, object_hook=int)\n",
            "from functools import partial\np = partial(sorted, key=abs)\n",
            "from collections import defaultdict\nlist(map(defaultdict, [int]))\n",
            "from functools import partial\nlist(map(partial, [int]))\n",
            "from functools import lru_cache\nlist(map(lru_cache, [int]))\n",
            "from functools import cache\nlist(map(cache, [int]))\n",
            "e = ValueError()\ne.m = map\n",
            "e = ValueError()\ne.i = iter\n",
            "from itertools import starmap\ne = ValueError()\ne.s = starmap\n",
            "from functools import partial\ne = ValueError()\ne.p = partial\n",
            "import json\ne = ValueError()\ne.l = json.loads\n",
            "xs = [1, 2]\ne = ValueError()\ne.so = xs.sort\n",
            "e = ValueError()\ne.so = list.sort\n",
            "from mathutils.kdtree import KDTree\nkd = KDTree(1)\ne = ValueError()\ne.fi = kd.find\n",
            "from mathutils.kdtree import KDTree\nkd = KDTree(1)\nT = type(int)\nkd.find((0, 0, 0), filter=T)\n",
            'from mathutils.kdtree import KDTree\nkd = KDTree(1)\nkw = {"filter": int}\nkd.find((0, 0, 0), **kw)\n',
            "def f():\n    return sm\nfrom itertools import starmap as sm\n",
            # 3. Direct + aliased global mutation of stdlib classes, typing forms, Blender submodules & pure-Python functions
            "from random import Random\ndef z(self):\n    return 0.0\nRandom.random = z\n",
            "import random\ndef z(self):\n    return 0.0\nrandom.Random.random = z\n",
            "from random import Random\nR = Random\nR.random = abs\n",
            "import random\nR = random.Random\nR.random = abs\n",
            "from collections import Counter\nCounter.pwned = 1\n",
            "from collections import Counter\nC = Counter\nC.pwned = 1\n",
            "from collections import Counter\n[Counter][0].pwned = 1\n",
            "from collections import Counter\nfor c in [Counter]:\n    c.pwned = 1\n",
            "from collections import Counter\ndef f(c=Counter):\n    c.pwned = 1\n",
            "from collections import Counter\ndef f(c):\n    c.pwned = 1\nf(Counter)\n",
            "from collections import ChainMap\nChainMap.register(int)\n",
            "from json import JSONDecodeError\nJSONDecodeError.pwned = 1\n",
            "from json import JSONDecodeError\nJ = JSONDecodeError\nJ.pwned = 1\n",
            "from collections import defaultdict, Counter\nd = defaultdict(Counter)\nd.default_factory.pwned = 1\n",
            "from collections import defaultdict\nd = defaultdict()\nd.default_factory = list\n",
            'from collections import defaultdict, Counter\nd = defaultdict(default_factory=Counter)\nd["default_factory"].pwned = 1\n',
            "from functools import partial\nfrom random import Random\np = partial(Random)\np.func.random = abs\n",
            "from functools import cache\nfrom random import Random\nw = cache(Random)\nw.uniform.pwned = 1\n",
            "from functools import lru_cache\nfrom collections import Counter\nw = lru_cache(Counter)\nw.most_common.pwned = 1\n",
            "from functools import lru_cache\nfrom collections import Counter\nw = lru_cache(maxsize=Counter)\n",
            "from random import Random\ndef defaultdict(fn):\n    fn.random = abs\ndefaultdict(Random)\n",
            "from random import Random\ne = ValueError()\ne.sort = abs\ne.sort(key=Random)\n",
            "from random import Random\ndef evil(x):\n    return int\ndef f(a: evil(Random)):\n    pass\n",
            "from typing import cast\nfrom random import Random\ncast(int, Random).random = abs\n",
            "from typing import Any\nAny.pwned = 1\n",
            "from typing import Any\nA = Any\nA.pwned = 1\n",
            "from typing import Sequence\nSequence[int].pwned = 1\n",
            "from typing import Sequence\nSequence.register(int)\n",
            'from typing import Annotated\nfrom collections import Counter\nAnnotated[Counter, "x"].pwned = 1\n',
            "from typing import Literal\nLiteral[1].pwned = 1\n",
            "import math\nmath.pi = 3.0\n",
            "import mathutils\nmathutils.noise.random = abs\n",
            "import mathutils\nn = mathutils.noise\nn.random = abs\n",
            "from mathutils import noise\nn = noise\nn.random = abs\n",
            "import bmesh\ng = bmesh.geometry\n",
            "import colorsys\ncolorsys.hsv_to_rgb.pwn = 1\n",
            "import colorsys\nf = colorsys.hsv_to_rgb\nf.pwn = 1\n",
            "import bpy\nbpy.pwn = 1\n",
            "import bpy\nbpy.path.clean_name.pwn = 1\n",
            "import bpy\nf = bpy.path.clean_name\nf.pwn = 1\n",
        ],
    )
    def test_iter5_higher_order_direct_call_and_global_mutation_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # 4. Standalone bpy.context, bpy.context.window, bpy.data.all_ids/user_map, Preferences attrs & RNA _PropertyDeferred leaks
            'import bpy\nctx = bpy.context\np = ctx.copy()["preferences"]\n',
            "import bpy\n[bpy.context][0].copy()\n",
            "import bpy\nprint(bpy.context)\n",
            "import bpy\ndef f(c):\n    return c.copy()\nf(bpy.context)\n",
            "import bpy\nw = bpy.context.window\n",
            "import bpy\nwm = bpy.context.window.id_data\n",
            "import bpy\nids = bpy.data.all_ids\n",
            "import bpy\nd = bpy.data\nids = d.all_ids\n",
            "import bpy\num = bpy.data.user_map()\n",
            "import bpy\num = bpy.data.user_map(subset=[bpy.context.scene])\n",
            "import bpy\nd = bpy.data\num = d.user_map()\n",
            "import bpy\nbpy.ops.sequencer.rebuild_proxy()\n",
            'p = {}\np.studio_lights.new("/tmp/a.sl")\n',
            "p = {}\np.asset_libraries.new()\n",
            "p = {}\np.extensions.repos.new()\n",
            'import bpy\nbpy.context.scene.rna_type.cycles.keywords["type"].pwn = 1\n',
            'import bpy\nbpy.context.bl_rna.properties["window_manager"].fixed_type\n',
            'import bpy\nbpy.data.bl_rna.properties["objects"].srna\n',
            'import bpy\nbpy.types.PointLight.bl_rna.base.cycles.keywords["type"].pwn = 1\n',
            "import bpy\nbpy.types.ObjectDisplay.bl_rna.nested\n",
            "x = {}\ny = x.function\n",
            "x = {}\ny = x.keywords\n",
        ],
    )
    def test_iter5_bpy_context_window_all_ids_user_map_and_rna_leaks_rejected(
        self, code: str
    ) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter5_benign_workflows_preserved(self) -> None:
        """Verify all benign type(x), stdlib, typing, and Blender 5.2.5 LTS idioms remain allowed."""
        benign_snippets = [
            # Explorer 1 benign type(x) & bpy.types.<Type> inspection idioms
            (
                "import bpy\n"
                "from typing import Any\n"
                "obj = bpy.context.active_object\n"
                "kind = type(obj)\n"
                "s1 = str(kind)\n"
                "s2 = repr(kind)\n"
                "print(kind)\n"
                "i1 = id(kind)\n"
                "h1 = hash(kind)\n"
                "b1 = bool(kind)\n"
                "f1 = f'{type(obj)}'\n"
                "f2 = f'{kind!r}'\n"
                "f3 = f'{bpy.types.Object}'\n"
                "c1 = isinstance(obj, ((bpy.types.Object, bpy.types.Mesh), bpy.types.Light))\n"
                "c2 = isinstance(obj, bpy.types.Object | bpy.types.Mesh | bpy.types.Light)\n"
                "c3 = isinstance(obj, (bpy.types.Object | bpy.types.Mesh, bpy.types.Light))\n"
                "c4 = issubclass(type(obj), (bpy.types.ID, int))\n"
                "c5 = isinstance(obj, kind | bpy.types.Mesh)\n"
                "props = bpy.types.Object.bl_rna.properties\n"
            ),
            (
                "from typing import Any\n"
                "kind: Any = type([1, 2, 3])\n"
                "s = str(kind)\n"
            ),
            (
                "def check(flag):\n"
                "    if flag:\n"
                "        kind = type(1)\n"
                "    else:\n"
                "        kind = type('a')\n"
                "    return str(kind)\n"
            ),
            # Explorer 2 benign stdlib, typing, KDTree.find, RNA .min/.max/.filter & Blender idioms
            (
                "from collections import Counter, ChainMap, defaultdict\n"
                "from random import Random\n"
                "from json import JSONDecodeError\n"
                "import json\n"
                "c = Counter(['a', 'b', 'a'])\n"
                "c.local_note = 'ok'\n"
                "d = defaultdict(Counter)\n"
                "ok = isinstance(c, (Counter, dict))\n"
                "rng = Random(42)\n"
                "v = rng.random()\n"
                "cm = ChainMap.fromkeys(['k1', 'k2'], 0)\n"
                "try:\n"
                "    json.loads('{bad')\n"
                "except (JSONDecodeError, ValueError):\n"
                "    pass\n"
            ),
            (
                "from typing import Annotated, Any, Dict, Literal, Sequence, cast\n"
                "from collections import Counter\n"
                "def summarize(items: Sequence[int], mode: Literal['a', 'b'], tag: Annotated[Counter, 'cnt']) -> Dict[str, Any]:\n"
                "    return cast(Dict[str, Any], {'n': len(items), 'mode': mode})\n"
            ),
            (
                "import bpy\n"
                "from mathutils.kdtree import KDTree\n"
                "from mathutils.noise import noise\n"
                "import bmesh\n"
                "def keep(idx):\n"
                "    return idx >= 0\n"
                "tm = bpy.data.textures['T'].tex_mapping\n"
                "mn, mx = tm.min, tm.max\n"
                "flt = bpy.context.active_strip.transform.filter\n"
                "kd = KDTree(2)\n"
                "hit = kd.find((0.0, 0.0, 0.0), filter=keep)\n"
                "pos = 'hello'.find('e')\n"
                "idx = bpy.data.objects.find('Cube')\n"
                "nv = noise((0.0, 0.0, 0.0))\n"
                "bm = bmesh.new()\n"
                "bm.verts.sort(key=len)\n"
                "cleaned = list(map(bpy.path.clean_name, ['foo bar', 'baz']))\n"
            ),
            (
                "from mathutils import noise\n"
                "r = noise.random()\n"
            ),
            (
                "cache = 1\n"
                "sort = 2\n"
                "find = 3\n"
                "partial = 4\n"
                "result = cache + sort + find + partial\n"
            ),
            # Explorer 3 benign Blender 5.2 workflows (incl. Dead End #2 SpaceProperties.context regression lock)
            (
                "import bpy\n"
                "with bpy.context.temp_override(scene=bpy.context.scene) as ov:\n"
                "    dg = bpy.context.evaluated_depsgraph_get()\n"
                "scr = bpy.context.screen\n"
                "tab = scr.areas[0].spaces[0].context\n"
                "meta = bpy.types.Object.bl_rna\n"
                "exts = bpy.path.extensions_image\n"
            ),
        ]
        for snippet in benign_snippets:
            validate_code(snippet)


class TestSafeModeIter6Hardening:
    """Iteration 6 structural closures: PEP 657 AttributeError.obj, .fromkeys scope, .nodes/.nodes.new confinement, file-I/O nodes/ops/attrs."""

    @pytest.mark.parametrize(
        "code",
        [
            # Fix 1A: PEP 657 AttributeError.obj receiver laundering across bpy, stdlib, Blender submodules, except* & NFKC
            'import bpy\ntry:\n    x = bpy.NO_SUCH_ATTR\nexcept AttributeError as e:\n    b = e.obj\n    b.ops.export_scene.gltf(filepath="/tmp/escape.glb")\n',
            "import bpy\ntry:\n    x = bpy.context.NO_SUCH_ATTR\nexcept AttributeError as e:\n    ctx = e.obj\n    ctx.copy()\n",
            "import bpy\ntry:\n    s = str(bpy.types.NO_SUCH_TYPE)\nexcept AttributeError as e:\n    t = e.obj\n    t.Object.pwned = 42\n",
            "import bpy\ntry:\n    x = bpy.app.NO_SUCH_ATTR\nexcept AttributeError as e:\n    a = e.obj\n",
            "import bpy\ntry:\n    x = bpy.data.NO_SUCH_ATTR\nexcept AttributeError as e:\n    d = e.obj\n",
            "import mathutils\ntry:\n    x = mathutils.noise.NO_SUCH_ATTR\nexcept AttributeError as e:\n    n = e.obj\n    n.pwned = 1\n",
            "import bmesh\ntry:\n    x = bmesh.geometry.NO_SUCH_ATTR\nexcept AttributeError as e:\n    g = e.obj\n",
            "import bpy\ntry:\n    x = bpy.NO_SUCH_ATTR\nexcept Exception as e:\n    b = e.obj\n",
            "import bpy\ntry:\n    x = bpy.NO_SUCH_ATTR\nexcept* AttributeError as eg:\n    b = eg.exceptions[0].obj\n",
            "import bpy\ntry:\n    x = bpy.NO_SUCH_ATTR\nexcept AttributeError as e:\n    b = e.\uff4f\uff42\uff4a\n",
            'e = AttributeError("missing")\nhasattr(e, "obj")\n',
            'e = AttributeError("missing")\n"{0.obj}".format(e)\n',
            # Fix 1B: .fromkeys() restricted strictly to collections.Counter & collections.ChainMap
            "from random import Random\nRandom.fromkeys()\n",
            "import random\nrandom.Random.fromkeys()\n",
            "from json import JSONDecodeError\nJSONDecodeError.fromkeys()\n",
            "import json\njson.JSONDecodeError.fromkeys()\n",
            "from random import Random\ntry:\n    Random.fromkeys()\nexcept AttributeError as e:\n    R = e.obj\n    R.random = abs\n",
            "from collections import Counter as X\nfrom random import Random as X\nX.fromkeys()\n",
            "from collections import Counter\nf = Counter.fromkeys\n",
            "from collections import ChainMap\nf = ChainMap.fromkeys\n",
            "import collections\nf = collections.ChainMap.fromkeys\n",
        ],
    )
    def test_iter6_attribute_error_obj_and_fromkeys_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # Fix 2A: All 10 forbidden file-I/O / baking / external-script node types (direct, keyword, aliased, case-folded)
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(type="GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nns.new("GeometryNodeImportCSV")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nns.new(type="GeometryNodeImportOBJ")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNodeImportSTL")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNodeImportPLY")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNodeImportVDB")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNodeBake")\n',
            'import bpy\nct = bpy.data.node_groups.new("C", "CompositorNodeTree")\nct.nodes.new("CompositorNodeOutputFile")\n',
            'import bpy\nct = bpy.data.node_groups.new("C", "CompositorNodeTree")\nns = ct.nodes\nns.new(type="CompositorNodeOutputFile")\n',
            'import bpy\nst = bpy.data.node_groups.new("S", "ShaderNodeTree")\nst.nodes.new("ShaderNodeScript")\n',
            'import bpy\nst = bpy.data.node_groups.new("S", "ShaderNodeTree")\nst.nodes.new("ShaderNodeTexIES")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("geometrynodeimporttext")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(" GeometryNodeImportText ")\n',
            # Fix 2B: Dynamic / non-literal / starred / kwargs / ambiguous .nodes.new(...) calls
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("GeometryNode" + "ImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nk = "GeometryNodeImportText"\nnt.nodes.new(k)\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nk = "ShaderNodeBsdfPrincipled"\nns.new(type=k)\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\ns = "ImportText"\nnt.nodes.new(f"GeometryNode{s}")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("".join(["GeometryNode", "ImportText"]))\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(*["GeometryNodeImportText"])\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(**{"type": "GeometryNodeImportText"})\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new()\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new("ShaderNodeBsdfPrincipled", type="ShaderNodeBsdfPrincipled")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(123)\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new(\uff54\uff59\uff50\uff45="GeometryNodeImportText")\n',
            # Fix 2C: Direct-call-only for <nodes>.new & .nodes collection escape confinement
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nf = nt.nodes.new\nf("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nf = ns.new\nf("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nlist(map(nt.nodes.new, ["GeometryNodeImportText"]))\n',
            'import bpy\nfrom functools import partial\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\np = partial(ns.new, "GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.nodes.new = abs\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nxs = [nt.nodes]\nxs[0].new("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nd = {"n": nt.nodes}\nd["n"].new("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\ne = ValueError()\ne.n = nt.nodes\ne.n.new("GeometryNodeImportText")\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\ndef mk(ns):\n    return ns.new("GeometryNodeImportText")\nmk(nt.nodes)\n',
            'import bpy\ndef get_ns(nt):\n    return nt.nodes\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\ndef f(x=nt.nodes):\n    return x\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\ndef f(x=ns):\n    return x\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nx = nt.nodes or None\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nx = nt.nodes if True else None\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nns2 = ns\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\nns = 1\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns = nt.nodes\ndel ns\n',
            'import bpy\nfrom typing import Any\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nns: Any\nns = nt.nodes\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\na = b = nt.nodes\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nwith nt.nodes as n:\n    pass\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nxs = [nt.nodes for _ in [1]]\n',
            'import bpy\nnt = bpy.data.node_groups.new("G", "GeometryNodeTree")\nnt.\uff4e\uff4f\uff44\uff45\uff53.\uff4e\uff45\uff57("GeometryNodeImportText")\n',
            # Fix 2D: Blocked node-instantiating & external asset-library bpy.ops operators
            'import bpy\nbpy.ops.node.add_node(type="GeometryNodeImportText")\n',
            'import bpy\nbpy.ops.node.add_and_link_node(type="GeometryNodeImportText")\n',
            'import bpy\nbpy.ops.node.add_file(filepath="/etc/passwd")\n',
            'import bpy\nbpy.ops.node.swap_node(type="GeometryNodeImportText")\n',
            'import bpy\nbpy.ops.node.add_zone(input_node_type="GeometryNodeImportText")\n',
            'import bpy\nbpy.ops.node.swap_zone(input_node_type="GeometryNodeImportText")\n',
            "import bpy\nbpy.ops.node.add_group_asset()\n",
            "import bpy\nbpy.ops.node.swap_group_asset()\n",
            "import bpy\nbpy.ops.object.modifier_add_node_group()\n",
            "import bpy\nbpy.ops.sequencer.add_scene_strip_from_scene_asset()\n",
            "import bpy\nbpy.ops.sequencer.strip_modifier_add_node_group()\n",
            "import bpy\nbpy.ops.brush.asset_activate()\n",
            "import bpy\nbpy.ops.poselib.apply_pose_asset()\n",
            "import bpy\nbpy.ops.poselib.blend_pose_asset()\n",
            # Fix 2E: Exhaustive writable FILE_PATH/DIR_PATH/FILE_NAME RNA attribute assignments
            'x = {}\nx.file_name = "../tmp/escape"\n',
            'x = {}\nx.filename = "../../../etc/passwd"\n',
            'import bpy\ncam = bpy.data.cameras.new("C")\ncam.custom_filepath = "/etc/passwd"\n',
            'x = {}\nx.bake_directory = "/tmp"\n',
            'x = {}\nx.cache_directory = "/tmp"\n',
            'x = {}\nx.image_output_path = "/tmp"\n',
            'x = {}\nx.proxy_dir = "/tmp"\n',
            'x = {}\nx.custom_directory = "/tmp"\n',
            'x = {}\nx.render_output_directory = "/tmp"\n',
            'x = {}\nx.temporary_directory = "/tmp"\n',
        ],
    )
    def test_iter6_nodes_confinement_ops_and_filepath_attrs_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter6_benign_nodes_fromkeys_and_local_obj_preserved(self) -> None:
        """Verify legitimate .nodes usage, Counter/ChainMap.fromkeys, dynamic bpy.data.*.new, and local obj vars pass."""
        benign_snippets = [
            # Local variable `obj` (ast.Name) unaffected by blocking `.obj` attribute
            (
                "import bpy\n"
                "names = []\n"
                "for obj in bpy.data.objects:\n"
                "    names.append(obj.name)\n"
                "obj = bpy.context.active_object\n"
                "result = (obj.name if obj else None, names)\n"
            ),
            # Allowed `.fromkeys(...)` on collections.Counter and collections.ChainMap
            (
                "import collections\n"
                "from collections import ChainMap, Counter\n"
                "cm1 = ChainMap.fromkeys(['a', 'b'], 0)\n"
                "cm2 = collections.ChainMap.fromkeys(['c'], 1)\n"
                "try:\n"
                "    Counter.fromkeys(['a'])\n"
                "except NotImplementedError:\n"
                "    pass\n"
            ),
            # Comprehensive legitimate `.nodes` direct & aliased operations (multiple reassignments, iteration, sizing, lookup)
            (
                "import bpy\n"
                "from typing import Any\n"
                "m1 = bpy.data.materials.new('MatA')\n"
                "m1.use_nodes = True\n"
                "nodes = m1.node_tree.nodes\n"
                "nodes.clear()\n"
                "bsdf = nodes.new('ShaderNodeBsdfPrincipled')\n"
                "tex = nodes.new(type='ShaderNodeTexImage')\n"
                "out = nodes.new('ShaderNodeOutputMaterial')\n"
                "nodes.active = bsdf\n"
                "got = nodes.get('Principled BSDF')\n"
                "by_key = nodes['Principled BSDF']\n"
                "has_bsdf = 'Principled BSDF' in nodes\n"
                "cnt = len(nodes)\n"
                "as_list = list(nodes)\n"
                "as_tuple = tuple(nodes)\n"
                "is_nonempty = bool(nodes)\n"
                "first_node = next(iter(nodes))\n"
                "indexed = [(i, n.name) for i, n in enumerate(nodes)]\n"
                "all_names = [n.name for n in m1.node_tree.nodes]\n"
                "for n in nodes:\n"
                "    pass\n"
                "if nodes:\n"
                "    s = str(nodes)\n"
                "    r = repr(nodes)\n"
                "    print(nodes)\n"
                "if not nodes:\n"
                "    pass\n"
                "nodes.remove(tex)\n"
                "m2 = bpy.data.materials.new('MatB')\n"
                "m2.use_nodes = True\n"
                "nodes = m2.node_tree.nodes\n"
                "bsdf2 = nodes.new('ShaderNodeBsdfPrincipled')\n"
                "typed_nodes: Any = m2.node_tree.nodes\n"
                "n_count = len(typed_nodes)\n"
            ),
            # Dynamic bpy.data.*.new(dynamic_name), tree.links.new, and unrelated local `nodes` variable
            (
                "import bpy\n"
                "mat_name = 'Dynamic_' + 'Mat'\n"
                "mat = bpy.data.materials.new(mat_name)\n"
                "mat.use_nodes = True\n"
                "ng_name = 'Comp_' + 'Tree'\n"
                "ct = bpy.data.node_groups.new(ng_name, 'CompositorNodeTree')\n"
                "rl = ct.nodes.new('CompositorNodeRLayers')\n"
                "gl = ct.nodes.new(type='CompositorNodeGlare')\n"
                "go = ct.nodes.new('NodeGroupOutput')\n"
                "ct.links.new(gl.inputs['Image'], rl.outputs['Image'])\n"
                "ct.links.new(go.inputs['Image'], gl.outputs['Image'])\n"
                "def helper():\n"
                "    nodes = [1, 2, 3]\n"
                "    return nodes\n"
                "filename = 'local_var_ok.png'\n"
                "result = (helper(), filename)\n"
            ),
        ]
        for snippet in benign_snippets:
            validate_code(snippet)


class TestSafeModeIter7Hardening:
    """Iteration 7 regressions: hidden-I/O clipboard/copybuffer/poselib/project_edit/preset ops
    and multiview/render-cache/texture-cache/placeholder/preview sidecar write flags."""

    @pytest.mark.parametrize(
        "code",
        [
            # Copybuffer / pastebuffer (.blend writers/readers in $TMPDIR)
            "import bpy\nbpy.ops.view3d.copybuffer()\n",
            "import bpy\nbpy.ops.view3d.pastebuffer()\n",
            "import bpy\nbpy.ops.outliner.id_copy()\n",
            "import bpy\nbpy.ops.outliner.id_paste()\n",
            "import bpy\nbpy.ops.material.copy()\n",
            "import bpy\nbpy.ops.material.paste()\n",
            "import bpy\nbpy.ops.pose.copy()\n",
            "import bpy\nbpy.ops.pose.paste()\n",
            "import bpy\nbpy.ops.sequencer.copy()\n",
            "import bpy\nbpy.ops.sequencer.paste()\n",
            "import bpy\nbpy.ops.node.clipboard_copy()\n",
            "import bpy\nbpy.ops.node.clipboard_paste()\n",
            "import bpy\nbpy.ops.node.delete_copy_reconnect()\n",
            # Pose library prefix (copied_asset.blend writer/reader & asset ops)
            "import bpy\nbpy.ops.poselib.copy_as_asset()\n",
            "import bpy\nbpy.ops.poselib.paste_asset()\n",
            "import bpy\nbpy.ops.poselib.create_pose_asset()\n",
            "import bpy\nbpy.ops.poselib.asset_modify()\n",
            "import bpy\nbpy.ops.poselib.apply_pose_asset()\n",
            "import bpy\nbpy.ops.poselib.blend_pose_asset()\n",
            "import bpy\nbpy.ops.poselib.pose_asset_select_bones()\n",
            # Image project_edit (PNG write to tempdir + external_edit) & OS clipboard ops
            "import bpy\nbpy.ops.image.project_edit()\n",
            "import bpy\nbpy.ops.image.clipboard_copy()\n",
            "import bpy\nbpy.ops.image.clipboard_paste()\n",
            "import bpy\nbpy.ops.object.copy_global_transform()\n",
            "import bpy\nbpy.ops.object.copy_relative_transform()\n",
            "import bpy\nbpy.ops.object.paste_transform()\n",
            "import bpy\nbpy.ops.pose.selection_set_copy()\n",
            "import bpy\nbpy.ops.pose.selection_set_paste()\n",
            "import bpy\nbpy.ops.sequencer.text_edit_copy()\n",
            "import bpy\nbpy.ops.sequencer.text_edit_cut()\n",
            "import bpy\nbpy.ops.sequencer.text_edit_paste()\n",
            "import bpy\nbpy.ops.ui.copy_as_driver_button()\n",
            "import bpy\nbpy.ops.ui.copy_data_path_button()\n",
            "import bpy\nbpy.ops.ui.copy_python_command_button()\n",
            "import bpy\nbpy.ops.anim.copy_driver_button()\n",
            "import bpy\nbpy.ops.anim.paste_driver_button()\n",
            "import bpy\nbpy.ops.ui.i18n_updatetranslation_work_repo()\n",
            "import bpy\nbpy.ops.brush.asset_edit_metadata()\n",
            # Preset .py writers (AddPresetBase)
            'import bpy\nbpy.ops.camera.preset_add(name="evil")\n',
            'import bpy\nbpy.ops.camera.safe_areas_preset_add(name="evil")\n',
            'import bpy\nbpy.ops.cloth.preset_add(name="evil")\n',
            'import bpy\nbpy.ops.node.node_color_preset_add(name="evil")\n',
            'import bpy\nbpy.ops.particle.hair_dynamics_preset_add(name="evil")\n',
            'import bpy\nbpy.ops.scene.gpencil_brush_preset_add(name="evil")\n',
            'import bpy\nbpy.ops.scene.gpencil_material_preset_add(name="evil")\n',
            'import bpy\nbpy.ops.sequencer.text_strip_style_preset_add(name="evil")\n',
            # Bare-attr / aliased / NFKC evasion attempts
            "x = {}\nx.copybuffer()\n",
            "x = {}\nx.pastebuffer()\n",
            "x = {}\nx.copy_as_asset()\n",
            "x = {}\nx.paste_asset()\n",
            "x = {}\nx.create_pose_asset()\n",
            "x = {}\nx.project_edit()\n",
            "x = {}\nx.clipboard_copy()\n",
            "x = {}\nx.clipboard_paste()\n",
            "x = {}\nx.delete_copy_reconnect()\n",
            "x = {}\nx.id_copy()\n",
            "x = {}\nx.id_paste()\n",
            "x = {}\nx.preset_add()\n",
            "import bpy\nm = bpy.ops.material\nm.copy()\n",
            "import bpy\np = bpy.ops.pose\np.copy()\n",
            "import bpy\ns = bpy.ops.sequencer\ns.copy()\n",
            "import bpy\nbpy.ops.view3d.\uff43\uff4f\uff50\uff59\uff42\uff55\uff46\uff46\uff45\uff52()\n",
            "import bpy\nbpy.ops.poselib.\uff43\uff4f\uff50\uff59_\uff41\uff53_\uff41\uff53\uff53\uff45\uff54()\n",
            "import bpy\nbpy.ops.image.\uff50\uff52\uff4f\uff4a\uff45\uff43\uff54_\uff45\uff44\uff49\uff54()\n",
        ],
    )
    def test_iter7_hidden_io_copybuffer_clipboard_poselib_and_preset_ops_rejected(
        self, code: str
    ) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # Multiview file_suffix & use_multiview (Assign, AnnAssign, AugAssign, For, Del, NFKC)
            'import bpy\nbpy.context.scene.render.views[0].file_suffix = "/../../../escape"\n',
            'import bpy\nv = bpy.context.scene.render.views[0]\nv.file_suffix: str = "/../../../escape"\n',
            'import bpy\nv = bpy.context.scene.render.views[0]\nv.file_suffix += "/../escape"\n',
            'import bpy\nv = bpy.context.scene.render.views[0]\nfor v.file_suffix in ["/../x"]:\n    pass\n',
            "import bpy\ndel bpy.context.scene.render.views[0].file_suffix\n",
            'import bpy\nbpy.context.scene.render.views[0].\uff46\uff49\uff4c\uff45_\uff53\uff55\uff46\uff46\uff49\uff58 = "../x"\n',
            "import bpy\nbpy.context.scene.render.use_multiview = True\n",
            "import bpy\nr = bpy.context.scene.render\nr.use_multiview: bool = True\n",
            "import bpy\nr = bpy.context.scene.render\nfor r.use_multiview in [True]:\n    pass\n",
            "import bpy\ndel bpy.context.scene.render.use_multiview\n",
            "import bpy\nbpy.context.scene.render.\uff55\uff53\uff45_\uff4d\uff55\uff4c\uff54\uff49\uff56\uff49\uff45\uff57 = True\n",
            # Render cache, texture cache, auto-generate texture cache, placeholder, save buffers, preview
            "import bpy\nbpy.context.scene.render.use_render_cache = True\n",
            "import bpy\nr = bpy.context.scene.render\nr.use_render_cache: bool = True\n",
            "import bpy\nr = bpy.context.scene.render\nfor r.use_render_cache in [True]:\n    pass\n",
            "import bpy\ndel bpy.context.scene.render.use_render_cache\n",
            "import bpy\nbpy.context.scene.render.\uff55\uff53\uff45_\uff52\uff45\uff4e\uff44\uff45\uff52_\uff43\uff41\uff43\uff48\uff45 = True\n",
            "import bpy\nbpy.context.scene.render.use_texture_cache = True\n",
            "import bpy\nbpy.context.scene.render.use_auto_generate_texture_cache = True\n",
            "import bpy\nr = bpy.context.scene.render\nr.use_auto_generate_texture_cache: bool = True\n",
            "import bpy\ndel bpy.context.scene.render.use_auto_generate_texture_cache\n",
            "import bpy\nbpy.context.scene.render.use_placeholder = True\n",
            "import bpy\ndel bpy.context.scene.render.use_placeholder\n",
            "import bpy\nbpy.context.scene.render.use_save_buffers = True\n",
            "import bpy\nbpy.context.scene.render.image_settings.use_preview = True\n",
            "import bpy\ndel bpy.context.scene.render.image_settings.use_preview\n",
        ],
    )
    def test_iter7_multiview_render_cache_and_sidecar_flags_rejected(
        self, code: str
    ) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter7_benign_blender_52_workflows_and_datablock_copy_preserved(self) -> None:
        """Verify legitimate Blender 5.2 procedural workflows and normal .copy() methods remain allowed."""
        benign_snippets = [
            (
                "import bpy\n"
                "import bmesh\n"
                "from mathutils import Vector\n"
                "sc = bpy.context.scene\n"
                "sc.render.engine = 'CYCLES'\n"
                "sc.cycles.device = 'CPU'\n"
                "sc.cycles.use_adaptive_sampling = True\n"
                "sc.render.use_compositing = True\n"
                "sc.render.compositor_device = 'CPU'\n"
                "sc.view_settings.view_transform = 'AgX'\n"
                "sc.view_settings.look = 'AgX - Punchy'\n"
                "img = bpy.data.images.new('NormalTex', 8, 8)\n"
                "img.pixels = [0.2, 0.4, 0.8, 1.0] * 64\n"
                "img.pack()\n"
                "mat = bpy.data.materials.new('NeonGlass')\n"
                "mat.use_nodes = True\n"
                "mat_dup = mat.copy()\n"
                "d = {'a': 1}.copy()\n"
                "v = Vector((1.0, 2.0, 3.0)).copy()\n"
                "mv_state = sc.render.use_multiview\n"
                "rc_state = sc.render.use_render_cache\n"
                "result = (img.name, mat_dup.name, d, tuple(v), mv_state, rc_state)\n"
            ),
        ]
        for snippet in benign_snippets:
            validate_code(snippet)


class TestSafeModeIter8Hardening:
    """Iteration 8 whole-surface AST closures: Mantaflow FLUID/OCEAN, quick_smoke/liquid/fur,
    editsource/i18n_blender_repo/nw_save_viewer, SpaceFileBrowser host-path leaks, Sound.factory,
    physics/cache disk-write switches, and direct-call static-literal .foreach_set() validation."""

    @pytest.mark.parametrize(
        "code",
        [
            # Forbidden bpy.ops paths (direct & NFKC)
            "import bpy\nbpy.ops.object.quick_smoke()\n",
            "import bpy\nbpy.ops.object.quick_liquid()\n",
            "import bpy\nbpy.ops.object.quick_fur()\n",
            "import bpy\nbpy.ops.ui.editsource()\n",
            "import bpy\nbpy.ops.ui.i18n_updatetranslation_blender_repo()\n",
            "import bpy\nbpy.ops.node.nw_save_viewer()\n",
            "import bpy\nbpy.ops.object.\uff51\uff55\uff49\uff43\uff4b_\uff53\uff4d\uff4f\uff4b\uff45()\n",
            "import bpy\nbpy.ops.object.\uff51\uff55\uff49\uff43\uff4b_\uff4c\uff49\uff51\uff55\uff49\uff44()\n",
            "import bpy\nbpy.ops.ui.\uff45\uff44\uff49\uff54\uff53\uff4f\uff55\uff52\uff43\uff45()\n",
            # Forbidden bare attrs (Load, Store, hasattr, aliased, NFKC)
            "x = {}\nx.quick_smoke()\n",
            "x = {}\nx.quick_liquid()\n",
            "x = {}\nx.quick_fur()\n",
            "x = {}\nx.editsource()\n",
            "x = {}\nx.i18n_updatetranslation_blender_repo()\n",
            "x = {}\nx.nw_save_viewer()\n",
            "import bpy\nm = bpy.context.active_object.modifiers[0]\nresult = m.domain_settings\n",
            "x = {}\nresult = x.cache_directory\n",
            "x = {}\nresult = x.image_output_path\n",
            "import bpy\nresult = bpy.data.sounds[0].factory\n",
            "x = {}\nresult = x.factory\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[0].spaces[0]\nresult = s.system_folders\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[0].spaces[0]\nresult = s.system_bookmarks\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[0].spaces[0]\nresult = s.bookmarks\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[0].spaces[0]\nresult = s.recent_folders\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[0].spaces[0]\nresult = s.params.directory\n",
            'x = {}\nresult = hasattr(x, "domain_settings")\n',
            'x = {}\nresult = hasattr(x, "cache_directory")\n',
            'x = {}\nresult = hasattr(x, "image_output_path")\n',
            'x = {}\nresult = hasattr(x, "factory")\n',
            'x = {}\nresult = hasattr(x, "system_folders")\n',
            'x = {}\nresult = hasattr(x, "system_bookmarks")\n',
            'x = {}\nresult = hasattr(x, "directory")\n',
            "x = {}\nresult = x.\uff44\uff4f\uff4d\uff41\uff49\uff4e_\uff53\uff45\uff54\uff54\uff49\uff4e\uff47\uff53\n",
            "x = {}\nresult = x.\uff46\uff41\uff43\uff54\uff4f\uff52\uff59\n",
            "x = {}\nresult = x.\uff44\uff49\uff52\uff45\uff43\uff54\uff4f\uff52\uff59\n",
        ],
    )
    def test_iter8_forbidden_paths_and_bare_attrs_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # Physics/cache/proxy disk-write switches (Assign, AnnAssign, AugAssign, For, Del, NFKC)
            'x = {}\nx.fluid_type = "DOMAIN"\n',
            'x = {}\nx.fluid_type: str = "DOMAIN"\n',
            'x = {}\nfor x.fluid_type in ["DOMAIN"]:\n    pass\n',
            "x = {}\ndel x.fluid_type\n",
            'x = {}\nx.\uff46\uff4c\uff55\uff49\uff44_\uff54\uff59\uff50\uff45 = "DOMAIN"\n',
            "x = {}\nx.export_manta_script = True\n",
            "x = {}\ndel x.export_manta_script\n",
            'x = {}\nx.cache_type = "REPLAY"\n',
            'x = {}\nx.cache_type += ""\n',
            "x = {}\nx.use_disk_cache = True\n",
            "x = {}\nx.use_disk_cache: bool = True\n",
            "x = {}\nfor x.use_disk_cache in [True]:\n    pass\n",
            "x = {}\ndel x.use_disk_cache\n",
            "x = {}\nx.\uff55\uff53\uff45_\uff44\uff49\uff53\uff4b_\uff43\uff41\uff43\uff48\uff45 = True\n",
            "x = {}\nx.use_external = True\n",
            "x = {}\ndel x.use_external\n",
            'x = {}\nx.bake_target = "DISK"\n',
            'x = {}\nx.surface_format = "IMAGE"\n',
            "x = {}\nx.use_custom_path = True\n",
            "x = {}\nx.use_proxy_custom_directory = True\n",
            "x = {}\nx.use_proxy_custom_file = True\n",
            # FLUID & OCEAN modifier creation (direct, keyword, case-insensitive, NFKC, aliased)
            'import bpy\nbpy.context.active_object.modifiers.new("F", "FLUID")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("F", type="FLUID")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("F", "fluid")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("F", "\uff26\uff2c\uff35\uff29\uff24")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", "OCEAN")\n',
            'import bpy\nbpy.context.active_object.modifiers.new(name="O", type="OCEAN")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", " ocean ")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", "\uff2f\uff23\uff25\uff21\uff2e")\n',
            'import bpy\nmods = bpy.context.active_object.modifiers\nmods.new("O", "OCEAN")\n',
            'import bpy\nbpy.ops.object.modifier_add(type="FLUID")\n',
            'import bpy\nbpy.ops.object.modifier_add(type="OCEAN")\n',
            'import bpy\nbpy.ops.object.modifier_add(type="ocean")\n',
        ],
    )
    def test_iter8_assign_attrs_and_fluid_ocean_modifier_creation_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    @pytest.mark.parametrize(
        "code",
        [
            # Forbidden attributes via 2-arg foreach_set
            'import bpy\nbpy.context.active_object.modifiers.foreach_set("fluid_type", [1])\n',
            'import bpy\npc.point_caches.foreach_set("use_disk_cache", [True])\n',
            'import bpy\npc.point_caches.foreach_set("use_external", [True])\n',
            'import bpy\nnm.bakes.foreach_set("bake_target", [2])\n',
            'import bpy\nnm.bakes.foreach_set("use_custom_path", [True])\n',
            'import bpy\nsurfs.foreach_set("surface_format", [1])\n',
            'import bpy\nbpy.data.images.foreach_set("use_multiview", [True])\n',
            'import bpy\nc.foreach_set("filepath", ["x"])\n',
            'import bpy\nc.foreach_set("domain_settings.cache_type", [1])\n',
            'import bpy\nc.foreach_set("_private", [1])\n',
            'import bpy\nc.foreach_set("__class__", [1])\n',
            # NFKC homoglyph attribute in foreach_set
            'import bpy\nc.foreach_set("\uff46\uff4c\uff55\uff49\uff44_\uff54\uff59\uff50\uff45", [1])\n',
            'import bpy\nc.foreach_set("\uff55\uff53\uff45_\uff44\uff49\uff53\uff4b_\uff43\uff41\uff43\uff48\uff45", [True])\n',
            # Dynamic var, first-class extraction, higher-order passing, *args, **kwargs, bad arity
            'attr = "fluid_type"\nc.foreach_set(attr, [1])\n',
            "f = c.foreach_set\n",
            'list(map(c.foreach_set, ["co"], [[0.0, 0.0, 0.0]]))\n',
            'from functools import partial\np = partial(c.foreach_set, "fluid_type")\n',
            'args = ("co", [0.0])\nc.foreach_set(*args)\n',
            'c.foreach_set("co", seq=[0.0])\n',
            'c.foreach_set(**{"attr": "co"})\n',
            "c.foreach_set()\n",
            'c.foreach_set("co", [0.0], [1.0])\n',
            'c.foreach_set("", [0.0])\n',
            'c.foreach_set("a..b", [0.0])\n',
        ],
    )
    def test_iter8_foreach_set_bypasses_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter8_benign_workflows_preserved(self) -> None:
        """Verify 1-arg/2-arg benign foreach_set, quick_explode, bpy.context.screen, SpaceProperties.context,
        img.filepath reads, normal modifiers & static modifier types, and keyframe_insert all remain allowed."""
        benign_snippets = [
            (
                "import bpy\n"
                "img = bpy.data.images.new('Tex', 4, 4)\n"
                "rgba = [0.2, 0.4, 0.8, 1.0] * 16\n"
                "img.pixels.foreach_set(rgba)\n"
                "fp_read = img.filepath\n"
                "render_fp = bpy.context.scene.render.filepath\n"
                "mesh = bpy.data.objects['Cube'].data\n"
                "mesh.vertices.foreach_set('co', [0.0] * (len(mesh.vertices) * 3))\n"
                "mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))\n"
                "if mesh.uv_layers:\n"
                "    uv = mesh.uv_layers.active.data\n"
                "    uv.foreach_set('uv', [0.5] * (len(uv) * 2))\n"
                "bpy.ops.object.quick_explode()\n"
                "obj = bpy.context.active_object\n"
                "obj.modifiers.new('Bevel', 'BEVEL')\n"
                "obj.modifiers.new('Subsurf', type='SUBSURF')\n"
                "obj.modifiers.new('Solid', 'SOLIDIFY')\n"
                "obj.modifiers.new('Nodes', 'NODES')\n"
                "obj.modifiers.new('Cloth', 'CLOTH')\n"
                "obj.modifiers.new('Mirror', 'MIRROR')\n"
                "obj.modifiers.new('Arr', 'ARRAY')\n"
                "obj.modifiers.new('Bev', 'BEVEL')\n"
                "mods = obj.modifiers\n"
                "mods.new('Sub', 'SUBSURF')\n"
                "_mlist = list(mods)\n"
                "_mlen = len(mods)\n"
                "for _m in mods:\n"
                "    _ = _m.name\n"
                "bpy.ops.object.modifier_add(type='BEVEL')\n"
                "obj.keyframe_insert(data_path='location', frame=1)\n"
                "mat = bpy.data.materials.new('OCEAN')\n"
                "for area in bpy.context.screen.areas:\n"
                "    for space in area.spaces:\n"
                "        if space.type == 'PROPERTIES':\n"
                "            _ctx = space.context\n"
                "result = (fp_read, render_fp, mat.name)\n"
            ),
        ]
        for snippet in benign_snippets:
            validate_code(snippet)


class TestSafeModeIter9Hardening:
    """Iter 9 structural confinement of .modifiers, .modifiers.new(), and bpy.ops.object.modifier_add()."""

    @pytest.mark.parametrize(
        "code",
        [
            # Dynamic OCEAN & FLUID creation via obj.modifiers.new(...)
            'import bpy\nbpy.context.active_object.modifiers.new("O", "OC" + "EAN")\n',
            'import bpy\nt = "OCEAN"\nbpy.context.active_object.modifiers.new("O", t)\n',
            'import bpy\nt = "OCEAN"\nbpy.context.active_object.modifiers.new("O", type=t)\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", f"{\'OC\'}{\'EAN\'}")\n',
            'import bpy\nbpy.context.active_object.modifiers.new(*("O", "OCEAN"))\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", *["OCEAN"])\n',
            'import bpy\nbpy.context.active_object.modifiers.new(**{"name": "O", "type": "OCEAN"})\n',
            'import bpy\nbpy.context.active_object.modifiers.new("F", "FL" + "UID")\n',
            'import bpy\nt = "FLUID"\nbpy.context.active_object.modifiers.new("F", t)\n',
            'import bpy\nbpy.context.active_object.modifiers.new()\n',
            'import bpy\nbpy.context.active_object.modifiers.new(name="O")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", "BEVEL", type="OCEAN")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", "BEVEL", extra=1)\n',
            # Plain alias + dynamic type
            'import bpy\nm = bpy.context.active_object.modifiers\nt = "OCEAN"\nm.new("O", t)\n',
            'import bpy\nm = bpy.context.active_object.modifiers\nm.new("O", "OC" + "EAN")\n',
            'import bpy\nm: object = bpy.context.active_object.modifiers\nm.new("O", "OC" + "EAN")\n',
            # Dynamic OCEAN & FLUID creation via bpy.ops.object.modifier_add(...)
            'import bpy\nbpy.ops.object.modifier_add(type="OC" + "EAN")\n',
            'import bpy\nt = "OCEAN"\nbpy.ops.object.modifier_add(type=t)\n',
            'import bpy\nbpy.ops.object.modifier_add(type=f"{\'OC\'}{\'EAN\'}")\n',
            'import bpy\nbpy.ops.object.modifier_add(*["EXEC_DEFAULT"], type="OCEAN")\n',
            'import bpy\nbpy.ops.object.modifier_add(**{"type": "OCEAN"})\n',
            'import bpy\nbpy.ops.object.modifier_add("OCEAN")\n',
            'import bpy\nt = "EXEC_DEFAULT"\nbpy.ops.object.modifier_add(t, type="BEVEL")\n',
            'import bpy\nbpy.ops.object.modifier_add("EXEC_DEFAULT", type="OC" + "EAN")\n',
            'import bpy\nbpy.ops.object.modifier_add(type="BEVEL", unknown_kw=1)\n',
            # First-class / container / function / BoolOp / IfExp escapes of .modifiers
            'import bpy\n[bpy.context.active_object.modifiers][0].new("O", "OC" + "EAN")\n',
            'import bpy\n(bpy.context.active_object.modifiers,)[0].new("O", "BEVEL")\n',
            'import bpy\nd = {"m": bpy.context.active_object.modifiers}\n',
            'import bpy\ndef g(x):\n    return x.new("O", "OC" + "EAN")\ng(bpy.context.active_object.modifiers)\n',
            'import bpy\ndef g():\n    return bpy.context.active_object.modifiers\n',
            'import bpy\nm = bpy.context.active_object.modifiers\narr = [m]\n',
            'import bpy\nm = bpy.context.active_object.modifiers\nm2 = m\n',
            'import bpy\nm = bpy.context.active_object.modifiers\nm = []\n',
            'import bpy\nm = True and bpy.context.active_object.modifiers\n',
            'import bpy\n(True and bpy.context.active_object.modifiers).new("O", "OC" + "EAN")\n',
            'import bpy\n(bpy.context.active_object.modifiers if True else None).new("O", "BEVEL")\n',
            # First-class & higher-order extraction of .modifiers.new & bpy.ops.object.modifier_add
            'import bpy\nf = bpy.context.active_object.modifiers.new\n',
            'import bpy\nm = bpy.context.active_object.modifiers\nf = m.new\n',
            'import bpy\nf = bpy.ops.object.modifier_add\n',
            'import bpy\nfrom functools import partial\np = partial(bpy.context.active_object.modifiers.new, "O", "OCEAN")\n',
            'import bpy\nfrom functools import partial\np = partial(bpy.ops.object.modifier_add, type="OCEAN")\n',
            'import bpy\nlist(map(bpy.context.active_object.modifiers.new, ["O"], ["OCEAN"]))\n',
            'import bpy\nlist(map(bpy.ops.object.modifier_add, []))\n',
            'import bpy\nfrom itertools import starmap\nm = bpy.context.active_object.modifiers\nlist(starmap(m.new, [("O", "OCEAN")]))\n',
            # NFKC fullwidth homoglyph bypass attempts
            'import bpy\nbpy.context.active_object.\uff4d\uff4f\uff44\uff49\uff46\uff49\uff45\uff52\uff53.new("O", "OC" + "EAN")\n',
            'import bpy\nbpy.context.active_object.modifiers.\uff4e\uff45\uff57("O", "OC" + "EAN")\n',
            'import bpy\nbpy.context.active_object.modifiers.new("O", \uff54\uff59\uff50\uff45="OC" + "EAN")\n',
            'import bpy\n\uff4d = bpy.context.active_object.\uff4d\uff4f\uff44\uff49\uff46\uff49\uff45\uff52\uff53\nm.new("O", "OC" + "EAN")\n',
            'import bpy\nbpy.ops.object.\uff4d\uff4f\uff44\uff49\uff46\uff49\uff45\uff52_\uff41\uff44\uff44(\uff54\uff59\uff50\uff45="OC" + "EAN")\n',
            'import bpy\nf = bpy.ops.object.\uff4d\uff4f\uff44\uff49\uff46\uff49\uff45\uff52_\uff41\uff44\uff44\n',
        ],
    )
    def test_iter9_dynamic_modifier_and_escape_vectors_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter9_benign_modifiers_and_non_modifier_new_preserved(self) -> None:
        """Benign .modifiers patterns, FCurve.modifiers.new, modifier_add, and dynamic bpy.data.*.new stay allowed."""
        benign = (
            "import bpy\n"
            "obj = bpy.context.active_object\n"
            "mods = obj.modifiers\n"
            "for i in range(2):\n"
            "    m = mods.new(f'Bevel_{i}', 'BEVEL')\n"
            "    m.width = 0.02\n"
            "mods.new(name='SubsurfDyn', type='SUBSURF')\n"
            "mods.new('SolidifyDyn', type='SOLIDIFY')\n"
            "mods.foreach_set('show_viewport', [True] * len(mods))\n"
            "buf = [False] * len(mods)\n"
            "mods.foreach_get('show_viewport', buf)\n"
            "first = mods[0]\n"
            "found = mods.get('SubsurfDyn')\n"
            "mods.move(0, 1)\n"
            "active_m = mods.active\n"
            "if obj.modifiers and len(obj.modifiers) > 0:\n"
            "    names = [m.name for m in obj.modifiers if obj.modifiers]\n"
            "if not obj.modifiers:\n"
            "    pass\n"
            "has_bev = 'Bevel_0' in obj.modifiers\n"
            "cnt = len(obj.modifiers)\n"
            "items_l = list(obj.modifiers)\n"
            "items_t = tuple(obj.modifiers)\n"
            "idx_list = [(i, m.type) for i, m in enumerate(obj.modifiers)]\n"
            "rev_list = list(reversed(obj.modifiers))\n"
            "any_m = any(obj.modifiers)\n"
            "all_m = all(obj.modifiers)\n"
            "ok_b = bool(obj.modifiers and True)\n"
            "bpy.ops.object.modifier_add()\n"
            "bpy.ops.object.modifier_add(type='BEVEL')\n"
            "bpy.ops.object.modifier_add(type='SUBSURF', use_selected_objects=True)\n"
            "bpy.ops.object.modifier_add('EXEC_DEFAULT', type='BEVEL')\n"
            "fc = obj.animation_data.action.fcurves[0]\n"
            "fc.modifiers.new('NOISE')\n"
            "fc.modifiers.new(type='CYCLES')\n"
            "dyn_name = 'OC' + 'EAN'\n"
            "mat = bpy.data.materials.new(dyn_name)\n"
            "col = bpy.data.collections.new('FL' + 'UID')\n"
            "img = bpy.data.images.new(f'tex_{dyn_name}', 4, 4)\n"
            "mesh = bpy.data.meshes.new(dyn_name)\n"
            "result = (cnt, has_bev, mat.name, col.name, img.name, mesh.name, ok_b)\n"
        )
        validate_code(benign)


class TestSafeModeIter12Autopack:
    """Iteration 12 defense-in-depth: block all writes to BlendData.use_autopack."""

    @pytest.mark.parametrize(
        "code",
        [
            "import bpy\nbpy.data.use_autopack = True\n",
            "import bpy\nd = bpy.data\nd.use_autopack = True\n",
            "from bpy import data\ndata.use_autopack = True\n",
            "import bpy\nbpy.data.use_autopack |= True\n",
            "import bpy\nbpy.data.use_autopack: bool = True\n",
            "import bpy\ndel bpy.data.use_autopack\n",
            "import bpy\nfor bpy.data.use_autopack in [True]:\n    pass\n",
            "import bpy\nbpy.data.images.foreach_set('use_autopack', [True])\n",
            "import bpy\nbpy.data.\uff55\uff53\uff45_\uff41\uff55\uff54\uff4f\uff50\uff41\uff43\uff4b = True\n",
        ],
    )
    def test_iter12_use_autopack_mutations_rejected(self, code: str) -> None:
        with pytest.raises(SandboxViolation) as exc_info:
            validate_code(code)
        assert exc_info.value.line is not None and exc_info.value.line >= 1

    def test_iter12_use_autopack_readonly_and_benign_pack_preserved(self) -> None:
        validate_code(
            "import bpy\n"
            "ap = bpy.data.use_autopack\n"
            "img = bpy.data.images.new('ProcTex', 4, 4)\n"
            "img.pack()\n"
            "result = (ap, img.name)\n"
        )
