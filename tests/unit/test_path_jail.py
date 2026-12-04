"""Unit tests for canonical realpath+commonpath artifact PathJail (`mcp_server/path_jail.py`)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from mcp_server.path_jail import PathJail, PathViolation, resolve_jailed_path, sha256_file


class TestPathJailValid:
    def test_valid_relative_and_nested_paths(self, tmp_path: Path) -> None:
        jail = PathJail(tmp_path / "artifacts")
        jail.ensure_root()

        p1 = jail.resolve("preview.png", allowed_extensions={".png"})
        assert p1 == (jail.root / "preview.png")

        p2 = jail.resolve("renders/hero_s19.png", allowed_extensions={".png"}, create_parents=True)
        assert p2 == (jail.root / "renders" / "hero_s19.png")
        assert p2.parent.is_dir()
        assert jail.relative_posix(p2) == "renders/hero_s19.png"

        p3 = jail.resolve("./renders/ok.glb", allowed_extensions={".glb"})
        assert p3 == (jail.root / "renders" / "ok.glb")

        # Canonical absolute path strictly inside jail is permitted
        abs_inside = str(jail.root / "neon_elements_lab.blend")
        p4 = jail.resolve(abs_inside, allowed_extensions={".blend"})
        assert p4 == jail.root / "neon_elements_lab.blend"


class TestPathJailRejections:
    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            ".",
            "..",
            "../outside.png",
            "../../etc/passwd",
            "renders/../../escape.glb",
            "sub/../ok.glb",
            "..\\outside.png",
            "/etc/passwd",
            "/tmp/escape.blend",
            "C:\\Windows\\System32\\evil.png",
            "\\\\server\\share\\evil.png",
            "//server/share/evil.png",
            "foo\x00.png",
            "foo\nbar.png",
            "foo\rbar.png",
        ],
    )
    def test_traversal_absolute_and_control_chars_rejected(
        self, tmp_path: Path, bad_path: str
    ) -> None:
        jail_dir = tmp_path / "artifacts"
        jail_dir.mkdir()
        with pytest.raises(PathViolation) as exc_info:
            resolve_jailed_path(bad_path, root=jail_dir)
        assert exc_info.value.to_dict()["error_code"] == "PATH_VIOLATION"

    def test_sibling_prefix_attack_rejected(self, tmp_path: Path) -> None:
        jail_dir = tmp_path / "artifacts"
        sibling_dir = tmp_path / "artifacts_evil"
        jail_dir.mkdir()
        sibling_dir.mkdir()
        target = sibling_dir / "secret.png"
        target.write_bytes(b"evil")

        with pytest.raises(PathViolation):
            resolve_jailed_path(str(target), root=jail_dir)

    def test_existing_dangling_and_parent_symlink_escapes_rejected(
        self, tmp_path: Path
    ) -> None:
        jail_dir = tmp_path / "artifacts"
        outside_dir = tmp_path / "outside"
        jail_dir.mkdir()
        outside_dir.mkdir()

        outside_file = outside_dir / "secret.png"
        outside_file.write_bytes(b"top-secret")

        # 1. Existing symlink pointing outside
        link_existing = jail_dir / "link_existing.png"
        os.symlink(outside_file, link_existing)
        with pytest.raises(PathViolation) as e1:
            resolve_jailed_path("link_existing.png", root=jail_dir)
        assert e1.value.reason == "SYMLINK_ESCAPE"

        # 2. Dangling symlink pointing to non-existent file outside
        link_dangling = jail_dir / "link_dangling.png"
        os.symlink(outside_dir / "not_created_yet.png", link_dangling)
        with pytest.raises(PathViolation) as e2:
            resolve_jailed_path("link_dangling.png", root=jail_dir, create_parents=True)
        assert e2.value.reason == "SYMLINK_ESCAPE"

        # 3. Parent directory symlink pointing outside
        link_dir = jail_dir / "escape_dir"
        os.symlink(outside_dir, link_dir)
        with pytest.raises(PathViolation) as e3:
            resolve_jailed_path("escape_dir/sub/new.png", root=jail_dir, create_parents=True)
        assert e3.value.reason == "SYMLINK_ESCAPE"

        # 4. Internal symlink rejected as write target when create_parents=True
        internal_target = jail_dir / "real.png"
        internal_target.write_bytes(b"ok")
        internal_link = jail_dir / "internal_link.png"
        os.symlink(internal_target, internal_link)
        with pytest.raises(PathViolation) as e4:
            resolve_jailed_path("internal_link.png", root=jail_dir, create_parents=True)
        assert e4.value.reason == "SYMLINK_TARGET"

    def test_extension_and_existence_checks(self, tmp_path: Path) -> None:
        jail = PathJail(tmp_path / "artifacts")
        jail.ensure_root()

        with pytest.raises(PathViolation) as e1:
            jail.resolve("scene.exe", allowed_extensions={".glb", ".blend"})
        assert e1.value.reason == "DISALLOWED_EXTENSION"

        with pytest.raises(PathViolation) as e2:
            jail.resolve("missing.png", allowed_extensions={".png"}, must_exist=True)
        assert e2.value.reason == "NOT_FOUND"

    def test_sha256_and_list_artifacts_skips_escaping_symlinks(self, tmp_path: Path) -> None:
        jail = PathJail(tmp_path / "artifacts")
        jail.ensure_root()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_bytes(b"do-not-expose")

        good = jail.root / "renders" / "hero.png"
        good.parent.mkdir(parents=True)
        content = b"\x89PNG\r\n\x1a\nFAKE_PAYLOAD"
        good.write_bytes(content)

        os.symlink(outside / "secret.txt", jail.root / "escaped_file.txt")
        os.symlink(outside, jail.root / "escaped_dir")

        assert sha256_file(good) == hashlib.sha256(content).hexdigest()

        listed = jail.list_artifacts(compute_sha256=True)
        assert len(listed) == 1
        assert listed[0]["relative_path"] == "renders/hero.png"
        assert listed[0]["url"] == "/artifacts/renders/hero.png"
        assert listed[0]["bytes"] == len(content)
        assert listed[0]["sha256"] == hashlib.sha256(content).hexdigest()

    def test_iter2_path_jail_edge_hardening(self, tmp_path: Path) -> None:
        # 1. Backslash separator directly rejected with BACKSLASH_SEPARATOR
        jail_dir = tmp_path / "artifacts"
        jail_dir.mkdir()
        with pytest.raises(PathViolation) as e_bs:
            resolve_jailed_path("sub\\file.png", root=jail_dir)
        assert e_bs.value.reason == "BACKSLASH_SEPARATOR"

        # 2. allow_dir=False rejects existing subdirectories, trailing /, and /.
        renders_dir = jail_dir / "renders"
        renders_dir.mkdir()
        (renders_dir / "inside.png").write_bytes(b"ok")
        for dir_input in ("renders", "renders/.", "renders/"):
            with pytest.raises(PathViolation) as e_dir:
                resolve_jailed_path(dir_input, root=jail_dir, allow_dir=False)
            assert e_dir.value.reason == "DIRECTORY_NOT_ALLOWED"

        # 3. Trailing-slash symlink target bypass rejected with SYMLINK_TARGET
        alias = jail_dir / "alias.png"
        os.symlink(renders_dir / "inside.png", alias)
        with pytest.raises(PathViolation) as e_slash_link:
            resolve_jailed_path(
                "alias.png/",
                root=jail_dir,
                allowed_extensions={".png"},
                create_parents=True,
            )
        assert e_slash_link.value.reason == "SYMLINK_TARGET"

        # Intermediate internal symlink directory rejected when create_parents=True
        link_sub = jail_dir / "link_renders"
        os.symlink(renders_dir, link_sub)
        with pytest.raises(PathViolation) as e_mid_link:
            resolve_jailed_path(
                "link_renders/new.png",
                root=jail_dir,
                allowed_extensions={".png"},
                create_parents=True,
            )
        assert e_mid_link.value.reason == "SYMLINK_TARGET"

        # 4. Symlink loops cleanly raise PathViolation (never FileExistsError)
        os.symlink(jail_dir / "loop_b", jail_dir / "loop_a")
        os.symlink(jail_dir / "loop_a", jail_dir / "loop_b")
        for cp in (False, True):
            with pytest.raises(PathViolation) as e_loop:
                resolve_jailed_path("loop_a/out.png", root=jail_dir, create_parents=cp)
            assert e_loop.value.reason == "SYMLINK_LOOP"

        # 5. Zero side-effect jail creation when rejecting /etc/passwd with create_parents=True
        uncreated_jail = tmp_path / "never_created_artifacts"
        assert not uncreated_jail.exists()
        with pytest.raises(PathViolation) as e_etc:
            resolve_jailed_path("/etc/passwd", root=uncreated_jail, create_parents=True)
        assert e_etc.value.reason == "ABSOLUTE_OUTSIDE_JAIL"
        assert not uncreated_jail.exists()

        # 6. list_artifacts() skips internal symlinks (no duplicates and no loop crash)
        jail = PathJail(jail_dir)
        listed = jail.list_artifacts(compute_sha256=False)
        rel_paths = [item["relative_path"] for item in listed]
        assert rel_paths == ["renders/inside.png"]


class TestCommandRegistrySymlinkConfinement:
    """Pure-stdlib unit tests for Iteration 8 whole-directory symlink confinement helpers
    in `blender_addon/command_registry.py` (imported outside Blender without `bpy`)."""

    def test_is_safe_export_filename_direct_candidate_ext_and_eloop(self, tmp_path: Path) -> None:
        from blender_addon.command_registry import _is_safe_export_filename

        out_dir = tmp_path / "exports"
        outside = tmp_path / "outside"
        out_dir.mkdir()
        outside.mkdir()
        real_out = os.path.realpath(out_dir)

        # Benign names pass cleanly
        for ok_name in ("ColTex", "ColTex.png", "Render Result", "Viewer Node", "tex_<UDIM>.png"):
            assert _is_safe_export_filename(ok_name, real_out) is True

        # Control chars / traversal rejected
        for bad_name in ("", " ", ".", "..", "../a", "a/b", "a\\b", "a\x00b", "a\rb", "a\nb", "a..b"):
            assert _is_safe_export_filename(bad_name, real_out) is False

        # Direct candidate .exr & .jpeg symlinks pointing outside rejected
        os.symlink(outside / "pwn.exr", out_dir / "tex_direct.exr")
        os.symlink(outside / "pwn.jpeg", out_dir / "tex_direct.jpeg")
        assert _is_safe_export_filename("tex_direct.exr", real_out) is False
        assert _is_safe_export_filename("tex_direct.jpeg", real_out) is False

        # Symlink loop (ELOOP) on probe filename rejected
        os.symlink(out_dir / "loop_b.png", out_dir / "loop_a.png")
        os.symlink(out_dir / "loop_a.png", out_dir / "loop_b.png")
        assert _is_safe_export_filename("loop_a", real_out) is False
        assert _is_safe_export_filename("loop_a.png", real_out) is False

    def test_assert_no_escaping_symlinks_in_dir_all_modes(self, tmp_path: Path) -> None:
        from blender_addon.command_registry import (
            CommandError,
            _assert_no_escaping_symlinks_in_dir,
        )
        from blender_addon.protocol import ERROR_SANDBOX_VIOLATION

        outside = tmp_path / "outside"
        outside.mkdir()
        ext_file = outside / "secret.png"
        ext_file.write_bytes(b"secret")

        # 1. Clean directory passes both reject_all_symlinks=False and True
        clean_dir = tmp_path / "clean"
        clean_dir.mkdir()
        (clean_dir / "normal.png").write_bytes(b"ok")
        (clean_dir / "sub").mkdir()
        _assert_no_escaping_symlinks_in_dir(str(clean_dir), str(clean_dir), reject_all_symlinks=False)
        _assert_no_escaping_symlinks_in_dir(str(clean_dir), str(clean_dir), reject_all_symlinks=True)

        # 2. Internal symlink: allowed when reject_all_symlinks=False, rejected when True
        internal_dir = tmp_path / "internal_sym"
        internal_dir.mkdir()
        (internal_dir / "target.png").write_bytes(b"ok")
        os.symlink(internal_dir / "target.png", internal_dir / "alias.png")
        _assert_no_escaping_symlinks_in_dir(str(internal_dir), str(internal_dir), reject_all_symlinks=False)
        with pytest.raises(CommandError) as exc_int:
            _assert_no_escaping_symlinks_in_dir(str(internal_dir), str(internal_dir), reject_all_symlinks=True)
        assert exc_int.value.error_code == ERROR_SANDBOX_VIOLATION

        # 3. Live external file symlink -> rejected in both modes
        live_dir = tmp_path / "live_esc"
        live_dir.mkdir()
        os.symlink(ext_file, live_dir / "ColTex-1.png")
        for reject_all in (False, True):
            with pytest.raises(CommandError) as exc:
                _assert_no_escaping_symlinks_in_dir(str(live_dir), str(live_dir), reject_all_symlinks=reject_all)
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 4. Dangling external file symlink -> rejected in both modes
        dangling_dir = tmp_path / "dangling_esc"
        dangling_dir.mkdir()
        os.symlink(outside / "not_created.blend", dangling_dir / "scene.blend@")
        for reject_all in (False, True):
            with pytest.raises(CommandError) as exc:
                _assert_no_escaping_symlinks_in_dir(str(dangling_dir), str(dangling_dir), reject_all_symlinks=reject_all)
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 5. Relative escaping symlink -> rejected in both modes
        rel_dir = tmp_path / "rel_esc"
        rel_dir.mkdir()
        os.symlink("../outside/secret.png", rel_dir / "rel_link.png")
        for reject_all in (False, True):
            with pytest.raises(CommandError) as exc:
                _assert_no_escaping_symlinks_in_dir(str(rel_dir), str(rel_dir), reject_all_symlinks=reject_all)
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 6. Symlinked subdirectory pointing outside -> rejected in both modes
        subdir_esc = tmp_path / "subdir_esc"
        subdir_esc.mkdir()
        os.symlink(outside, subdir_esc / "ext_sub")
        for reject_all in (False, True):
            with pytest.raises(CommandError) as exc:
                _assert_no_escaping_symlinks_in_dir(str(subdir_esc), str(subdir_esc), reject_all_symlinks=reject_all)
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 7. Symlink loop (ELOOP) -> rejected in both modes
        loop_dir = tmp_path / "loop_esc"
        loop_dir.mkdir()
        os.symlink(loop_dir / "b", loop_dir / "a")
        os.symlink(loop_dir / "a", loop_dir / "b")
        for reject_all in (False, True):
            with pytest.raises(CommandError) as exc:
                _assert_no_escaping_symlinks_in_dir(str(loop_dir), str(loop_dir), reject_all_symlinks=reject_all)
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

    def test_assert_safe_output_path_pre_mkdir_blocks_symlink_parents_and_loops(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from blender_addon.command_registry import (
            CommandError,
            _assert_safe_output_path_pre_mkdir,
        )
        from blender_addon.protocol import ERROR_SANDBOX_VIOLATION

        artifacts = tmp_path / "artifacts"
        outside = tmp_path / "outside"
        artifacts.mkdir()
        outside.mkdir()
        monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", str(artifacts))

        # Symlinked intermediate parent directory -> rejected BEFORE makedirs creates nested dir outside
        os.symlink(outside, artifacts / "escape_parent")
        with pytest.raises(CommandError) as exc_parent:
            _assert_safe_output_path_pre_mkdir(
                str(artifacts / "escape_parent" / "nested_new" / "out.glb"), "glb export"
            )
        assert exc_parent.value.error_code == ERROR_SANDBOX_VIOLATION
        assert not (outside / "nested_new").exists()

        # Direct symlink target -> rejected
        os.symlink(outside / "target.png", artifacts / "direct_link.png")
        with pytest.raises(CommandError) as exc_target:
            _assert_safe_output_path_pre_mkdir(str(artifacts / "direct_link.png"), "render output")
        assert exc_target.value.error_code == ERROR_SANDBOX_VIOLATION

        # Control chars -> rejected
        for bad_out in (f"{artifacts}/a\x00.png", f"{artifacts}/a\n.png", f"{artifacts}/a\r.png"):
            with pytest.raises(CommandError) as exc_ctrl:
                _assert_safe_output_path_pre_mkdir(bad_out, "render output")
            assert exc_ctrl.value.error_code == ERROR_SANDBOX_VIOLATION

        # Valid path inside artifacts passes cleanly
        abs_out, out_dir = _assert_safe_output_path_pre_mkdir(
            str(artifacts / "exports" / "ok.glb"), "glb export"
        )
        assert abs_out == str(artifacts / "exports" / "ok.glb")
        assert out_dir == str(artifacts / "exports")


class TestCommandRegistryAnimationGuardMockFallback:
    """Pure-Python unit tests for Iteration 10 `_iter_all_anim_owners` and `_guard_simulation_disk_caches`
    fallback paths when `bpy.data.all_ids` and `path_resolve()` are absent."""

    def test_mock_fallback_enumerates_embedded_owners_fails_closed_and_restores_exact_state(self) -> None:
        from types import SimpleNamespace

        from blender_addon.command_registry import (
            _guard_simulation_disk_caches,
            _iter_all_anim_owners,
        )

        # Build a mock Blender scene without `all_ids` and without `path_resolve()`
        mod_bevel = SimpleNamespace(name="BenignBevel", type="BEVEL", show_viewport=True, show_render=True)
        mod_fluid = SimpleNamespace(
            name="HostileFluid",
            type="FLUID",
            show_viewport=True,
            show_render=True,
            domain_settings=SimpleNamespace(export_manta_script=True),
        )
        fc_benign_name = SimpleNamespace(data_path='modifiers["BenignBevel"].show_viewport', mute=False)
        fc_hostile_name = SimpleNamespace(data_path='modifiers["HostileFluid"].show_viewport', mute=False)
        fc_hostile_idx = SimpleNamespace(data_path="modifiers[1].show_render", mute=False)
        fc_active = SimpleNamespace(data_path="modifiers.active.show_viewport", mute=False)
        fc_cross = SimpleNamespace(data_path='parent.modifiers[0].show_viewport', mute=False)
        fc_premute = SimpleNamespace(data_path="modifiers.active.show_render", mute=True)

        # Action exposed BOTH in bpy.data.actions AND via NLA strip (tests deduplicated restore!)
        act = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    strips=[
                        SimpleNamespace(
                            channelbags=[
                                SimpleNamespace(
                                    slot_handle=0,
                                    fcurves=[
                                        fc_benign_name,
                                        fc_hostile_name,
                                        fc_hostile_idx,
                                        fc_active,
                                        fc_cross,
                                        fc_premute,
                                    ],
                                )
                            ]
                        )
                    ]
                )
            ],
            fcurves=[fc_hostile_name],  # intentional duplicate reference
        )

        # Embedded Material.node_tree driver & Camera driver (outside old 4 collections!)
        drv_cam = SimpleNamespace(data_path="dof.focus_object.modifiers[1].show_viewport", mute=False)
        drv_mat_nt = SimpleNamespace(
            data_path='nodes["Texture Coordinate"].object.modifiers[1].show_render', mute=False
        )
        drv_benign = SimpleNamespace(data_path='modifiers["BenignBevel"].show_render', mute=False)
        drv_token = SimpleNamespace(data_path="render.use_multiview", mute=False)

        cam = SimpleNamespace(animation_data=SimpleNamespace(action=None, nla_tracks=[], drivers=[drv_cam]))
        nested_nt = SimpleNamespace(
            animation_data=SimpleNamespace(action=None, nla_tracks=[], drivers=[drv_mat_nt]),
            nodes=[],
        )
        mat_nt = SimpleNamespace(
            animation_data=None,
            nodes=[SimpleNamespace(node_tree=nested_nt)],
        )
        mat = SimpleNamespace(node_tree=mat_nt, animation_data=None)

        obj = SimpleNamespace(
            modifiers=[mod_bevel, mod_fluid],
            animation_data=SimpleNamespace(
                action=act,
                nla_tracks=[SimpleNamespace(strips=[SimpleNamespace(action=act, strips=[])])],
                drivers=[drv_benign],
            ),
        )
        scene = SimpleNamespace(
            rigidbody_world=None,
            animation_data=SimpleNamespace(action=None, nla_tracks=[], drivers=[drv_token]),
        )
        mock_bpy = SimpleNamespace(
            data=SimpleNamespace(
                objects=[obj],
                scenes=[scene],
                cameras=[cam],
                materials=[mat],
                actions=[act],
            )
        )

        owners = _iter_all_anim_owners(mock_bpy)
        owner_ids = {id(o) for o in owners}
        assert id(cam) in owner_ids
        assert id(mat_nt) in owner_ids
        assert id(nested_nt) in owner_ids

        with _guard_simulation_disk_caches(mock_bpy):
            # Modifiers
            assert mod_bevel.show_viewport is True
            assert mod_bevel.show_render is True
            assert mod_fluid.show_viewport is False
            assert mod_fluid.show_render is False
            assert mod_fluid.domain_settings.export_manta_script is False
            # FCurves
            assert fc_benign_name.mute is False
            assert fc_hostile_name.mute is True
            assert fc_hostile_idx.mute is True
            assert fc_active.mute is True
            assert fc_cross.mute is True
            assert fc_premute.mute is True
            # Drivers across Camera, nested embedded Material.node_tree, Scene, and Object
            assert drv_cam.mute is True
            assert drv_mat_nt.mute is True
            assert drv_token.mute is True
            assert drv_benign.mute is False

        # Exact restoration (including pre-muted fc_premute staying True and duplicates restored cleanly)
        assert mod_fluid.show_viewport is True
        assert mod_fluid.show_render is True
        assert mod_fluid.domain_settings.export_manta_script is True
        assert fc_benign_name.mute is False
        assert fc_hostile_name.mute is False
        assert fc_hostile_idx.mute is False
        assert fc_active.mute is False
        assert fc_cross.mute is False
        assert fc_premute.mute is True
        assert drv_cam.mute is False
        assert drv_mat_nt.mute is False
        assert drv_token.mute is False
        assert drv_benign.mute is False

    def test_iter11_parse_direct_single_modifier_path_and_rna_segments(self) -> None:
        from blender_addon.command_registry import (
            _is_direct_single_modifier_path,
            _iter_mod_suffixes,
            _iter_rna_attr_segments,
            _parse_direct_single_modifier_path,
        )

        # 11 valid single-modifier direct paths (torture quotes/escapes/indices)
        valid_cases: list[tuple[str, str | int]] = [
            ('modifiers["a]b[0]"]', "a]b[0]"),
            ('modifiers["a\\"b"]', 'a"b'),
            ('modifiers["a\\\\b"]', "a\\b"),
            ('modifiers["a\\\\"]', "a\\"),
            ('modifiers["a\\\\\\"b"]', 'a\\"b'),
            ("modifiers['a\\'b']", "a'b"),
            ("modifiers[0]", 0),
            ("modifiers[-1]", -1),
            ("modifiers[+0]", 0),
            ('modifiers[""]', ""),
            ('modifiers["x.modifiers[0]"]', "x.modifiers[0]"),
        ]
        for path, expected_key in valid_cases:
            ok, key = _parse_direct_single_modifier_path(path)
            assert ok is True, f"Expected valid direct modifier path: {path!r}"
            assert key == expected_key, f"Parsed key mismatch for {path!r}: got {key!r}"
            assert _is_direct_single_modifier_path(path) is True

        # 14 compound / active / malformed paths that MUST return (False, None) and fail closed
        invalid_cases = [
            'modifiers["Mir"].mirror_object.modifiers.active',
            'modifiers["Mir"].mirror_object.particle_systems[0].cloth',
            'modifiers["Mir"].mirror_object.particle_systems["PS"]',
            'modifiers["Sub"].id_data.modifiers.active',
            "modifiers[0].foo",
            "modifiers[0].bar[0]",
            "modifiers.active",
            'modifiers["unclosed',
            'modifiers["a\\"]',
            "modifiers[0] ",
            "modifiers[²]",
            'objects["Dom"].modifiers[0]',
            "modifiers[]",
            "modifiers[-]",
        ]
        for path in invalid_cases:
            ok, key = _parse_direct_single_modifier_path(path)
            assert ok is False, f"Expected compound/malformed path rejected: {path!r}"
            assert key is None
            assert _is_direct_single_modifier_path(path) is False

        # Quote/escape-aware RNA attribute segment scanner
        assert _iter_rna_attr_segments("animation_data.drivers[0].mute") == [
            "animation_data",
            "drivers",
            "mute",
        ]
        assert _iter_rna_attr_segments(
            'objects["animation_data"].modifiers["drivers"].show_viewport'
        ) == ["objects", "modifiers", "show_viewport"]
        assert _iter_rna_attr_segments(
            'objects["a\\"animation_data\\""].modifiers["b\\\\drivers"].show_render'
        ) == ["objects", "modifiers", "show_render"]
        assert _iter_rna_attr_segments(
            "animation_data . nla_tracks[0].strips[0].action_slot_handle"
        ) == ["animation_data", "nla_tracks", "strips", "action_slot_handle"]
        assert _iter_rna_attr_segments('constraints["ActCon"].action.frame_range') == [
            "constraints",
            "action",
            "frame_range",
        ]

        # Symmetrical modifier & hair-cloth suffixes
        assert "modifiers.active" in _iter_mod_suffixes(
            'modifiers["Mir"].mirror_object.modifiers.active'
        )
        assert "particle_systems[0].cloth" in _iter_mod_suffixes(
            'modifiers["Mir"].mirror_object.particle_systems[0].cloth'
        )
        assert "particle_systems.active.cloth" in _iter_mod_suffixes(
            'modifiers["Mir"].mirror_object.particle_systems.active.cloth'
        )
        assert _iter_mod_suffixes('modifiers["my modifiers[0]"]') == [
            'modifiers["my modifiers[0]"]'
        ]

    def test_iter11_meta_animation_zero_physics_tweak_osl_order_and_exception_restore(
        self,
    ) -> None:
        from types import SimpleNamespace

        from blender_addon.command_registry import _guard_simulation_disk_caches

        # Track attribute write order on a meta-driver to prove data_path restores BEFORE mute!
        class TrackingCurve:
            def __init__(self, data_path: str, mute: bool = False) -> None:
                object.__setattr__(self, "events", [])
                object.__setattr__(self, "data_path", data_path)
                object.__setattr__(self, "mute", mute)

            def __setattr__(self, name: str, value: object) -> None:
                if name in ("data_path", "mute"):
                    self.events.append((name, value))
                object.__setattr__(self, name, value)

        # 1. Zero-physics scene (guarded_mod_ptrs is EMPTY!): Scene.render.use_multiview + meta unmuter
        drv_mv = TrackingCurve("render.use_multiview", mute=False)
        drv_meta_unm = TrackingCurve("animation_data.drivers[0].mute", mute=False)
        drv_premute_slot = TrackingCurve("animation_data.action_slot_handle", mute=True)
        fc_zero_phys_meta = TrackingCurve("animation_data.drivers[0].mute", mute=False)
        fc_benign_loc = TrackingCurve("location", mute=False)
        act_zero = SimpleNamespace(layers=[], fcurves=[fc_zero_phys_meta, fc_benign_loc])
        vl_calls: list[int] = []
        sc_zero = SimpleNamespace(
            rigidbody_world=None,
            cycles=SimpleNamespace(shading_system=True),
            animation_data=SimpleNamespace(
                action=act_zero,
                action_slot_handle=0,
                nla_tracks=[],
                drivers=[drv_mv, drv_meta_unm, drv_premute_slot],
            ),
        )
        cam_osl = SimpleNamespace(custom_mode="EXTERNAL", animation_data=None)
        mock_zero_bpy = SimpleNamespace(
            data=SimpleNamespace(
                objects=[],
                scenes=[sc_zero],
                cameras=[cam_osl],
                actions=[act_zero],
            ),
            context=SimpleNamespace(
                scene=sc_zero,
                view_layer=SimpleNamespace(update=lambda: vl_calls.append(1)),
            ),
        )

        # Normal exit with clear_meta_driver_paths=True
        with _guard_simulation_disk_caches(mock_zero_bpy):
            assert sc_zero.cycles.shading_system is False
            assert cam_osl.custom_mode == "INTERNAL"
            # Non-meta driver keeps data_path intact, mute=True
            assert drv_mv.mute is True
            assert drv_mv.data_path == "render.use_multiview"
            # Meta driver/FCurve muted AND data_path blanked (even pre-muted slot driver!)
            assert drv_meta_unm.mute is True
            assert drv_meta_unm.data_path == ""
            assert drv_premute_slot.mute is True
            assert drv_premute_slot.data_path == ""
            assert fc_zero_phys_meta.mute is True
            assert fc_zero_phys_meta.data_path == ""
            assert fc_benign_loc.mute is False
            assert len(vl_calls) == 1

        # Exact restoration & ordering proof (data_path restored BEFORE mute!)
        assert sc_zero.cycles.shading_system is True
        assert cam_osl.custom_mode == "EXTERNAL"
        assert drv_mv.mute is False and drv_mv.data_path == "render.use_multiview"
        assert drv_meta_unm.mute is False and drv_meta_unm.data_path == "animation_data.drivers[0].mute"
        assert drv_premute_slot.mute is True and drv_premute_slot.data_path == "animation_data.action_slot_handle"
        assert fc_zero_phys_meta.mute is False and fc_zero_phys_meta.data_path == "animation_data.drivers[0].mute"
        assert drv_meta_unm.events == [
            ("mute", True),
            ("data_path", ""),
            ("data_path", "animation_data.drivers[0].mute"),
            ("mute", False),
        ]

        # clear_meta_driver_paths=False (used by export_scene("blend")): mutes WITHOUT blanking data_path
        vl_calls.clear()
        with _guard_simulation_disk_caches(mock_zero_bpy, clear_meta_driver_paths=False):
            assert drv_meta_unm.mute is True
            assert drv_meta_unm.data_path == "animation_data.drivers[0].mute"
            assert fc_zero_phys_meta.mute is True
            assert fc_zero_phys_meta.data_path == "animation_data.drivers[0].mute"
            assert len(vl_calls) == 0
        assert drv_meta_unm.mute is False
        assert fc_zero_phys_meta.mute is False

        # 2. Full mock with path_resolve(), action_tweak_storage, ActionConstraint, benign .mute,
        #    torture names, compound paths, OSL/CPU-contract tokens, and exception restoration.
        class Constraint:
            pass

        class ShapeKey:
            pass

        class ShaderNodeEmission:
            pass

        class BoneCollection:
            pass

        class FCurve:
            pass

        class NlaTrack:
            pass

        mod_benign_anim_name = SimpleNamespace(
            name="animation_data", type="BEVEL", show_viewport=True, show_render=True
        )
        mod_benign_drv_name = SimpleNamespace(
            name="drivers", type="BEVEL", show_viewport=True, show_render=True
        )
        mod_esc_fluid = SimpleNamespace(
            name='a"b\\c',
            type="FLUID",
            show_viewport=True,
            show_render=True,
            domain_settings=SimpleNamespace(export_manta_script=True),
        )

        # Mock owner supporting path_resolve for benign vs meta struct resolution
        resolved_map: dict[str, object] = {
            'constraints["CL"]': Constraint(),
            'key_blocks["K1"]': ShapeKey(),
            'nodes["Emit"]': ShaderNodeEmission(),
            'data.collections["Bones"]': BoneCollection(),
            'nodes["FileOut"]': SimpleNamespace(bl_idname="CompositorNodeOutputFile"),
            "custom_fcurve_alias": FCurve(),
            "custom_track_alias": NlaTrack(),
            'modifiers["animation_data"]': mod_benign_anim_name,
            'modifiers["drivers"]': mod_benign_drv_name,
            'modifiers["a\\"b\\\\c"]': mod_esc_fluid,
        }

        class ResolvableOwner:
            def __init__(self, modifiers, animation_data, constraints=(), pose=None) -> None:
                self.modifiers = modifiers
                self.animation_data = animation_data
                self.constraints = constraints
                self.pose = pose

            def path_resolve(self, p: str) -> object:
                if p in resolved_map:
                    return resolved_map[p]
                raise ValueError(p)

        fc_tweak_hostile = SimpleNamespace(data_path='modifiers["a\\"b\\\\c"].show_viewport', mute=False)
        act_tweak = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    strips=[
                        SimpleNamespace(
                            channelbags=[SimpleNamespace(slot_handle=777, fcurves=[fc_tweak_hostile])]
                        )
                    ]
                )
            ],
            fcurves=[],
        )
        fc_con_meta = SimpleNamespace(data_path="animation_data.use_tweak_mode", mute=False)
        act_con_only = SimpleNamespace(layers=[], fcurves=[fc_con_meta])
        fc_pbone_meta = SimpleNamespace(data_path="animation_data.use_nla", mute=False)
        act_pbone_only = SimpleNamespace(layers=[], fcurves=[fc_pbone_meta])

        # Meta + token + compound + benign FCurves on an orphan action
        fc_orphan_compound = SimpleNamespace(
            data_path='modifiers["Mir"].mirror_object.particle_systems["PS"].show_viewport',
            mute=False,
        )
        fc_nla_slot = SimpleNamespace(
            data_path="animation_data.nla_tracks[0].strips[0].action_slot_handle", mute=False
        )
        fc_ac_frame = SimpleNamespace(data_path='constraints["AC"].action.frame_range', mute=False)
        fc_ac_slot = SimpleNamespace(data_path='constraints["AC"].action_slot_handle', mute=False)
        fc_osl_tok = SimpleNamespace(data_path="cycles.shading_system", mute=False)
        fc_cam_tok = SimpleNamespace(data_path="custom_mode", mute=False)
        fc_cpu_tok = SimpleNamespace(data_path="render.compositor_device", mute=False)
        fc_cyc_dev_tok = SimpleNamespace(data_path="cycles.device", mute=False)
        fc_ow_tok = SimpleNamespace(data_path="render.use_overwrite", mute=False)
        act_orphan = SimpleNamespace(
            layers=[],
            fcurves=[
                fc_orphan_compound,
                fc_nla_slot,
                fc_ac_frame,
                fc_ac_slot,
                fc_osl_tok,
                fc_cam_tok,
                fc_cpu_tok,
                fc_cyc_dev_tok,
                fc_ow_tok,
            ],
        )

        # Drivers on resolvable owner testing benign vs meta .mute/.is_solo + torture names
        d_ben_con = SimpleNamespace(data_path='constraints["CL"].mute', mute=False)
        d_ben_sk = SimpleNamespace(data_path='key_blocks["K1"].mute', mute=False)
        d_ben_node = SimpleNamespace(data_path='nodes["Emit"].mute', mute=False)
        d_ben_bcol = SimpleNamespace(data_path='data.collections["Bones"].is_solo', mute=False)
        d_ben_anim_mod = SimpleNamespace(
            data_path='modifiers["animation_data"].show_viewport', mute=False
        )
        d_ben_drv_mod = SimpleNamespace(
            data_path='modifiers["drivers"].show_viewport', mute=False
        )
        d_hostile_esc = SimpleNamespace(
            data_path='modifiers["a\\"b\\\\c"].show_viewport', mute=False
        )
        d_meta_outnode = SimpleNamespace(data_path='nodes["FileOut"].mute', mute=False)
        d_meta_fc_alias = SimpleNamespace(data_path="custom_fcurve_alias.mute", mute=False)
        d_meta_tr_alias = SimpleNamespace(data_path="custom_track_alias.is_solo", mute=False)

        owner = ResolvableOwner(
            modifiers=[mod_benign_anim_name, mod_benign_drv_name, mod_esc_fluid],
            animation_data=SimpleNamespace(
                action=None,
                action_slot_handle=0,
                action_tweak_storage=act_tweak,
                action_slot_handle_tweak_storage=777,
                nla_tracks=[],
                drivers=[
                    d_ben_con,
                    d_ben_sk,
                    d_ben_node,
                    d_ben_bcol,
                    d_ben_anim_mod,
                    d_ben_drv_mod,
                    d_hostile_esc,
                    d_meta_outnode,
                    d_meta_fc_alias,
                    d_meta_tr_alias,
                ],
            ),
            constraints=[SimpleNamespace(action=act_con_only)],
            pose=SimpleNamespace(
                bones=[SimpleNamespace(constraints=[SimpleNamespace(action=act_pbone_only)])]
            ),
        )
        mock_full_bpy = SimpleNamespace(
            data=SimpleNamespace(
                objects=[owner],
                scenes=[],
                cameras=[],
                actions=[act_orphan],  # Note: act_tweak, act_con_only, act_pbone_only NOT here!
            )
        )

        # Exercise exception-path restoration too
        with pytest.raises(RuntimeError, match="boom"):
            with _guard_simulation_disk_caches(mock_full_bpy):
                assert fc_tweak_hostile.mute is True
                assert fc_con_meta.mute is True and fc_con_meta.data_path == ""
                assert fc_pbone_meta.mute is True and fc_pbone_meta.data_path == ""
                assert fc_orphan_compound.mute is True
                assert fc_nla_slot.mute is True and fc_nla_slot.data_path == ""
                assert fc_ac_frame.mute is True and fc_ac_frame.data_path == ""
                assert fc_ac_slot.mute is True and fc_ac_slot.data_path == ""
                assert fc_osl_tok.mute is True
                assert fc_cam_tok.mute is True
                assert fc_cpu_tok.mute is True
                assert fc_cyc_dev_tok.mute is True
                assert fc_ow_tok.mute is True
                # Benign .mute/.is_solo and torture-named benign modifiers preserved!
                assert d_ben_con.mute is False
                assert d_ben_sk.mute is False
                assert d_ben_node.mute is False
                assert d_ben_bcol.mute is False
                assert d_ben_anim_mod.mute is False
                assert d_ben_drv_mod.mute is False
                # Hostile escaped modifier & meta structs muted!
                assert d_hostile_esc.mute is True
                assert d_meta_outnode.mute is True and d_meta_outnode.data_path == ""
                assert d_meta_fc_alias.mute is True and d_meta_fc_alias.data_path == ""
                assert d_meta_tr_alias.mute is True and d_meta_tr_alias.data_path == ""
                raise RuntimeError("boom")

        # 100% exact restoration after exception
        assert mod_esc_fluid.show_viewport is True
        assert mod_esc_fluid.show_render is True
        assert fc_tweak_hostile.mute is False
        assert fc_con_meta.mute is False and fc_con_meta.data_path == "animation_data.use_tweak_mode"
        assert fc_pbone_meta.mute is False and fc_pbone_meta.data_path == "animation_data.use_nla"
        assert fc_nla_slot.mute is False and fc_nla_slot.data_path == (
            "animation_data.nla_tracks[0].strips[0].action_slot_handle"
        )
        assert d_meta_outnode.mute is False and d_meta_outnode.data_path == 'nodes["FileOut"].mute'
        assert d_meta_fc_alias.mute is False and d_meta_fc_alias.data_path == "custom_fcurve_alias.mute"
        assert d_meta_tr_alias.mute is False and d_meta_tr_alias.data_path == "custom_track_alias.is_solo"
        assert d_hostile_esc.mute is False

    def test_iter11_blend_export_multires_external_btx_and_vse_compositor_guards(
        self, tmp_path: Path
    ) -> None:
        from types import SimpleNamespace

        from blender_addon.command_registry import (
            CommandError,
            _assert_no_forbidden_compositor_output_nodes,
            _assert_safe_export_datablock_names,
        )
        from blender_addon.protocol import ERROR_SANDBOX_VIOLATION

        exports_dir = tmp_path / "artifacts" / "exports"
        outside_dir = tmp_path / "outside"
        exports_dir.mkdir(parents=True)
        outside_dir.mkdir(parents=True)
        out_blend = str(exports_dir / "scene.blend")

        def _make_bpy(mods, lib=None, base_dir: Path = exports_dir):
            def _abspath(fp: str, library=None) -> str:
                if fp.startswith("//"):
                    root = Path(library.filepath).parent if library is not None else base_dir
                    return str(root / fp[2:])
                return fp

            return SimpleNamespace(
                data=SimpleNamespace(
                    objects=[SimpleNamespace(modifiers=mods, library=lib)],
                    images=[],
                ),
                path=SimpleNamespace(abspath=_abspath),
            )

        # 1. Internal non-external MULTIRES passes cleanly
        _assert_safe_export_datablock_names(
            _make_bpy([SimpleNamespace(type="MULTIRES", is_external=False, filepath="")]),
            out_blend,
            "blend",
        )

        # 2. External MULTIRES strictly inside real_output_dir passes cleanly
        _assert_safe_export_datablock_names(
            _make_bpy(
                [
                    SimpleNamespace(
                        type="MULTIRES",
                        is_external=True,
                        filepath=str(exports_dir / "safe_sculpt.btx"),
                    )
                ]
            ),
            out_blend,
            "blend",
        )

        # 3. External MULTIRES escaping outside real_output_dir (absolute, control chars, empty, //../)
        for bad_mod in (
            SimpleNamespace(type="MULTIRES", is_external=True, filepath=str(outside_dir / "evil.btx")),
            SimpleNamespace(type="MULTIRES", is_external=False, filepath=str(outside_dir / "evil.btx")),
            SimpleNamespace(type="MULTIRES", is_external=True, filepath=""),
            SimpleNamespace(type="MULTIRES", is_external=True, filepath=f"{exports_dir}/a\x00.btx"),
            SimpleNamespace(type="MULTIRES", is_external=True, filepath=f"{exports_dir}/a\n.btx"),
            SimpleNamespace(type="MULTIRES", is_external=True, filepath="//../outside/evil.btx"),
        ):
            with pytest.raises(CommandError) as exc:
                _assert_safe_export_datablock_names(_make_bpy([bad_mod]), out_blend, "blend")
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 4. Linked object where library-relative resolves inside exports_dir but mainfile-relative escapes
        lib_inside = SimpleNamespace(filepath=str(exports_dir / "sub" / "lib.blend"))
        with pytest.raises(CommandError) as exc_lib:
            _assert_safe_export_datablock_names(
                _make_bpy(
                    [SimpleNamespace(type="MULTIRES", is_external=True, filepath="//../escape.btx")],
                    lib=lib_inside,
                    base_dir=outside_dir,
                ),
                out_blend,
                "blend",
            )
        assert exc_lib.value.error_code == ERROR_SANDBOX_VIOLATION

        # 5. VSE strip node_group and strip modifier node_group CompositorNodeOutputFile detection
        bad_tree = SimpleNamespace(
            bl_idname="CompositorNodeTree",
            nodes=[SimpleNamespace(bl_idname="CompositorNodeOutputFile", type="OUTPUT_FILE")],
        )
        bpy_strip_ng = SimpleNamespace(
            data=SimpleNamespace(
                node_groups=[],
                scenes=[
                    SimpleNamespace(
                        compositing_node_group=None,
                        node_tree=None,
                        sequence_editor=SimpleNamespace(
                            strips_all=[SimpleNamespace(node_group=bad_tree, modifiers=[])]
                        ),
                    )
                ],
            )
        )
        with pytest.raises(CommandError) as exc_vse1:
            _assert_no_forbidden_compositor_output_nodes(bpy_strip_ng)
        assert exc_vse1.value.error_code == ERROR_SANDBOX_VIOLATION

        bpy_smod_ng = SimpleNamespace(
            data=SimpleNamespace(
                node_groups=[],
                scenes=[
                    SimpleNamespace(
                        compositing_node_group=None,
                        node_tree=None,
                        sequence_editor=SimpleNamespace(
                            strips_all=[
                                SimpleNamespace(
                                    node_group=None,
                                    modifiers=[SimpleNamespace(node_group=bad_tree)],
                                )
                            ]
                        ),
                    )
                ],
            )
        )
        with pytest.raises(CommandError) as exc_vse2:
            _assert_no_forbidden_compositor_output_nodes(bpy_smod_ng)
        assert exc_vse2.value.error_code == ERROR_SANDBOX_VIOLATION

    def test_iter12_multires_file_path_foreach_obj_data_library_and_override_ref(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fix 1: Mesh-level CustomData.external (.btx) via file_path_foreach + obj.data.library + override_library."""
        from types import SimpleNamespace

        from blender_addon.command_registry import (
            CommandError,
            _assert_safe_export_datablock_names,
        )
        from blender_addon.protocol import ERROR_SANDBOX_VIOLATION

        artifacts_dir = tmp_path / "artifacts"
        exports_dir = artifacts_dir / "exports"
        outside_dir = tmp_path / "outside"
        outside_lib_dir = tmp_path / "outside_lib"
        exports_dir.mkdir(parents=True)
        outside_dir.mkdir(parents=True)
        outside_lib_dir.mkdir(parents=True)
        monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", str(artifacts_dir))

        out_blend = str(exports_dir / "scene.blend")
        out_glb = str(exports_dir / "scene.glb")
        out_gltf = str(exports_dir / "scene.gltf")

        class Mesh:
            def __init__(self, name: str, library=None, override_library=None):
                self.name = name
                self.library = library
                self.override_library = override_library
                self.bl_rna = SimpleNamespace(identifier="Mesh")

        class ImageBlock:
            def __init__(self, name: str):
                self.name = name
                self.library = None
                self.bl_rna = SimpleNamespace(identifier="Image")

        def _make_bpy(objects, foreach_entries=(), base_dir: Path = exports_dir):
            def _abspath(fp: str, library=None) -> str:
                if fp.startswith("//"):
                    root = Path(library.filepath).parent if library is not None else base_dir
                    return str(root / fp[2:])
                return fp

            def _file_path_foreach(cb):
                for entry in foreach_entries:
                    cb(*entry)

            return SimpleNamespace(
                data=SimpleNamespace(
                    objects=objects,
                    images=[],
                    file_path_foreach=_file_path_foreach,
                ),
                path=SimpleNamespace(abspath=_abspath),
            )

        # 1. Orphan Mesh (0 Objects) with outside .btx rejected across blend/glb/gltf
        orphan_mesh = Mesh("OrphanCube")
        for out_p, fmt in ((out_blend, "blend"), (out_glb, "glb"), (out_gltf, "gltf")):
            with pytest.raises(CommandError) as exc:
                _assert_safe_export_datablock_names(
                    _make_bpy([], foreach_entries=[(orphan_mesh, str(outside_dir / "orphan.btx"), None)]),
                    out_p,
                    fmt,
                )
            assert exc.value.error_code == ERROR_SANDBOX_VIOLATION

        # 2. Plain Object (0 modifiers) + Mesh with //../outside/plain.btx rejected
        plain_obj = SimpleNamespace(modifiers=[], library=None, data=orphan_mesh)
        with pytest.raises(CommandError) as exc_plain:
            _assert_safe_export_datablock_names(
                _make_bpy([plain_obj], foreach_entries=[(orphan_mesh, "//../../outside/plain.btx", None)]),
                out_blend,
                "blend",
            )
        assert exc_plain.value.error_code == ERROR_SANDBOX_VIOLATION

        # 3. Local Object (obj.library=None) + linked Mesh (obj.data.library outside) with //lib_mesh.btx
        outside_lib = SimpleNamespace(filepath=str(outside_lib_dir / "lib_mesh.blend"))
        linked_mesh = Mesh("LinkedCube", library=outside_lib)
        local_obj_with_mr = SimpleNamespace(
            library=None,
            data=linked_mesh,
            modifiers=[SimpleNamespace(type="MULTIRES", is_external=True, filepath="//lib_mesh.btx")],
        )
        # Rejected via MULTIRES loop even without file_path_foreach
        for out_p, fmt in ((out_blend, "blend"), (out_glb, "glb"), (out_gltf, "gltf")):
            with pytest.raises(CommandError) as exc_lm:
                _assert_safe_export_datablock_names(
                    _make_bpy([local_obj_with_mr], foreach_entries=[]),
                    out_p,
                    fmt,
                )
            assert exc_lm.value.error_code == ERROR_SANDBOX_VIOLATION
        # Rejected via file_path_foreach even with 0 modifiers
        local_obj_no_mr = SimpleNamespace(library=None, data=linked_mesh, modifiers=[])
        for out_p, fmt in ((out_blend, "blend"), (out_glb, "glb"), (out_gltf, "gltf")):
            with pytest.raises(CommandError) as exc_lm2:
                _assert_safe_export_datablock_names(
                    _make_bpy([local_obj_no_mr], foreach_entries=[(linked_mesh, "//lib_mesh.btx", None)]),
                    out_p,
                    fmt,
                )
            assert exc_lm2.value.error_code == ERROR_SANDBOX_VIOLATION

        # 4. Library override reference library pointing outside on Mesh
        ov_mesh = Mesh(
            "OverriddenCube",
            library=None,
            override_library=SimpleNamespace(reference=SimpleNamespace(library=outside_lib)),
        )
        with pytest.raises(CommandError) as exc_ov:
            _assert_safe_export_datablock_names(
                _make_bpy([], foreach_entries=[(ov_mesh, "//lib_mesh.btx", None)]),
                out_glb,
                "glb",
            )
        assert exc_ov.value.error_code == ERROR_SANDBOX_VIOLATION

        # 5. Symlink & control characters on Mesh external path rejected
        target_btx = outside_dir / "real.btx"
        target_btx.write_bytes(b"btx")
        sym_dir = artifacts_dir / "sym_sub"
        sym_dir.mkdir(parents=True)
        sym_btx = sym_dir / "link.btx"
        sym_btx.symlink_to(target_btx)
        with pytest.raises(CommandError) as exc_sym:
            _assert_safe_export_datablock_names(
                _make_bpy([], foreach_entries=[(orphan_mesh, str(sym_btx), None)]),
                out_glb,
                "glb",
            )
        assert exc_sym.value.error_code == ERROR_SANDBOX_VIOLATION

        with pytest.raises(CommandError) as exc_ctrl:
            _assert_safe_export_datablock_names(
                _make_bpy([], foreach_entries=[(orphan_mesh, f"{exports_dir}/bad\x00.btx", None)]),
                out_blend,
                "blend",
            )
        assert exc_ctrl.value.error_code == ERROR_SANDBOX_VIOLATION

        # 6. Benign: jailed Mesh external .btx and non-Mesh Image entry pass cleanly
        _assert_safe_export_datablock_names(
            _make_bpy(
                [],
                foreach_entries=[
                    (orphan_mesh, str(exports_dir / "safe_mesh.btx"), None),
                    (ImageBlock("OutsideRefImg"), str(outside_dir / "ref.png"), None),
                ],
            ),
            out_blend,
            "blend",
        )

    def test_iter12_guard_disables_and_restores_use_autopack_normal_and_exception(self) -> None:
        """Fix 2: _guard_simulation_disk_caches forces bpy.data.use_autopack=False and restores cleanly."""
        from types import SimpleNamespace

        from blender_addon.command_registry import _guard_simulation_disk_caches

        drv_ap = SimpleNamespace(data_path="use_autopack", mute=False)
        scene = SimpleNamespace(
            rigidbody_world=None,
            cycles=SimpleNamespace(shading_system=False),
            animation_data=SimpleNamespace(
                action=None,
                action_slot_handle=0,
                action_tweak_storage=None,
                action_slot_handle_tweak_storage=0,
                nla_tracks=[],
                drivers=[drv_ap],
            ),
        )
        data = SimpleNamespace(
            use_autopack=True,
            objects=[],
            scenes=[scene],
            cameras=[],
            actions=[],
            all_ids=[scene],
        )
        bpy_mock = SimpleNamespace(data=data, context=SimpleNamespace(scene=scene, view_layer=None))

        # Normal exit
        with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=False):
            assert data.use_autopack is False
            assert drv_ap.mute is True
        assert data.use_autopack is True
        assert drv_ap.mute is False

        # Exception path
        with pytest.raises(RuntimeError, match="boom"):
            with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=False):
                assert data.use_autopack is False
                raise RuntimeError("boom")
        assert data.use_autopack is True
        assert drv_ap.mute is False

        # Already False stays False
        data.use_autopack = False
        with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=False):
            assert data.use_autopack is False
        assert data.use_autopack is False

    def test_iter12_guard_bypasses_slot_narrowing_when_clear_meta_false_and_meta_routing_present(
        self,
    ) -> None:
        """Fix 3: clear_meta_driver_paths=False widens slot owners on guarded Actions iff meta-routing exists."""
        from types import SimpleNamespace

        from blender_addon.command_registry import _guard_simulation_disk_caches

        class _MockObj:
            def __init__(self, name: str, mods: list[SimpleNamespace]):
                self.name = name
                self.modifiers = mods
                self.animation_data = None
                self.data = None

            def path_resolve(self, rna_path: str):
                if rna_path == "modifiers[0]":
                    return self.modifiers[0]
                if rna_path == "animation_data":
                    return self.animation_data
                raise ValueError(rna_path)

        bev_mod = SimpleNamespace(name="Bev", type="BEVEL", show_viewport=True, show_render=True)
        cloth_mod = SimpleNamespace(
            name="Cloth",
            type="CLOTH",
            show_viewport=True,
            show_render=True,
            point_cache=SimpleNamespace(use_disk_cache=True, use_external=True, point_caches=[]),
        )
        mix_obj = _MockObj("MixObj", [bev_mod])
        cloth_obj = _MockObj("ClothObj", [cloth_mod])

        fc_vp = SimpleNamespace(data_path="modifiers[0].show_viewport", mute=False)
        fc_rn = SimpleNamespace(data_path="modifiers[0].show_render", mute=False)
        shared_act = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    strips=[
                        SimpleNamespace(
                            channelbags=[SimpleNamespace(slot_handle=100, fcurves=[fc_vp, fc_rn])]
                        )
                    ]
                )
            ]
        )

        mix_obj.animation_data = SimpleNamespace(
            action=shared_act,
            action_slot_handle=100,
            action_tweak_storage=None,
            action_slot_handle_tweak_storage=0,
            nla_tracks=[],
            drivers=[],
        )
        slot_drv = SimpleNamespace(data_path="animation_data.action_slot_handle", mute=False)
        cloth_obj.animation_data = SimpleNamespace(
            action=shared_act,
            action_slot_handle=200,
            action_tweak_storage=None,
            action_slot_handle_tweak_storage=0,
            nla_tracks=[],
            drivers=[slot_drv],
        )

        scene = SimpleNamespace(
            rigidbody_world=None,
            cycles=SimpleNamespace(shading_system=False),
            animation_data=None,
        )
        bpy_mock = SimpleNamespace(
            data=SimpleNamespace(
                use_autopack=False,
                objects=[mix_obj, cloth_obj],
                scenes=[scene],
                cameras=[],
                actions=[shared_act],
                all_ids=[mix_obj, cloth_obj, scene],
            ),
            context=SimpleNamespace(scene=scene, view_layer=None),
        )

        # 1. With clear_meta_driver_paths=True (render/glb): driver path cleared, MixObj slot stays unmuted
        with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=True):
            assert slot_drv.mute is True
            assert slot_drv.data_path == ""
            assert fc_vp.mute is False
            assert fc_rn.mute is False
        assert slot_drv.mute is False
        assert slot_drv.data_path == "animation_data.action_slot_handle"

        # 2. With clear_meta_driver_paths=False (blend export) + unblanked slot driver:
        #    driver data_path stays intact AND MixObj slot FCurves ARE muted to block mid-save hijack!
        with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=False):
            assert slot_drv.mute is True
            assert slot_drv.data_path == "animation_data.action_slot_handle"
            assert fc_vp.mute is True
            assert fc_rn.mute is True
            assert cloth_mod.show_viewport is False
        assert slot_drv.mute is False
        assert fc_vp.mute is False
        assert fc_rn.mute is False
        assert cloth_mod.show_viewport is True

        # 3. Clean scene (NO meta-routing driver): MixObj slot stays unmuted even with clear_meta_driver_paths=False
        cloth_obj.animation_data.drivers.clear()
        with _guard_simulation_disk_caches(bpy_mock, clear_meta_driver_paths=False):
            assert fc_vp.mute is False
            assert fc_rn.mute is False
            assert cloth_mod.show_viewport is False
        assert cloth_mod.show_viewport is True
