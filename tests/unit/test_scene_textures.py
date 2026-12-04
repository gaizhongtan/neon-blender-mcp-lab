"""Host-Python (.venv Py 3.12, ZERO bpy) unit tests for M2 config & procedural textures."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scene_builder import (
    BENCH_SPEC,
    CANONICAL_COLLECTIONS,
    CANONICAL_M2_OBJECTS,
    M3_RESERVED_VFX_OBJECTS,
    config,
    textures,
)


class TestConfigInvariants:
    """Verify M1-safe zero-bpy imports, metric layout, mirroring, kinematics & verbatim texts."""

    def test_zero_bpy_imported_in_host_python(self) -> None:
        assert "bpy" not in sys.modules
        assert "bmesh" not in sys.modules
        assert "mathutils" not in sys.modules

    def test_m3_assemble_not_created_in_m2(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        assert not (repo_root / "scene_builder" / "assemble.py").exists()

    def test_canonical_collections_and_objects(self) -> None:
        assert CANONICAL_COLLECTIONS == (
            "Bench_Environment",
            "Station_Argon",
            "Station_Carbon",
            "Station_Hydrogen",
            "Station_Neon",
            "HV_Power_Supplies",
            "Gas_Plumbing",
            "Tape_Labels",
            "Cameras",
            "Lights",
        )
        assert len(CANONICAL_M2_OBJECTS) == 21
        assert len(set(CANONICAL_M2_OBJECTS)) == 21
        assert set(CANONICAL_M2_OBJECTS).isdisjoint(set(M3_RESERVED_VFX_OBJECTS))

    def test_bench_metric_dimensions(self) -> None:
        b = BENCH_SPEC
        assert b.width == pytest.approx(2.20)
        assert (b.x_min, b.x_max) == (-1.10, 1.10)
        assert b.depth == pytest.approx(0.80)
        assert (b.y_min, b.y_max) == (-0.30, 0.50)
        assert b.top_z == pytest.approx(0.0)
        assert b.thickness == pytest.approx(0.06)
        assert b.front_chamfer == pytest.approx(0.008)
        assert b.backsplash_y_front == pytest.approx(0.46)
        assert b.backsplash_height == pytest.approx(0.12)
        assert b.wall_y_front == pytest.approx(0.95)
        assert b.wall_panel_count == 24

    def test_four_station_symmetrical_grid_and_plumbing(self) -> None:
        xs = [st.x for st in config.STATIONS]
        assert xs == pytest.approx([-0.54, -0.18, 0.18, 0.54])
        for i in range(len(xs) - 1):
            assert (xs[i + 1] - xs[i]) == pytest.approx(0.36)
        assert all(st.y == pytest.approx(0.0) for st in config.STATIONS)

        connected = {st.station_id for st in config.STATIONS if st.valve_connected}
        assert connected == {"carbon", "hydrogen"}

        # Air collar opening states: Hydrogen 100% open (0 deg), Carbon partial (27 deg), tubes closed (45 deg)
        assert config.STATIONS_BY_ID["hydrogen"].air_collar_deg == pytest.approx(0.0)
        assert config.STATIONS_BY_ID["carbon"].air_collar_deg == pytest.approx(27.0)
        assert config.STATIONS_BY_ID["argon"].air_collar_deg == pytest.approx(45.0)
        assert config.STATIONS_BY_ID["neon"].air_collar_deg == pytest.approx(45.0)
        assert config.VALVE_Y == pytest.approx(0.34)

    def test_horizontally_mirrored_power_supplies_and_kinematics(self) -> None:
        ar = config.POWER_SUPPLIES["argon"]
        ne = config.POWER_SUPPLIES["neon"]

        assert ar.center == (-0.840, 0.060, 0.000)
        assert ne.center == (0.840, 0.060, 0.000)
        assert ar.yaw_deg == pytest.approx(12.0)
        assert ne.yaw_deg == pytest.approx(-12.0)

        # Horizontal mirroring: white outer, maroon taller inner
        assert ar.white_insulator_local_x < 0.0 < ar.maroon_insulator_local_x
        assert ne.maroon_insulator_local_x < 0.0 < ne.white_insulator_local_x
        assert ar.maroon_shed_count == 6 and ar.white_shed_count == 4
        assert ne.maroon_shed_count == 6 and ne.white_shed_count == 4
        assert ar.maroon_finial_z > ar.white_finial_z

        ar_white_w = config.psu_local_to_world(
            ar, (ar.white_insulator_local_x, ar.insulator_local_y, ar.white_finial_z)
        )
        ne_white_w = config.psu_local_to_world(
            ne, (ne.white_insulator_local_x, ne.insulator_local_y, ne.white_finial_z)
        )
        assert ar_white_w[0] == pytest.approx(-ne_white_w[0], abs=1e-6)
        assert ar_white_w[1] == pytest.approx(ne_white_w[1], abs=1e-6)
        assert ar_white_w[2] == pytest.approx(ne_white_w[2], abs=1e-6)

        # RHR actuator kinematics checks
        assert config.PSU_TOGGLE_AXIS == "X"
        assert config.PSU_TOGGLE_OFF_RAD == pytest.approx(math.radians(25.0))
        assert config.PSU_TOGGLE_ON_RAD == pytest.approx(-math.radians(25.0))
        assert config.VALVE_AXIS == "Z"
        assert config.VALVE_CLOSED_RAD == pytest.approx(0.0)
        assert config.VALVE_OPEN_RAD == pytest.approx(math.pi * 0.5)
        assert config.TIRRILL_SPEC.needle_axis == "X"
        assert config.TIRRILL_SPEC.needle_open_rad == pytest.approx(math.radians(35.0))

    def test_verbatim_inscriptions_and_safe_image_names(self) -> None:
        assert config.BASE_EMBOSS_LINE1 == "H-4000"
        assert config.BASE_EMBOSS_LINE2 == "TIRRILL USA"
        assert config.VALVE_CAP_TEXT == "GAS"

        ar = config.PLAQUE_TEXTS["argon"]
        ne = config.PLAQUE_TEXTS["neon"]
        assert ar.header == "DANGER" and ne.header == "DANGER"
        assert ar.line1 == "5,000 V AC \u00b7 HIGH VOLTAGE"
        assert ne.line1 == "5,000 V AC \u00b7 HIGH VOLTAGE"
        assert ar.line2 == "CH. 1 \u2014 ARGON (Ar) TUBE"
        assert ne.line2 == "CH. 4 \u2014 NEON (Ne) TUBE"
        assert ar.line3 == "NOBLE GAS DISCHARGE \u00b7 4.2 Torr \u00b7 18 mA RMS"
        assert ne.line3 == "NOBLE GAS DISCHARGE \u00b7 5.5 Torr \u00b7 18 mA RMS"
        assert ar.line4 == "CENTRAL SCIENTIFIC CO. \u00b7 CHICAGO, USA \u00b7 LUMINOUS SPECTRUM SUPPLY"
        assert ar.footer_left == "MODEL G-5000 \u00b7 60 Hz"
        assert ar.footer_center == "DISCONNECT BEFORE SERVICING"
        assert ar.footer_right == "S/N 54-0017"
        assert ne.footer_right == "S/N 54-0024"

        tape_texts = {t.name: t.text for t in config.TAPE_SPECS}
        assert tape_texts == {
            "Tape_Argon": "Argon",
            "Tape_Carbon": "Carbon",
            "Tape_Carbon_CH4": "(CH\u2084)",
            "Tape_Hydrogen": "Hydrogen",
            "Tape_Neon": "Neon",
        }

        # Every texture filename must be a clean bare ASCII *.png name (M1 export confinement)
        for spec in config.TEXTURE_SPECS.values():
            assert spec.image_name.endswith(".png")
            assert "/" not in spec.image_name and "\\" not in spec.image_name
            assert ".." not in spec.image_name
            assert spec.image_name.isascii()


@pytest.fixture(scope="module")
def all_textures() -> dict[str, np.ndarray]:
    return textures.generate_all_textures()


class TestProceduralTextures:
    """Verify all 14 pure-NumPy SDF textures, PNG round-trip, determinism, and visual features."""

    def test_all_textures_shapes_dtypes_and_png_roundtrip(
        self, all_textures: dict[str, np.ndarray]
    ) -> None:
        assert set(all_textures.keys()) == set(config.TEXTURE_SPECS.keys())
        for key, spec in config.TEXTURE_SPECS.items():
            arr = all_textures[key]
            assert arr.shape == (spec.height, spec.width, 4), f"Bad shape for {key}"
            assert arr.dtype == np.uint8
            assert int(arr[:, :, 3].min()) == 255
            assert float(arr[:, :, :3].std()) > 1.5, f"Flat texture: {key}"

            png_bytes = textures.encode_png_rgba(arr)
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
            decoded = np.array(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
            assert np.array_equal(arr, decoded), f"Lossy PNG round-trip for {key}"

    def test_determinism_and_pairwise_distinct_hashes(
        self, all_textures: dict[str, np.ndarray]
    ) -> None:
        # Repeat calls must produce bit-identical SHA-256 digests
        assert textures.array_sha256(textures.generate_plaque_texture("argon")) == textures.array_sha256(
            all_textures["plaque_argon"]
        )
        assert textures.png_sha256(textures.generate_tape_texture("(CH\u2084)", 203)) == textures.png_sha256(
            all_textures["tape_carbon_ch4"]
        )

        # Plaques must be distinct
        assert textures.array_sha256(all_textures["plaque_argon"]) != textures.array_sha256(
            all_textures["plaque_neon"]
        )
        # All 5 tape labels must be pairwise distinct
        tape_hashes = [textures.array_sha256(all_textures[t.texture_key]) for t in config.TAPE_SPECS]
        assert len(set(tape_hashes)) == 5
        # Heat temper LUTs must be distinct
        assert textures.array_sha256(all_textures["steel_heat_temper"]) != textures.array_sha256(
            all_textures["steel_heat_temper_subtle"]
        )

    def test_plaque_visual_structure_and_channel_diff(
        self, all_textures: dict[str, np.ndarray]
    ) -> None:
        ar = all_textures["plaque_argon"]
        ne = all_textures["plaque_neon"]

        for name, img in (("argon", ar), ("neon", ne)):
            # Brushed silver aluminum outer top border (y in 4..20)
            border = img[4:20, 40:-40, :3].astype(np.float64)
            assert border.mean() > 140.0, f"{name} missing metallic outer border"

            # Crimson-red DANGER header band (y in 56..164)
            hdr = img[56:164, 56:-56, :3]
            red_px = (hdr[:, :, 0] > 140) & (hdr[:, :, 1] < 60) & (hdr[:, :, 2] < 60)
            assert red_px.mean() > 0.40, f"{name} red header band missing"

            # Bright yellow-white lightning bolts inside left & right warning triangles
            left_tri = img[76:148, 108:172, :3]
            bolt_px = (left_tri[:, :, 0] > 220) & (left_tri[:, :, 1] > 210)
            assert int(bolt_px.sum()) > 150, f"{name} left warning triangle/bolt missing"

            # Crisp white typography across header, 5000V line, channel line, and footer
            luma = img[:, :, :3].mean(axis=2)
            assert int((luma[70:155, 240:784] > 180).sum()) > 1500
            assert int((luma[210:270, 80:944] > 180).sum()) > 1200
            assert int((luma[318:375, 80:944] > 180).sum()) > 1000
            assert int((luma[598:635, 60:964] > 160).sum()) > 600

        # Argon and Neon MUST differ specifically in the CH.1/CH.4 + Torr band and S/N footer band
        diff = np.abs(ar.astype(np.int16) - ne.astype(np.int16)).sum(axis=2)
        assert int((diff[315:440, :] > 30).sum()) > 600, "Channel/Torr rows did not differ"
        assert int((diff[598:635, 760:970] > 30).sum()) > 80, "Serial number footer did not differ"

    def test_tape_colors_ink_and_ch4_subscript(
        self, all_textures: dict[str, np.ndarray]
    ) -> None:
        for tape in config.TAPE_SPECS:
            img = all_textures[tape.texture_key]
            rgb = img[:, :, :3].astype(np.float64)
            # Warm beige crepe paper background (sample margins)
            bg = rgb[8:26, 20:-20, :]
            assert bg[:, :, 0].mean() > 195.0
            assert bg[:, :, 1].mean() > 180.0
            assert bg[:, :, 2].mean() > 155.0
            assert bg[:, :, 0].mean() > bg[:, :, 2].mean() + 15.0

            # Dark felt-tip marker ink in central band
            luma_mid = rgb[28:168, 24:488, :].mean(axis=2)
            ink_frac = float((luma_mid < 75.0).mean())
            assert 0.015 < ink_frac < 0.45, f"Unexpected ink fraction {ink_frac:.3f} on {tape.name}"

        # Verify (CH4) has dark subscript ink lowered below the uppercase 'C'/'H' baseline
        ch4 = all_textures["tape_carbon_ch4"][:, :, :3].mean(axis=2)
        # Right-central area where '4' sits should have ink extending below y=132
        sub_region = ch4[132:162, 260:370]
        assert int((sub_region < 85.0).sum()) > 35, "(CH₄) subscript 4 not lowered cleanly"

        # Crepe normal map must be a genuine OpenGL tangent-space RGB normal map (NOT grayscale!)
        nmap = all_textures["tape_crepe_normal"]
        r_ch, g_ch, b_ch = nmap[:, :, 0], nmap[:, :, 1], nmap[:, :, 2]
        assert int(b_ch.min()) >= 210, f"Invalid tangent-space normal B.min={int(b_ch.min())}"
        assert float(b_ch.mean()) >= 245.0, f"Expected upright mean B >= 245, got {float(b_ch.mean()):.2f}"
        assert not np.array_equal(r_ch, b_ch), "Normal map must not be grayscale (R == B)"
        assert not np.array_equal(g_ch, b_ch), "Normal map must not be grayscale (G == B)"
        assert float(r_ch.std()) > 8.0 and float(g_ch.std()) > 3.0

    def test_encode_png_rejects_zero_dimensions(self) -> None:
        for bad_shape in ((0, 16, 4), (16, 0, 4), (0, 0, 4)):
            with pytest.raises(ValueError, match="positive image dimensions"):
                textures.encode_png_rgba(np.zeros(bad_shape, dtype=np.uint8))

    def test_medallion_dial_heat_temper_and_bench_orm(
        self, all_textures: dict[str, np.ndarray]
    ) -> None:
        # GAS medallion: deep navy-blue enamel interior + crisp white GAS lettering
        med = all_textures["gas_cap_medallion"][:, :, :3].astype(np.float64)
        navy_band = med[34:72, 92:164, :]
        assert navy_band[:, :, 2].mean() > navy_band[:, :, 0].mean() + 30.0
        center_luma = med[88:168, 52:204, :].mean(axis=2)
        assert int((center_luma > 200.0).sum()) > 600

        # Bakelite dial ticks: dark face + bright white outer graduation markings
        dial = all_textures["bakelite_dial_ticks"][:, :, :3].mean(axis=2)
        assert dial[220:292, 220:292].mean() < 30.0
        assert int((dial > 180.0).sum()) > 2000

        # Heat-tempered steel rainbow LUT: silver bottom, warm straw/amber mid, cobalt blue top
        heat = all_textures["steel_heat_temper"][:, :, :3].astype(np.float64)
        # Remember row 0 = V=1.0 (top), row 255 = V=0.0 (bottom)
        silver_bot = heat[210:250, :, :]
        assert abs(silver_bot[:, :, 0].mean() - silver_bot[:, :, 2].mean()) < 15.0
        amber_mid = heat[92:124, :, :]  # V ~ 0.52..0.64
        assert amber_mid[:, :, 0].mean() > amber_mid[:, :, 2].mean() + 25.0
        cobalt_top = heat[36:56, :, :]  # V ~ 0.78..0.86
        assert cobalt_top[:, :, 2].mean() > cobalt_top[:, :, 0].mean() + 25.0

        # Bench epoxy albedo + tileable ORM map
        alb = all_textures["bench_epoxy_albedo"][:, :, :3].astype(np.float64)
        assert 20.0 < alb.mean() < 60.0
        orm = all_textures["bench_epoxy_orm"]
        assert int(orm[:, :, 0].min()) == 255 and int(orm[:, :, 0].max()) == 255
        assert int(orm[:, :, 2].min()) == 0 and int(orm[:, :, 2].max()) == 0
        g_chan = orm[:, :, 1]
        assert int(g_chan.min()) >= 46 and int(g_chan.max()) <= 92
        assert float(g_chan.std()) > 4.0
        # Seamless periodic tileability check across opposite edges
        edge_diff_x = np.abs(g_chan[:, 0].astype(np.int16) - g_chan[:, -1].astype(np.int16)).mean()
        edge_diff_y = np.abs(g_chan[0, :].astype(np.int16) - g_chan[-1, :].astype(np.int16)).mean()
        assert edge_diff_x < 4.0 and edge_diff_y < 4.0
