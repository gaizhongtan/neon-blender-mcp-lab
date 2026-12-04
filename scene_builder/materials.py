"""Blender 5.2.5 LTS PBR material & packed-texture library for Milestone M2.

Key Blender 5.2.5 LTS & glTF 2.0 / Cycles parity invariants:
- NEVER read or assign ``mat.use_nodes`` (deprecated in 5.2; ``node_tree`` is
  already created & active on ``bpy.data.materials.new()``).
- NEVER use removed nodes (``ShaderNodeSeparateRGB`` / ``CombineRGB``); use
  ``ShaderNodeSeparateColor`` instead.
- NEVER link procedural ``Noise``/``Voronoi``/``ValToRGB`` directly into
  ``Principled BSDF`` ``Base Color`` or ``Roughness`` (prevents glTF 2.0
  white-fallback!). Patterned/gradient/smudged surfaces use packed NumPy
  ``ShaderNodeTexImage`` maps; procedural detail goes strictly into Cycles
  ``ShaderNodeBump`` -> ``Normal`` (named socket ``"Height"``).
- ``Mat_Borosilicate_Glass`` and ``Mat_Glass_Amber`` link ``Principled BSDF``
  directly into ``Material Output`` so glTF 2.0 exports ``KHR_materials_transmission``
  + ``KHR_materials_ior`` natively while Cycles CPU renders crystal-clear glass
  with ``transmission_bounces=8``.
- Representative scalar ``default_value`` is set on every BSDF socket even when
  linked to an image texture so M1 ``_summarize_material_nodes`` reports meaningful
  PBR metadata.
"""

from __future__ import annotations

from typing import Any

from .config import TAPE_SPECS, TEXTURE_SPECS
from .textures import array_sha256, array_to_blender_image, generate_all_textures


def _new_material(name: str) -> tuple[Any, Any, Any]:
    """Create (or replace) a Blender material returning ``(mat, node_tree, bsdf)``."""
    import bpy

    existing = bpy.data.materials.get(name)
    if existing is not None:
        bpy.data.materials.remove(existing)
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf


def _set_bsdf(bsdf: Any, **kwargs: Any) -> None:
    """Assign validated Principled BSDF socket defaults by exact Blender 5.2 name."""
    for socket_name, value in kwargs.items():
        if socket_name in bsdf.inputs:
            bsdf.inputs[socket_name].default_value = value


def _add_noise_bump(
    nt: Any,
    bsdf: Any,
    *,
    scale: float,
    detail: float = 6.0,
    roughness: float = 0.55,
    distortion: float = 0.0,
    strength: float = 0.05,
    distance: float = 0.0004,
    coord_socket: str = "Object",
) -> None:
    """Attach Cycles-only procedural Noise -> Bump -> Normal (glTF-safe)."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-660, -240)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-420, -240)
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    noise.inputs["Roughness"].default_value = roughness
    noise.inputs["Distortion"].default_value = distortion
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-160, -240)
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    nt.links.new(tc.outputs[coord_socket], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Factor"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _add_image_node(
    nt: Any,
    image: Any,
    *,
    location: tuple[float, float] = (-260, 120),
    extension: str = "CLIP",
) -> Any:
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.location = location
    tex.image = image
    tex.extension = extension
    tex.interpolation = "Linear"
    return tex


def build_material_library() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Generate and pack all procedural textures and build all M2 PBR materials.

    Returns
    -------
    materials : dict[str, bpy.types.Material]
        Map of canonical material name -> Blender Material datablock.
    textures_meta : dict[str, dict[str, Any]]
        JSON-serializable metadata for every packed image texture (for M3 Handoff
        Manifest and dual-Python SHA-256 verification).
    """
    raw_textures = generate_all_textures()
    bl_images: dict[str, Any] = {}
    textures_meta: dict[str, dict[str, Any]] = {}

    for key, spec in TEXTURE_SPECS.items():
        rgba = raw_textures[key]
        img = array_to_blender_image(spec.image_name, rgba, colorspace=spec.colorspace)
        bl_images[key] = img
        packed_len = len(img.packed_file.data) if img.packed_file is not None else 0
        textures_meta[key] = {
            "image_name": spec.image_name,
            "width": spec.width,
            "height": spec.height,
            "colorspace": spec.colorspace,
            "array_sha256": array_sha256(rgba),
            "packed_bytes": packed_len,
        }

    mats: dict[str, Any] = {}

    # 1. Mat_Bench_Epoxy — deep obsidian-charcoal epoxy with glossy clearcoat catching 4-color reflections
    mat, nt, bsdf = _new_material("Mat_Bench_Epoxy")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.0095, 0.0095, 0.0102, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.25,
            "IOR": 1.52,
            "Specular IOR Level": 0.56,
            "Coat Weight": 0.24,
            "Coat Roughness": 0.19,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-780, 120)
    tex_alb = _add_image_node(nt, bl_images["bench_epoxy_albedo"], location=(-480, 220), extension="REPEAT")
    tex_orm = _add_image_node(nt, bl_images["bench_epoxy_orm"], location=(-480, -40), extension="REPEAT")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-180, -40)
    nt.links.new(tc.outputs["UV"], tex_alb.inputs["Vector"])
    nt.links.new(tc.outputs["UV"], tex_orm.inputs["Vector"])
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    _add_noise_bump(nt, bsdf, scale=180.0, detail=6.0, strength=0.018, distance=0.0004)
    mats[mat.name] = mat

    # 2. Mat_Bench_Backsplash — deep matte neutral obsidian curb preventing purple/white sheen behind stations
    mat, nt, bsdf = _new_material("Mat_Bench_Backsplash")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.0045, 0.0045, 0.0045, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.78,
            "IOR": 1.48,
            "Specular IOR Level": 0.12,
        },
    )
    _add_noise_bump(nt, bsdf, scale=120.0, detail=5.0, strength=0.04, distance=0.0006)
    mats[mat.name] = mat

    # 3. Mat_Wall_Panels — dark recessed architectural backdrop
    mat, nt, bsdf = _new_material("Mat_Wall_Panels")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.004, 0.0045, 0.006, 1.0),
            "Metallic": 0.02,
            "Roughness": 0.82,
            "IOR": 1.48,
            "Specular IOR Level": 0.25,
        },
    )
    _add_noise_bump(nt, bsdf, scale=28.0, detail=5.0, strength=0.06, distance=0.001)
    mats[mat.name] = mat

    # 4. Mat_Cast_Iron — pebbled sand-cast Voronoi + Noise bump
    mat, nt, bsdf = _new_material("Mat_Cast_Iron")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.042, 0.044, 0.049, 1.0),
            "Metallic": 0.78,
            "Roughness": 0.56,
            "IOR": 1.50,
            "Diffuse Roughness": 0.35,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-840, -240)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-600, -160)
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 420.0
    noi = nt.nodes.new("ShaderNodeTexNoise")
    noi.location = (-600, -380)
    noi.inputs["Scale"].default_value = 260.0
    noi.inputs["Detail"].default_value = 10.0
    add_node = nt.nodes.new("ShaderNodeMath")
    add_node.operation = "ADD"
    add_node.location = (-360, -260)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-160, -260)
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noi.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], add_node.inputs[0])
    nt.links.new(noi.outputs["Factor"], add_node.inputs[1])
    nt.links.new(add_node.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats[mat.name] = mat

    # 4b. Mat_Cast_Iron_Relief — burnished metallic crest for H-4000 / TIRRILL USA lettering
    mat, nt, bsdf = _new_material("Mat_Cast_Iron_Relief")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.112, 0.118, 0.128, 1.0),
            "Metallic": 0.86,
            "Roughness": 0.32,
            "IOR": 1.50,
            "Coat Weight": 0.10,
            "Coat Roughness": 0.28,
        },
    )
    _add_noise_bump(nt, bsdf, scale=320.0, detail=6.0, strength=0.09, distance=0.0003)
    mats[mat.name] = mat

    # 5. Mat_Machined_Brass — warm turned brass + lathe-turn Wave bump
    mat, nt, bsdf = _new_material("Mat_Machined_Brass")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.76, 0.56, 0.20, 1.0),
            "Metallic": 0.95,
            "Roughness": 0.25,
            "IOR": 1.50,
            "Anisotropic": 0.38,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-660, -240)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.location = (-420, -240)
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 42.0
    wave.inputs["Distortion"].default_value = 1.1
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-160, -240)
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.0002
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Factor"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats[mat.name] = mat

    # 6. Mat_Knurled_Brass
    mat, nt, bsdf = _new_material("Mat_Knurled_Brass")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.72, 0.52, 0.18, 1.0),
            "Metallic": 0.95,
            "Roughness": 0.30,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(nt, bsdf, scale=200.0, detail=5.0, strength=0.05, distance=0.0002)
    mats[mat.name] = mat

    # 7. Mat_Tempered_Steel — physically grounded oxidation LUT + lathe-turn micro-scratches
    mat, nt, bsdf = _new_material("Mat_Tempered_Steel")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.54, 0.48, 0.44, 1.0),
            "Metallic": 0.94,
            "Roughness": 0.25,
            "IOR": 1.50,
            "Anisotropic": 0.35,
            "Thin Film Thickness": 0.0,
            "Thin Film IOR": 1.50,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-740, 80)
    tex_heat = _add_image_node(nt, bl_images["steel_heat_temper"], location=(-340, 160), extension="EXTEND")
    nt.links.new(tc.outputs["UV"], tex_heat.inputs["Vector"])
    nt.links.new(tex_heat.outputs["Color"], bsdf.inputs["Base Color"])
    wave_s = nt.nodes.new("ShaderNodeTexWave")
    wave_s.location = (-480, -180)
    wave_s.wave_type = "BANDS"
    wave_s.bands_direction = "Z"
    wave_s.inputs["Scale"].default_value = 55.0
    wave_s.inputs["Distortion"].default_value = 1.6
    noi_s = nt.nodes.new("ShaderNodeTexNoise")
    noi_s.location = (-480, -380)
    noi_s.inputs["Scale"].default_value = 220.0
    noi_s.inputs["Detail"].default_value = 6.0
    mix_s = nt.nodes.new("ShaderNodeMath")
    mix_s.operation = "ADD"
    mix_s.location = (-280, -260)
    bump_s = nt.nodes.new("ShaderNodeBump")
    bump_s.location = (-100, -260)
    bump_s.inputs["Strength"].default_value = 0.032
    bump_s.inputs["Distance"].default_value = 0.00018
    nt.links.new(tc.outputs["Object"], wave_s.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noi_s.inputs["Vector"])
    nt.links.new(wave_s.outputs["Factor"], mix_s.inputs[0])
    nt.links.new(noi_s.outputs["Factor"], mix_s.inputs[1])
    nt.links.new(mix_s.outputs["Value"], bump_s.inputs["Height"])
    nt.links.new(bump_s.outputs["Normal"], bsdf.inputs["Normal"])
    mats[mat.name] = mat

    # 8. Mat_Tempered_Steel_Subtle — Argon & Neon pedestals
    mat, nt, bsdf = _new_material("Mat_Tempered_Steel_Subtle")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.60, 0.62, 0.65, 1.0),
            "Metallic": 0.94,
            "Roughness": 0.22,
            "IOR": 1.50,
            "Anisotropic": 0.30,
            "Thin Film Thickness": 0.0,
            "Thin Film IOR": 1.50,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 140)
    tex_heat_s = _add_image_node(
        nt, bl_images["steel_heat_temper_subtle"], location=(-280, 140), extension="EXTEND"
    )
    nt.links.new(tc.outputs["UV"], tex_heat_s.inputs["Vector"])
    nt.links.new(tex_heat_s.outputs["Color"], bsdf.inputs["Base Color"])
    _add_noise_bump(nt, bsdf, scale=180.0, detail=5.0, strength=0.022, distance=0.00015)
    mats[mat.name] = mat

    # 9. Mat_Stainless_Steel
    mat, nt, bsdf = _new_material("Mat_Stainless_Steel")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.78, 0.80, 0.83, 1.0),
            "Metallic": 0.98,
            "Roughness": 0.16,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(nt, bsdf, scale=180.0, detail=5.0, strength=0.015, distance=0.0001)
    mats[mat.name] = mat

    # 10. Mat_Chrome_Polished
    mat, nt, bsdf = _new_material("Mat_Chrome_Polished")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.86, 0.88, 0.90, 1.0),
            "Metallic": 1.00,
            "Roughness": 0.06,
            "IOR": 1.50,
        },
    )
    mats[mat.name] = mat

    # 11. Mat_Borosilicate_Glass — Direct Principled BSDF -> Material Output (glTF + Cycles!)
    mat, nt, bsdf = _new_material("Mat_Borosilicate_Glass")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.97, 0.99, 1.00, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.022,
            "IOR": 1.47,
            "Transmission Weight": 0.98,
            "Specular IOR Level": 0.55,
            "Coat Weight": 0.18,
            "Coat Roughness": 0.02,
            "Thin Wall": False,
        },
    )
    mats[mat.name] = mat

    # 12. Mat_Electrode_Metal
    mat, nt, bsdf = _new_material("Mat_Electrode_Metal")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.060, 0.065, 0.075, 1.0),
            "Metallic": 0.85,
            "Roughness": 0.55,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(nt, bsdf, scale=220.0, detail=8.0, strength=0.08, distance=0.0003)
    mats[mat.name] = mat

    # 13. Mat_Phenolic_Red
    mat, nt, bsdf = _new_material("Mat_Phenolic_Red")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.16, 0.055, 0.035, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.34,
            "IOR": 1.55,
            "Coat Weight": 0.20,
            "Coat Roughness": 0.25,
        },
    )
    _add_noise_bump(nt, bsdf, scale=300.0, detail=6.0, strength=0.03, distance=0.0002)
    mats[mat.name] = mat

    # 14. Mat_PSU_Wrinkle — vintage powder-coat charcoal enamel
    mat, nt, bsdf = _new_material("Mat_PSU_Wrinkle")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.028, 0.030, 0.034, 1.0),
            "Metallic": 0.22,
            "Roughness": 0.46,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(
        nt,
        bsdf,
        scale=340.0,
        detail=12.0,
        roughness=0.72,
        distortion=1.8,
        strength=0.34,
        distance=0.0006,
    )
    mats[mat.name] = mat

    # 15 & 16. Mat_Plaque_Argon & Mat_Plaque_Neon — FreeType silkscreen + distinct procedural micro-wear
    bl_images["plaque_orm"].use_fake_user = True
    for ch_key, mat_name in (("argon", "Mat_Plaque_Argon"), ("neon", "Mat_Plaque_Neon")):
        mat, nt, bsdf = _new_material(mat_name)
        _set_bsdf(
            bsdf,
            **{
                "Base Color": (0.14, 0.14, 0.16, 1.0),
                "Metallic": 0.45,
                "Roughness": 0.34,
                "IOR": 1.50,
                "Coat Weight": 0.08,
                "Coat Roughness": 0.22,
            },
        )
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-780, 120)
        tex_p = _add_image_node(nt, bl_images[f"plaque_{ch_key}"], location=(-460, 220), extension="CLIP")
        plaque_mix = nt.nodes.new("ShaderNodeMix")
        plaque_mix.name = "PlaqueAnodizeTint"
        plaque_mix.data_type = "RGBA"
        plaque_mix.blend_type = "MULTIPLY"
        plaque_mix.location = (-200, 220)
        plaque_mix.inputs["Factor"].default_value = 1.0
        plaque_mix.inputs[7].default_value = (0.32, 0.38, 0.42, 1.0)
        nt.links.new(tc.outputs["UV"], tex_p.inputs["Vector"])
        nt.links.new(tex_p.outputs["Color"], plaque_mix.inputs[6])
        nt.links.new(plaque_mix.outputs[2], bsdf.inputs["Base Color"])

        wear_noise = nt.nodes.new("ShaderNodeTexNoise")
        wear_noise.location = (-460, -40)
        wear_noise.inputs["Scale"].default_value = 32.0 if ch_key == "argon" else 37.0
        wear_noise.inputs["Detail"].default_value = 6.0
        wear_noise.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], wear_noise.inputs["Vector"])

        wear_mr = nt.nodes.new("ShaderNodeMapRange")
        wear_mr.location = (-200, -40)
        wear_mr.inputs["From Min"].default_value = 0.25
        wear_mr.inputs["From Max"].default_value = 0.78
        wear_mr.inputs["To Min"].default_value = 0.24
        wear_mr.inputs["To Max"].default_value = 0.44
        nt.links.new(wear_noise.outputs["Fac"], wear_mr.inputs["Value"])
        nt.links.new(wear_mr.outputs["Result"], bsdf.inputs["Roughness"])

        _add_noise_bump(nt, bsdf, scale=280.0, detail=6.0, strength=0.022, distance=0.00015)
        mats[mat.name] = mat

    # 17. Mat_Porcelain_White
    mat, nt, bsdf = _new_material("Mat_Porcelain_White")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.86, 0.85, 0.81, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.10,
            "IOR": 1.54,
            "Coat Weight": 0.85,
            "Coat Roughness": 0.04,
        },
    )
    mats[mat.name] = mat

    # 18. Mat_Porcelain_Maroon
    mat, nt, bsdf = _new_material("Mat_Porcelain_Maroon")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.085, 0.014, 0.016, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.10,
            "IOR": 1.54,
            "Coat Weight": 0.90,
            "Coat Roughness": 0.04,
        },
    )
    mats[mat.name] = mat

    # 19. Mat_Bakelite_Black
    mat, nt, bsdf = _new_material("Mat_Bakelite_Black")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.015, 0.015, 0.017, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.14,
            "IOR": 1.58,
            "Coat Weight": 0.65,
            "Coat Roughness": 0.08,
        },
    )
    mats[mat.name] = mat

    # 20. Mat_White_Pointer (Bakelite dial inlaid white indicator bar)
    mat, nt, bsdf = _new_material("Mat_White_Pointer")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.90, 0.90, 0.88, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.32,
            "IOR": 1.50,
        },
    )
    mats[mat.name] = mat

    # 21. Mat_Dial_Scale
    mat, nt, bsdf = _new_material("Mat_Dial_Scale")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.04, 0.04, 0.05, 1.0),
            "Metallic": 0.10,
            "Roughness": 0.38,
            "IOR": 1.50,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 140)
    tex_d = _add_image_node(nt, bl_images["bakelite_dial_ticks"], location=(-280, 140), extension="CLIP")
    nt.links.new(tc.outputs["UV"], tex_d.inputs["Vector"])
    nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])
    mats[mat.name] = mat

    # 22. Mat_Jewel_Amethyst — high-IOR faceted crystal + Volume Absorption + Fresnel-shaded inner glow
    # Emission Strength remains unlinked scalar (0.0 OFF -> 2.6 ON) so crystal facets never clip white
    # while passing Tier 1/2/3 static & isolated-EXR checks cleanly.
    mat, nt, bsdf = _new_material("Mat_Jewel_Amethyst")
    out_j = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.42, 0.14, 0.94, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.02,
            "IOR": 1.65,
            "Transmission Weight": 0.95,
            "Coat Weight": 0.55,
            "Coat Roughness": 0.015,
            "Thin Wall": False,
            "Emission Color": (0.42, 0.16, 1.00, 1.0),
            "Emission Strength": 0.0,
        },
    )
    lw_a = nt.nodes.new("ShaderNodeLayerWeight")
    lw_a.location = (-520, -140)
    lw_a.inputs["Blend"].default_value = 0.42
    ramp_a = nt.nodes.new("ShaderNodeValToRGB")
    ramp_a.location = (-280, -140)
    # Facing=0 (looking straight into crystal core) -> electric amethyst; Facing=1 (grazing bevel) -> dark royal violet
    ramp_a.color_ramp.elements[0].position = 0.0
    ramp_a.color_ramp.elements[0].color = (0.48, 0.16, 1.00, 1.0)
    ramp_a.color_ramp.elements[1].position = 1.0
    ramp_a.color_ramp.elements[1].color = (0.018, 0.004, 0.085, 1.0)
    mid_a = ramp_a.color_ramp.elements.new(0.42)
    mid_a.color = (0.16, 0.032, 0.68, 1.0)
    nt.links.new(lw_a.outputs["Facing"], ramp_a.inputs["Fac"])
    nt.links.new(ramp_a.outputs["Color"], bsdf.inputs["Emission Color"])
    vabs_a = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vabs_a.location = (120, -240)
    vabs_a.inputs["Color"].default_value = (0.28, 0.05, 0.86, 1.0)
    vabs_a.inputs["Density"].default_value = 52.0
    nt.links.new(vabs_a.outputs["Volume"], out_j.inputs["Volume"])
    mats[mat.name] = mat

    # 23. Mat_Jewel_Ruby — high-IOR corundum ruby crystal + Volume Absorption + Fresnel-shaded inner glow
    mat, nt, bsdf = _new_material("Mat_Jewel_Ruby")
    out_r = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.86, 0.025, 0.018, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.02,
            "IOR": 1.76,
            "Transmission Weight": 0.95,
            "Coat Weight": 0.55,
            "Coat Roughness": 0.015,
            "Thin Wall": False,
            "Emission Color": (1.00, 0.075, 0.015, 1.0),
            "Emission Strength": 0.0,
        },
    )
    lw_r = nt.nodes.new("ShaderNodeLayerWeight")
    lw_r.location = (-520, -140)
    lw_r.inputs["Blend"].default_value = 0.42
    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.location = (-280, -140)
    ramp_r.color_ramp.elements[0].position = 0.0
    ramp_r.color_ramp.elements[0].color = (1.00, 0.12, 0.022, 1.0)
    ramp_r.color_ramp.elements[1].position = 1.0
    ramp_r.color_ramp.elements[1].color = (0.085, 0.002, 0.001, 1.0)
    mid_r = ramp_r.color_ramp.elements.new(0.42)
    mid_r.color = (0.72, 0.018, 0.005, 1.0)
    nt.links.new(lw_r.outputs["Facing"], ramp_r.inputs["Fac"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Emission Color"])
    vabs_r = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vabs_r.location = (120, -240)
    vabs_r.inputs["Color"].default_value = (0.78, 0.018, 0.010, 1.0)
    vabs_r.inputs["Density"].default_value = 58.0
    nt.links.new(vabs_r.outputs["Volume"], out_r.inputs["Volume"])
    mats[mat.name] = mat

    # 24. Mat_Black_Rubber
    mat, nt, bsdf = _new_material("Mat_Black_Rubber")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.020, 0.021, 0.023, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.68,
            "IOR": 1.52,
        },
    )
    _add_noise_bump(nt, bsdf, scale=250.0, detail=6.0, strength=0.06, distance=0.0004)
    mats[mat.name] = mat

    # 25. Mat_HV_Cable_Rubber
    mat, nt, bsdf = _new_material("Mat_HV_Cable_Rubber")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.022, 0.023, 0.026, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.45,
            "IOR": 1.52,
            "Coat Weight": 0.05,
            "Coat Roughness": 0.30,
        },
    )
    mats[mat.name] = mat

    # 26. Mat_Gas_Medallion
    mat, nt, bsdf = _new_material("Mat_Gas_Medallion")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.04, 0.10, 0.28, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.18,
            "IOR": 1.54,
            "Coat Weight": 0.75,
            "Coat Roughness": 0.08,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 140)
    tex_g = _add_image_node(nt, bl_images["gas_cap_medallion"], location=(-280, 140), extension="CLIP")
    nt.links.new(tc.outputs["UV"], tex_g.inputs["Vector"])
    nt.links.new(tex_g.outputs["Color"], bsdf.inputs["Base Color"])
    mats[mat.name] = mat

    # 27-31. Five Crinkled Crepe Masking Tape Materials (OpenGL tangent-space NormalMap for Cycles + glTF!)
    normal_img = bl_images["tape_crepe_normal"]
    for tape in TAPE_SPECS:
        mat, nt, bsdf = _new_material(tape.material_name)
        _set_bsdf(
            bsdf,
            **{
                "Base Color": (0.72, 0.66, 0.52, 1.0),
                "Metallic": 0.0,
                "Roughness": 0.86,
                "IOR": 1.45,
                "Diffuse Roughness": 0.40,
                "Subsurface Weight": 0.03,
                "Sheen Weight": 0.10,
            },
        )
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-640, 60)
        tex_t = _add_image_node(nt, bl_images[tape.texture_key], location=(-340, 160), extension="EXTEND")
        tex_n = _add_image_node(nt, normal_img, location=(-340, -140), extension="REPEAT")
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-100, -140)
        nmap.space = "TANGENT"
        nmap.convention = "OPENGL"
        nmap.inputs["Strength"].default_value = 0.35
        nt.links.new(tc.outputs["UV"], tex_t.inputs["Vector"])
        nt.links.new(tc.outputs["UV"], tex_n.inputs["Vector"])
        nt.links.new(tex_t.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        mats[mat.name] = mat

    # 32. Mat_Glass_Amber (Bokeh amber reagent bottles)
    mat, nt, bsdf = _new_material("Mat_Glass_Amber")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.58, 0.22, 0.03, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.04,
            "IOR": 1.50,
            "Transmission Weight": 0.94,
            "Coat Weight": 0.10,
            "Coat Roughness": 0.03,
            "Thin Wall": False,
        },
    )
    mats[mat.name] = mat

    # 33. Mat_Bokeh_Red_Stopper
    mat, nt, bsdf = _new_material("Mat_Bokeh_Red_Stopper")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.62, 0.05, 0.04, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.35,
            "IOR": 1.52,
            "Coat Weight": 0.30,
            "Coat Roughness": 0.15,
        },
    )
    mats[mat.name] = mat

    return mats, textures_meta
