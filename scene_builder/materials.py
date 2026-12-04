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

    # 1. Mat_Bench_Epoxy — packed tileable albedo + ORM (G->Roughness, B->Metallic) + Cycles micro bump
    mat, nt, bsdf = _new_material("Mat_Bench_Epoxy")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.018, 0.020, 0.024, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.25,
            "IOR": 1.52,
            "Specular IOR Level": 0.55,
            "Coat Weight": 0.12,
            "Coat Roughness": 0.22,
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
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    _add_noise_bump(nt, bsdf, scale=180.0, detail=6.0, strength=0.025, distance=0.0005)
    mats[mat.name] = mat

    # 2. Mat_Bench_Backsplash
    mat, nt, bsdf = _new_material("Mat_Bench_Backsplash")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.015, 0.016, 0.019, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.42,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(nt, bsdf, scale=120.0, detail=5.0, strength=0.04, distance=0.0006)
    mats[mat.name] = mat

    # 3. Mat_Wall_Panels
    mat, nt, bsdf = _new_material("Mat_Wall_Panels")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.012, 0.014, 0.018, 1.0),
            "Metallic": 0.05,
            "Roughness": 0.68,
            "IOR": 1.48,
        },
    )
    _add_noise_bump(nt, bsdf, scale=28.0, detail=5.0, strength=0.06, distance=0.001)
    mats[mat.name] = mat

    # 4. Mat_Cast_Iron — pebbled sand-cast Voronoi + Noise bump
    mat, nt, bsdf = _new_material("Mat_Cast_Iron")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.045, 0.047, 0.052, 1.0),
            "Metallic": 0.78,
            "Roughness": 0.54,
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
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noi.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], add_node.inputs[0])
    nt.links.new(noi.outputs["Factor"], add_node.inputs[1])
    nt.links.new(add_node.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats[mat.name] = mat

    # 5. Mat_Machined_Brass — warm turned brass + lathe-turn Wave bump
    mat, nt, bsdf = _new_material("Mat_Machined_Brass")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.76, 0.56, 0.20, 1.0),
            "Metallic": 0.95,
            "Roughness": 0.26,
            "IOR": 1.50,
            "Anisotropic": 0.35,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-660, -240)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.location = (-420, -240)
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 35.0
    wave.inputs["Distortion"].default_value = 1.2
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-160, -240)
    bump.inputs["Strength"].default_value = 0.04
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

    # 7. Mat_Tempered_Steel — packed rainbow LUT for 100% Cycles + glTF parity
    mat, nt, bsdf = _new_material("Mat_Tempered_Steel")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.54, 0.48, 0.44, 1.0),
            "Metallic": 0.94,
            "Roughness": 0.22,
            "IOR": 1.50,
            "Anisotropic": 0.30,
            "Thin Film Thickness": 240.0,
            "Thin Film IOR": 1.60,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 140)
    tex_heat = _add_image_node(nt, bl_images["steel_heat_temper"], location=(-280, 140), extension="EXTEND")
    nt.links.new(tc.outputs["UV"], tex_heat.inputs["Vector"])
    nt.links.new(tex_heat.outputs["Color"], bsdf.inputs["Base Color"])
    _add_noise_bump(nt, bsdf, scale=160.0, detail=5.0, strength=0.025, distance=0.00015)
    mats[mat.name] = mat

    # 8. Mat_Tempered_Steel_Subtle — Argon & Neon pedestals
    mat, nt, bsdf = _new_material("Mat_Tempered_Steel_Subtle")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.62, 0.63, 0.66, 1.0),
            "Metallic": 0.94,
            "Roughness": 0.20,
            "IOR": 1.50,
            "Thin Film Thickness": 110.0,
            "Thin Film IOR": 1.55,
        },
    )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-560, 140)
    tex_heat_s = _add_image_node(
        nt, bl_images["steel_heat_temper_subtle"], location=(-280, 140), extension="EXTEND"
    )
    nt.links.new(tc.outputs["UV"], tex_heat_s.inputs["Vector"])
    nt.links.new(tex_heat_s.outputs["Color"], bsdf.inputs["Base Color"])
    _add_noise_bump(nt, bsdf, scale=160.0, detail=5.0, strength=0.02, distance=0.00015)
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
            "Roughness": 0.07,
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
            "Roughness": 0.025,
            "IOR": 1.47,
            "Transmission Weight": 0.98,
            "Specular IOR Level": 0.55,
            "Coat Weight": 0.15,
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
            "Base Color": (0.34, 0.075, 0.045, 1.0),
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
            "Base Color": (0.032, 0.034, 0.038, 1.0),
            "Metallic": 0.22,
            "Roughness": 0.48,
            "IOR": 1.50,
        },
    )
    _add_noise_bump(
        nt,
        bsdf,
        scale=320.0,
        detail=12.0,
        roughness=0.72,
        distortion=1.8,
        strength=0.32,
        distance=0.0006,
    )
    mats[mat.name] = mat

    # 15 & 16. Mat_Plaque_Argon & Mat_Plaque_Neon
    for ch_key, mat_name in (("argon", "Mat_Plaque_Argon"), ("neon", "Mat_Plaque_Neon")):
        mat, nt, bsdf = _new_material(mat_name)
        _set_bsdf(
            bsdf,
            **{
                "Base Color": (0.14, 0.14, 0.16, 1.0),
                "Metallic": 0.55,
                "Roughness": 0.32,
                "IOR": 1.50,
                "Coat Weight": 0.05,
                "Coat Roughness": 0.25,
            },
        )
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-560, 140)
        tex_p = _add_image_node(nt, bl_images[f"plaque_{ch_key}"], location=(-280, 140), extension="CLIP")
        nt.links.new(tc.outputs["UV"], tex_p.inputs["Vector"])
        nt.links.new(tex_p.outputs["Color"], bsdf.inputs["Base Color"])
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
            "Base Color": (0.22, 0.025, 0.028, 1.0),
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

    # 22. Mat_Jewel_Amethyst (OFF at rest; M3 keys Emission Strength -> 18.0)
    mat, nt, bsdf = _new_material("Mat_Jewel_Amethyst")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.48, 0.24, 0.85, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.05,
            "IOR": 1.56,
            "Transmission Weight": 0.88,
            "Coat Weight": 0.30,
            "Coat Roughness": 0.03,
            "Emission Color": (0.76, 0.68, 1.00, 1.0),
            "Emission Strength": 0.0,
        },
    )
    mats[mat.name] = mat

    # 23. Mat_Jewel_Ruby (OFF at rest; M3 keys Emission Strength -> 18.0)
    mat, nt, bsdf = _new_material("Mat_Jewel_Ruby")
    _set_bsdf(
        bsdf,
        **{
            "Base Color": (0.75, 0.05, 0.04, 1.0),
            "Metallic": 0.0,
            "Roughness": 0.05,
            "IOR": 1.56,
            "Transmission Weight": 0.88,
            "Coat Weight": 0.30,
            "Coat Roughness": 0.03,
            "Emission Color": (1.00, 0.36, 0.08, 1.0),
            "Emission Strength": 0.0,
        },
    )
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
                "Base Color": (0.78, 0.72, 0.56, 1.0),
                "Metallic": 0.0,
                "Roughness": 0.82,
                "IOR": 1.45,
                "Diffuse Roughness": 0.35,
                "Subsurface Weight": 0.05,
                "Sheen Weight": 0.08,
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
