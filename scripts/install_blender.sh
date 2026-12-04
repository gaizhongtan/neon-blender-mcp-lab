#!/usr/bin/env bash
set -euo pipefail

BLENDER_VERSION="${BLENDER_VERSION:-5.2.5}"
BLENDER_SERIES="${BLENDER_SERIES:-5.2}"
TARBALL="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
CHECKSUM_FILE="blender-${BLENDER_VERSION}.sha256"
BASE_URL="${BLENDER_BASE_URL:-https://download.blender.org/release/Blender${BLENDER_SERIES}}"
BLENDER_URL="${BLENDER_URL:-${BASE_URL}/${TARBALL}}"
CHECKSUM_URL="${BLENDER_CHECKSUM_URL:-${BASE_URL}/${CHECKSUM_FILE}}"
PINNED_SHA256="${BLENDER_SHA256:-6a93f1316ea794dec3027129fbc05f48b368184be25a8f993dd0301a6020a204}"
INSTALL_DIR="${BLENDER_INSTALL_DIR:-/opt/blender-${BLENDER_VERSION}}"
SYMLINK_PATH="${BLENDER_SYMLINK_PATH:-/usr/local/bin/blender}"

FORCE=0
SKIP_VERIFY=0

for arg in "$@"; do
  case "$arg" in
    --force)
      FORCE=1
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      ;;
    -h|--help)
      cat <<EOF
Usage: $0 [--force] [--skip-verify]

Idempotently installs official Blender ${BLENDER_VERSION} LTS to ${INSTALL_DIR}
(symlinked at ${SYMLINK_PATH}) and ffmpeg via apt-get, outside the git repo,
then runs a live Cycles CPU + OIDN + AgX - Punchy + Blender 5.2 Fog Glow + glTF verification.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

SUDO=""
if [[ "${EUID}" -ne 0 ]]; then
  SUDO="sudo"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/install-blender-${BLENDER_VERSION}.XXXXXX")"
STAGE_DIR=""

cleanup() {
  rm -rf "${TMP_DIR}"
  if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
    ${SUDO} rm -rf "${STAGE_DIR}" || true
  fi
}
trap cleanup EXIT

need_blender_install=1
if [[ "${FORCE}" -eq 0 && -x "${INSTALL_DIR}/blender" ]]; then
  if "${INSTALL_DIR}/blender" --version </dev/null 2>/dev/null | head -n 1 | grep -q "Blender ${BLENDER_VERSION}"; then
    need_blender_install=0
    echo "[install_blender] Blender ${BLENDER_VERSION} already installed at ${INSTALL_DIR}"
    current_target=""
    if [[ -L "${SYMLINK_PATH}" ]]; then
      current_target="$(readlink -f "${SYMLINK_PATH}" || true)"
    fi
    if [[ "${current_target}" != "${INSTALL_DIR}/blender" ]]; then
      ${SUDO} ln -sfn "${INSTALL_DIR}/blender" "${SYMLINK_PATH}"
      echo "[install_blender] Updated symlink ${SYMLINK_PATH} -> ${INSTALL_DIR}/blender"
    fi
  fi
fi

if [[ "${need_blender_install}" -eq 1 ]]; then
  echo "[install_blender] Downloading official Blender ${BLENDER_VERSION} LTS checksum & tarball..."
  curl -fSL --retry 3 --retry-delay 2 -o "${TMP_DIR}/${CHECKSUM_FILE}" "${CHECKSUM_URL}"
  expected_line="$(grep -E "  ${TARBALL}\$" "${TMP_DIR}/${CHECKSUM_FILE}" || true)"
  if [[ -z "${expected_line}" ]]; then
    echo "[install_blender] ERROR: ${TARBALL} not found in ${CHECKSUM_URL}" >&2
    exit 1
  fi
  upstream_sha256="$(printf '%s\n' "${expected_line}" | awk '{print $1}')"
  if [[ "${upstream_sha256}" != "${PINNED_SHA256}" ]]; then
    echo "[install_blender] ERROR: upstream SHA-256 (${upstream_sha256}) != pinned SHA-256 (${PINNED_SHA256})" >&2
    exit 1
  fi

  curl -fSL --retry 3 --retry-delay 2 -o "${TMP_DIR}/${TARBALL}" "${BLENDER_URL}"
  printf '%s  %s\n' "${PINNED_SHA256}" "${TMP_DIR}/${TARBALL}" | sha256sum -c -

  STAGE_DIR="$(dirname "${INSTALL_DIR}")/.blender-${BLENDER_VERSION}.staging.$$"
  echo "[install_blender] Extracting atomically to ${INSTALL_DIR}..."
  ${SUDO} rm -rf "${STAGE_DIR}"
  ${SUDO} mkdir -p "${STAGE_DIR}"
  ${SUDO} tar -xJf "${TMP_DIR}/${TARBALL}" --strip-components=1 -C "${STAGE_DIR}"
  ${SUDO} rm -rf "${INSTALL_DIR}"
  ${SUDO} mv "${STAGE_DIR}" "${INSTALL_DIR}"
  STAGE_DIR=""
  ${SUDO} ln -sfn "${INSTALL_DIR}/blender" "${SYMLINK_PATH}"
  echo "[install_blender] Installed Blender ${BLENDER_VERSION} at ${INSTALL_DIR} -> ${SYMLINK_PATH}"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[install_blender] Installing ffmpeg via apt-get..."
  ${SUDO} apt-get update -qq
  ${SUDO} DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg
else
  echo "[install_blender] ffmpeg already installed: $(ffmpeg -version | head -n 1)"
fi

if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
  echo "[install_blender] Verifying Blender ${BLENDER_VERSION} LTS & ffmpeg live..."
  blender_ver="$("${SYMLINK_PATH}" --version </dev/null | head -n 1)"
  echo "[install_blender] ${blender_ver}"
  if ! printf '%s\n' "${blender_ver}" | grep -q "Blender ${BLENDER_VERSION}"; then
    echo "[install_blender] ERROR: Expected Blender ${BLENDER_VERSION}, got: ${blender_ver}" >&2
    exit 1
  fi
  ffmpeg_ver="$(ffmpeg -version | head -n 1)"
  echo "[install_blender] ${ffmpeg_ver}"

  VERIFY_PNG="${TMP_DIR}/verify_cycles.png"
  VERIFY_GLB="${TMP_DIR}/verify_export.glb"

  "${SYMLINK_PATH}" --background --factory-startup --disable-autoexec --python-exit-code 1 --python-expr "
import os, sys, bpy, _cycles

assert bpy.app.version[:3] == (5, 2, 5), f'Unexpected Blender version: {bpy.app.version}'
assert sys.version_info[:2] == (3, 13), f'Unexpected bundled Python: {sys.version_info}'
assert getattr(_cycles, 'with_openimagedenoise', False), 'OpenImageDenoise (OIDN) not compiled in'

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 4
scene.cycles.use_adaptive_sampling = True
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPENIMAGEDENOISE'

scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Punchy'

scene.render.resolution_x = 64
scene.render.resolution_y = 64
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'

scene.render.use_compositing = True
scene.render.compositor_device = 'CPU'
tree = bpy.data.node_groups.new('VerifyComp', 'CompositorNodeTree')
scene.compositing_node_group = tree
rlayers = tree.nodes.new(type='CompositorNodeRLayers')
glare = tree.nodes.new(type='CompositorNodeGlare')
glare.inputs['Type'].default_value = 'Fog Glow'
glare.inputs['Quality'].default_value = 'Low'
glare.inputs['Threshold'].default_value = 0.8
glare.inputs['Size'].default_value = 0.5
glare.inputs['Strength'].default_value = 0.6
out = tree.nodes.new(type='NodeGroupOutput')
tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
tree.links.new(glare.inputs['Image'], rlayers.outputs['Image'])
tree.links.new(out.inputs['Image'], glare.outputs['Image'])

scene.render.filepath = '${VERIFY_PNG}'
bpy.ops.render.render(write_still=True)
with open('${VERIFY_PNG}', 'rb') as f:
    hdr = f.read(8)
assert hdr == b'\\x89PNG\\r\\n\\x1a\\n', f'Bad PNG header: {hdr!r}'

bpy.ops.export_scene.gltf(filepath='${VERIFY_GLB}', export_format='GLB')
with open('${VERIFY_GLB}', 'rb') as f:
    glb_hdr = f.read(4)
assert glb_hdr == b'glTF', f'Bad GLB header: {glb_hdr!r}'

print(
    'BLENDER_5_2_5_VERIFIED_OK',
    bpy.app.version_string,
    'PY=' + '.'.join(map(str, sys.version_info[:3])),
    'OIDN=True',
    'PNG=' + str(os.path.getsize('${VERIFY_PNG}')),
    'GLB=' + str(os.path.getsize('${VERIFY_GLB}')),
)
" </dev/null
fi

echo "[install_blender] Done."
