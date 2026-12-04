# Colab GPU Render Bridge (`gpu-render` branch)

This directory coordinates headless Blender 5.2.5 LTS Cycles **GPU (OptiX / CUDA)** rendering between the coding agent and a Google Colab GPU runtime over GitHub without any public tunnels or exposed ports.

## Directory Contract (Zero Merge Conflicts)

- `colab_gpu/jobs/<job_id>.json` — Written **only** by the coding agent to enqueue render jobs.
- `colab_gpu/worker_status.json` — Written **only** by the Colab GPU worker (GPU hardware probe, Cycles backend, live render progress, idle/running state).
- `colab_gpu/results/<job_id>/` — Written **only** by the Colab GPU worker (`result.json`, rendered PNG stills, MP4 clips/films, and contact sheets).

## Colab 1-Cell Launcher (Works for Public & Private Repos)

1. Create a GitHub **Fine-grained Personal Access Token** scoped **only** to `gaizhongtan/neon-blender-mcp-lab` with `Contents: Read and write`.
2. Add it to Google Colab **Secrets** (left sidebar key icon) as `GH_TOKEN` and enable Notebook access.
3. Select a GPU runtime (**Runtime → Change runtime type → T4 / L4 / A100**).
4. Optional: mount Google Drive so 715-frame intermediate caches survive disconnects (`drive.mount('/content/drive')`).
5. Paste and run:

```python
import os, stat, subprocess
from google.colab import userdata

# Optional: uncomment next 2 lines to persist 715-frame cache in Google Drive
# from google.colab import drive
# drive.mount('/content/drive')

token = userdata.get("GH_TOKEN").strip()
assert token, "Missing GH_TOKEN in Colab Secrets"
os.environ["GH_TOKEN"] = token
os.environ["GIT_TERMINAL_PROMPT"] = "0"

askpass = "/tmp/colab_bootstrap_askpass.sh"
with open(askpass, "w") as f:
    f.write("#!/bin/sh\ncase \"$1\" in *Username*|*username*) echo x-access-token;; *) printf '%s\\n' \"$GH_TOKEN\";; esac\n")
os.chmod(askpass, stat.S_IRWXU)
os.environ["GIT_ASKPASS"] = askpass

REPO = "/content/neon-blender-mcp-lab"
if not os.path.isdir(REPO):
    subprocess.run([
        "git", "clone", "--branch", "gpu-render", "--single-branch",
        "https://github.com/gaizhongtan/neon-blender-mcp-lab.git", REPO
    ], check=True)
else:
    subprocess.run(["git", "-C", REPO, "fetch", "origin", "gpu-render"], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-B", "gpu-render", "origin/gpu-render"], check=True)

os.chdir(REPO)
!python3 scripts/colab_gpu_worker.py --branch gpu-render --poll-sec 6
```
