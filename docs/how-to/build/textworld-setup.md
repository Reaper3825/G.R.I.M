# TextWorld dependency setup

The pinned image supplies the Linux shell for Live Sandbox's terminal provider
and the installed rules for offline action-catalog generation. See
[Live World](../../reference/world/live-world.md) and [action inspection](../world/world-lab.md#built-in-action-inspection).

## Dependency ownership

- C++ libraries remain managed by the root `vcpkg.json` manifest and existing
  toolchain. TextWorld is a Python/Linux application, not a Windows C++ port;
  this setup does not add an overlay port or run vcpkg/CMake.
- Source follows the existing Git submodule convention: `external/textworld`,
  upstream release `1.7.0`, commit
  `9fce9ee107fa042ef2656e41e0b362450a35ecd8`.
- Docker installs the official TextWorld 1.7.0 Linux x86_64 wheel using the URL
  and SHA-256 in `scripts/textworld/requirements.txt`. The wheel bundles Inform
  compiler assets, avoiding the source installer’s legacy HTTP download.
- Python dependencies are isolated in the image, separate from the existing
  TTS/RL environments and `resources/python/requirements.txt`.
- TextWorld itself is pinned. The Python base-image tag, Debian packages, and
  transitive Python dependencies are not fully locked. The resolved Python
  package list is saved at `/opt/grim-textworld/installed-packages.txt` in the
  image. This is not a claim of bit-for-bit reproducible builds.

## Windows setup

Install and start Docker Desktop using Linux containers. Hardware virtualization
and Docker's chosen Linux backend must be available. Docker installation is
managed by the user; the setup script does not install it or change OS features.

From the repository root in PowerShell:

```powershell
git submodule update --init external/textworld
./scripts/setup_textworld.ps1
```

This builds only `grim-textworld:1.7.0` using the small `scripts/textworld`
build context, then runs the standalone smoke check. It does not send the GRIM
repository, models, or configuration to Docker. The Linux amd64 platform is
explicit because the pinned wheel targets x86_64.

To rerun verification without building:

```powershell
./scripts/setup_textworld.ps1 -CheckOnly
```

The check generates a deterministic small `.z8` game, compiles it, resets the
environment, executes `look`, plays the generated walkthrough to a win, resets
again, and closes the environment. Walkthrough access is only for installation
verification. No model is involved. Games are temporary and removed afterwards.
The test container has networking disabled and no workspace mounts.

Successful output includes `"status": "passed"`. Import success alone does not
establish that game compilation and execution work.

## macOS setup

Install and start Docker Desktop. On Apple Silicon, Docker runs the pinned
Linux x86_64 TextWorld image through its platform emulation because the official
TextWorld 1.7.0 wheel is x86_64-only.

From the repository root:

```bash
docker build --platform linux/amd64 \
  -t grim-textworld:1.7.0 scripts/textworld
docker run --rm --platform linux/amd64 --network none \
  grim-textworld:1.7.0
```

The second command runs the same standalone compilation/gameplay smoke check as
the Windows setup script. Successful output includes `"status": "passed"`.
## Standalone use

```powershell
docker run --rm -it --network none grim-textworld:1.7.0 bash
```

The terminal provider runs a fresh container for each Sandbox invocation and
mounts the Live session's staged drives.

Upstream: https://github.com/microsoft/TextWorld/tree/1.7.0

TextWorld is MIT-licensed; its bundled/dependent components have their own
licenses (including Inform and Jericho). See the upstream README and license
files when distributing the image.
