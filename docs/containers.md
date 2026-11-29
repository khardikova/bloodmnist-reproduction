# Docker packaging

## Build

Use Ubuntu/WSL and run these tasks from the project root:

1. `pixi run container-pin` pulls the official ghcr.io/prefix-dev/pixi:0.84.2
   image for linux/amd64, checks its Pixi version, and saves its registry digest
   to containers/base-image.txt. Commit this file. Existing pins are reused.
2. `pixi run container-build` passes that digest into containers/Dockerfile.
   Pixi installs the default environment with --locked; no dependency solving
   or lockfile update is allowed. Unit tests run inside the image. It receives
   the local tag bloodmnist-reproduction:0.1.0. No registry upload occurs.
3. `pixi run container-check` evaluates the three released checkpoints both
   locally and in the image, then compares their results.

The first build downloads another copy of the locked packages and may take
several minutes and several GB of disk. Dataset/checkpoint downloads are not
part of the build. .dockerignore permits only source and metadata; the 1.5 GB
weight archive, the host .pixi environment, .git and existing results stay out.
The image retains the project environment, including reporting software.

The build records its image ID, base digest, platform and source hashes in
results/container-build.json. Verification uses that exact image ID, not a
potentially changed tag. Changing sources or the environment requires a rebuild.
Digest pinning and the lockfile constrain inputs; byte-identical rebuilt Docker
images are not promised. Generated build records are ignored by Git.

## Runtime validation

The check invokes scripts/evaluate_checkpoints.py directly: no download or
training task dependencies run. A current matching host result may be reused;
otherwise host inference runs again. Training-demo outputs are untouched.

The container has networking disabled during evaluation. Only data/raw is
mounted read-only, with a separate writable results directory. It runs using
the caller's UID/GID to avoid root-owned output files. Code, metadata and the
environment come from the image; mounting the whole project over /app would
hide that environment and is deliberately avoided.

Each validation attempt has its own results/container-validation/<UTC timestamp>/
directory. Failed attempts remain for inspection and do not update latest.json.
Successful comparisons record both full run fingerprints, the image ID, base
digest, build-source hashes, comparison tolerances, and per-run maximum probability
differences in comparison.json. The usual released-evaluation manifests remain
available inside that attempt's results/ subdirectory.

Checks require exactly matching scientific inputs, lockfile, Python/library
versions and model code; sample order, true labels and predicted labels must
match exactly. Probabilities use atol=1e-6 and rtol=1e-5, while accuracy and AUC
use absolute tolerance 1e-8. These tolerances are predefined, not adjusted to
make a particular run pass. An unexplained discrepancy stops validation.
All recorded result-file hashes are verified before comparison.

This validates inference on the same machine under host and container software
environments. It does not validate training portability, report rendering inside
Docker, or generalization to other hardware. The image includes reporting tools,
but HTML rendering in Docker is a separate future check.

If Docker reports permission denied, stop and resolve access rather than running
the entire project with sudo. If the pinned version tag is unavailable or an
install/test fails, preserve the error and inspect it; do not silently substitute
an old Pixi version or remove --locked.

References:
- https://pixi.sh/latest/deployment/container/
- https://github.com/prefix-dev/pixi-docker
- https://docs.docker.com/engine/storage/bind-mounts/
