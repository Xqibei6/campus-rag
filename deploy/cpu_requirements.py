"""Build the hashed Linux/amd64 CPU dependency tree for the Docker image."""

import argparse
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import tomllib

TORCH = "2.8.0"
CPU_HASH = "cb06175284673a581dd91fb1965662ae4ecaba6e5c357aa0ea7bb8b84b6b7eeb"
WHEEL = f"torch-{TORCH}+cpu-cp311-cp311-manylinux_2_28_x86_64.whl"


def cpu_requirements():
    packages = tomllib.loads(Path("uv.lock").read_text())["package"]
    if {p["version"] for p in packages if p["name"] == "torch"} != {TORCH}:
        raise ValueError("更新 CPU wheel 及其校验值后再构建")
    exclude = {p["name"] for p in packages if p["name"].startswith("nvidia-")}
    exclude.update(("torch", "triton"))
    command = ["uv", "export", "--locked", "--no-dev", "--no-emit-project",
               "--no-header", "--no-annotate"]
    for name in sorted(exclude):
        command.extend(("--no-emit-package", name))
    return subprocess.check_output(command, text=True)


def install(target, wheels):
    if (sys.version_info[:2] != (3, 11) or sys.platform != "linux"
            or platform.machine() != "x86_64"):
        raise RuntimeError("需要 Linux x86_64 和 Python 3.11")
    command = ["uv", "pip", "install", "--python", sys.executable, "--target", str(target),
               "--require-hashes", "--only-binary", ":all:", "--no-deps", "-r", "-"]
    subprocess.run(command, input=cpu_requirements(), text=True, check=True)
    if wheels:
        command.extend(["--no-index", "--find-links", str(wheels)])
    else:
        command.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
    subprocess.run(command, input=f"torch=={TORCH}+cpu --hash=sha256:{CPU_HASH}\n",
                   text=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-build", action="store_true",
                        help="Prepare dependencies with the WSL uv cache, then build the image")
    parser.add_argument("--wheels", type=Path, help="Local directory containing " + WHEEL)
    args = parser.parse_args()
    if not args.cached_build:
        install(Path("/packages"), args.wheels)
        return
    with tempfile.TemporaryDirectory(prefix="campus-cpu-") as directory:
        install(Path(directory) / "packages", args.wheels)
        subprocess.run(["docker", "build", "--build-context", f"prepared={directory}",
                        "--build-arg", "PACKAGE_SOURCE=prepared", "-t", "campus-rag:day17", "."],
                       check=True)


if __name__ == "__main__":
    main()
