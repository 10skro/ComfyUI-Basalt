"""Run after a clone or install: fetch the Git LFS engine binary when the clone
left bin/basalt.exe as a ~130-byte pointer file. Standard library only."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "bin" / "basalt.exe"
POINTER_MARK = b"version https://git-lfs.github.com/spec/v1"


def main():
    if not ENGINE.exists() or ENGINE.stat().st_size > 1_000_000:
        return
    if not ENGINE.read_bytes().startswith(POINTER_MARK):
        return
    if not shutil.which("git"):
        print("[comfyui-basalt] bin/basalt.exe is a Git LFS pointer and git is not on PATH: "
              "install Git LFS, then run 'git lfs pull' inside this folder.", file=sys.stderr)
        return
    subprocess.run(["git", "lfs", "install", "--local"], cwd=str(ROOT), check=False)
    subprocess.run(["git", "lfs", "pull"], cwd=str(ROOT), check=False)
    if ENGINE.stat().st_size > 1_000_000:
        print("[comfyui-basalt] fetched the engine binary with Git LFS.")
    else:
        print("[comfyui-basalt] bin/basalt.exe is still a pointer: install Git LFS and run "
              "'git lfs pull' inside this folder, or download the repository ZIP.", file=sys.stderr)


if __name__ == "__main__":
    main()