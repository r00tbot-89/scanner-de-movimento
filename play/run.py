#!/usr/bin/env python3
#onde fica a parte principal em lancar todo o projeto de uma vez

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    compile_dir = os.path.join(raiz, "compile")
    build_dir = os.path.join(compile_dir, "build")
    cache_path = os.path.join(build_dir, "CMakeCache.txt")
    render_path = os.path.join(raiz, "cmd", "render.py")

    if os.environ.get("SKIP_BUILD", "0") != "1":
        if not os.path.exists(cache_path) or os.environ.get("FORCE_CONFIGURE", "0") == "1":
            subprocess.run(
                ["cmake", "-S", compile_dir, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release"],
                check=True,
                stdout=sys.stderr,
            )
        nproc = str(os.cpu_count() or 2)
        subprocess.run(
            ["cmake", "--build", build_dir, "--config", "Release", "--", f"-j{nproc}"],
            check=True,
            stdout=sys.stderr,
        )

    env = os.environ.copy()
    paths = [raiz, build_dir]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)

    proc = subprocess.run([sys.executable, render_path, *sys.argv[1:]], env=env)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
