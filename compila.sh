#!/usr/bin/env bash
cmake --build compile/build --config Release -- -j"$(nproc)"
PYTHONPATH=. python3 cmd/render.py video3.mp4 out/teste_limpo.mp4 --no-gui
