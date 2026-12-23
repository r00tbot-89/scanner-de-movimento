#!/usr/bin/env bash
set -euo pipefail

# Lê os 3 posicionais principais (com defaults) e guarda o restante para repassar ao Python.
FONTE="${1:-0}"
SAIDA="${2:-saida.mp4}"
JSON_OUT="${3:-mapa_movimento.json}"

EXTRA_ARGS=()
if [[ $# -gt 3 ]]; then
    EXTRA_ARGS=("${@:4}")
fi

# Compila o núcleo C++ (motion_core) antes de executar para garantir o .so atualizado.
cmake -B build -DCMAKE_BUILD_TYPE=Release >&2
cmake --build build --config Release -- -j"$(nproc)" >&2

# Executa o renderizador com o módulo compilado no PYTHONPATH.
PYTHONPATH=build python3 render.py "$FONTE" "$SAIDA" "$JSON_OUT" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

# Só valida consistência quando um arquivo JSON final existe e não é sentinela/stdout.
if [[ "$JSON_OUT" != ".." && "$JSON_OUT" != "-" && -f "$JSON_OUT" ]]; then
    if [[ "$SAIDA" == ".." || "$SAIDA" == "-" ]]; then
        python3 check_scan.py "$JSON_OUT"
    else
        python3 check_scan.py "$JSON_OUT" "$SAIDA"
    fi
fi
