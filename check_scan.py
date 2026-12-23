#!/usr/bin/env python3
import json
import os
import subprocess
import sys

caminho_json = sys.argv[1] if len(sys.argv) > 1 else "mapa_movimento.json"
caminho_video_arg = sys.argv[2] if len(sys.argv) > 2 else None

with open(caminho_json, "r", encoding="utf-8") as f:
    dados = json.load(f)

cfg = dados["configuracao"]
w, h = cfg["largura"], cfg["altura"]
# Prioriza o vídeo efetivamente gravado no JSON; em modos sem vídeo (ex.: --jsonl), não valida MP4.
caminho_video = cfg.get("video_saida") if "video_saida" in cfg else caminho_video_arg
erros = []

# 1. Dimensão do vídeo (apenas quando há vídeo de saída esperado)
if caminho_video:
    if not os.path.exists(caminho_video):
        erros.append(f"Vídeo esperado não encontrado: {caminho_video}")
    else:
        try:
            out = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height",
                    "-of", "csv=p=0:s=x", caminho_video,
                ],
                text=True,
            ).strip()
            if out != f"{w}x{h}":
                erros.append(f"Dimensão divergente: JSON={w}x{h}, MP4={out}")
        except Exception as exc:
            erros.append(f"Falha ao inspecionar vídeo com ffprobe: {exc}")

# 2. Integridade de objetos e intervalos temporais
objs = {o["id_objeto"]: o for o in dados.get("objetos_rastreados", [])}
for q in dados.get("quadros", []):
    t = q["tempo_seg"]
    for r in q.get("rotas", []):
        oid = r["id_objeto"]
        if oid not in objs:
            erros.append(f"Objeto #{oid} no quadro {q['quadro']} ausente em objetos_rastreados")
            continue
        o = objs[oid]
        if not (o["inicio_seg"] <= t <= o["fim_seg"] + 1e-6):
            erros.append(f"Tempo fora do intervalo para #{oid}: t={t} fora [{o['inicio_seg']}, {o['fim_seg']}]")

        c = r["caixa"]
        if c["x"] < 0 or c["y"] < 0 or (c["x"] + c["w"]) > w or (c["y"] + c["h"]) > h:
            erros.append(f"Caixa fora do quadro no #{oid} (Q{q['quadro']}): {c}")

if erros:
    print("FALHOU:")
    print(erros)
    for e in erros[:20]:
        print(" -", e)
    sys.exit(1)
else:
    print("nem um erro foi encontrado")

status_video = caminho_video if caminho_video else "sem-video"
print(
    f"OK | {len(objs)} objetos | {len(dados.get('quadros', []))} quadros com movimento | "
    f"{w}x{h} | {status_video}"
)
