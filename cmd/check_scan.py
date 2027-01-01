#!/usr/bin/env python3
#Checagem de scan para ver se tudo esta conforme o esperado

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import cv2
import numpy as np


def _cor_presente_na_borda(
    frame_bgr: np.ndarray,
    caixa: dict[str, int],
    cor_bgr: list[int],
    tolerancia: int = 35,
) -> bool:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(caixa.get("x", 0)))
    y1 = max(0, int(caixa.get("y", 0)))
    x2 = min(w - 1, x1 + max(1, int(caixa.get("w", 1))))
    y2 = min(h - 1, y1 + max(1, int(caixa.get("h", 1))))
    if x2 <= x1 or y2 <= y1:
        return False

    # Amostra uma faixa fina ao redor do perímetro da caixa onde o contorno/retângulo é desenhado
    m = max(2, int(margem_px))
    faixa_top = frame_bgr[max(0, y1 - 2) : min(h, y1 + 3), x1 : x2 + 1]
    faixa_bot = frame_bgr[max(0, y2 - 2) : min(h, y2 + 3), x1 : x2 + 1]
    faixa_esq = frame_bgr[y1 : y2 + 1, max(0, x1 - 2) : min(w, x1 + 3)]
    faixa_dir = frame_bgr[y1 : y2 + 1, max(0, x2 - 2) : min(w, x2 + 3)]

    amostras = [a.reshape(-1, 3) for a in (faixa_top, faixa_bot, faixa_esq, faixa_dir) if a.size > 0]
    if not amostras:
        return False

    pixels = np.vstack(amostras).astype(np.int16)
    alvo = np.array(cor_bgr[:3], dtype=np.int16)
    dist_max = np.max(np.abs(pixels - alvo), axis=1)
    return bool(np.any(dist_max <= tolerancia))


def validar_video_vs_mapa(
    caminho_video: str,
    caminho_json: str,
    passo_amostra: int = 10,
) -> tuple[bool, list[str], dict[str, Any]]:
    erros: list[str] = []

    if not os.path.isfile(caminho_json):
        return False, [f"JSON não encontrado: {caminho_json}"], {}
    if not os.path.isfile(caminho_video):
        return False, [f"Vídeo não encontrado: {caminho_video}"], {}

    try:
        with open(caminho_json, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except Exception as exc:
        return False, [f"JSON inválido: {exc}"], {}

    quadros = dados.get("quadros")
    if not isinstance(quadros, list) or not quadros:
        return False, ["JSON não contém lista 'quadros' preenchida (rode com --save-json)"], {}

    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        return False, [f"Não foi possível abrir o vídeo: {caminho_video}"], {}

    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    largura_video = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    altura_video = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    total_json = int(dados.get("total_quadros", len(quadros)))
    if len(quadros) != total_json:
        erros.append(f"len(quadros)={len(quadros)} difere de total_quadros={total_json}")

    q0 = quadros[0]
    if largura_video > 0 and int(q0.get("largura", largura_video)) != largura_video:
        erros.append(f"Largura diverge: video={largura_video} vs json={q0.get('largura')}")
    if altura_video > 0 and int(q0.get("altura", altura_video)) != altura_video:
        erros.append(f"Altura diverge: video={altura_video} vs json={q0.get('altura')}")

    modo_scan = str(dados.get("modo_scan", "hibrido"))
    checar_borda = modo_scan in ("caixa", "hibrido")

    quadros_lidos = 0
    rotas_verificadas = 0
    rotas_divergentes = 0
    soma_frags = 0
    total_rotas = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if quadros_lidos >= len(quadros):
                erros.append(f"Vídeo tem mais quadros ({quadros_lidos + 1}) que o JSON ({len(quadros)})")
                break

            reg = quadros[quadros_lidos]
            nq = int(reg.get("numero_quadro", quadros_lidos + 1))
            if nq != quadros_lidos + 1:
                erros.append(f"Dessincronia de índice no quadro {quadros_lidos + 1}: json diz {nq}")

            rotas = reg.get("rotas", [])
            for r in rotas:
                total_rotas += 1
                soma_frags += int(r.get("fragmentos_fundidos", 1))

            if checar_borda and rotas and (quadros_lidos % max(1, passo_amostra) == 0):
                for r in rotas:
                    rotas_verificadas += 1
                    cor = r.get("cor_bgr", [0, 255, 0])
                    if not _cor_presente_na_borda(frame, r.get("caixa", {}), cor):
                        rotas_divergentes += 1

            quadros_lidos += 1
    finally:
        cap.release()

    if total_video == 0 and quadros_lidos != total_json:
        erros.append(f"Quadros lidos no vídeo ({quadros_lidos}) != total_quadros no JSON ({total_json})")

    if quadros_lidos != total_json:
        erros.append(f"Quadros lidos no vídeo ({quadros_lidos}) != total_quadros no JSON ({total_json})")
    elif total_video > 0 and abs(total_video - quadros_lidos) > 1:
        # CAP_PROP_FRAME_COUNT pode ser estimativa em alguns MP4/AVI
        metricas_avisos_meta = True

    if rotas_verificadas > 0:
        taxa_erro_visual = rotas_divergentes / rotas_verificadas
        if taxa_erro_visual > 0.25:
            erros.append(
                f"Divergência visual alta entre vídeo e JSON: {rotas_divergentes}/{rotas_verificadas} rotas sem overlay esperado"
            )

    encerrados = dados.get("objetos_encerrados", [])
    duracao_media_id = (
        round(sum(float(o.get("quadros_vistos", 0)) for o in encerrados) / len(encerrados), 2)
        if encerrados
        else 0.0
    )

    metricas = {
        "quadros_video": quadros_lidos,
        "quadros_json": len(quadros),
        "rotas_verificadas": rotas_verificadas,
        "rotas_divergentes": rotas_divergentes,
        "fragmentacao_media": round(soma_frags / total_rotas, 3) if total_rotas else 0.0,
        "objetos_encerrados": len(encerrados),
        "quadros_medios_por_id": duracao_media_id,
    }
    return len(erros) == 0, erros, metricas


def main() -> int:
    parser = argparse.ArgumentParser(description="Compara saida.mp4 contra mapa.json")
    parser.add_argument("video_path", nargs="?", default="out/saida_compactada.mp4")
    parser.add_argument("json_path", nargs="?", default="out/mapa_movimento.json")
    parser.add_argument("--passo-amostra", type=int, default=10, help="Checa 1 a cada N quadros")
    args = parser.parse_args()

    ok, erros, metricas = validar_video_vs_mapa(
        args.video_path,
        args.json_path,
        passo_amostra=args.passo_amostra,
    )
    print(json.dumps({"ok": ok, "metricas": metricas}, ensure_ascii=False))
    if ok:
        return 0

    for e in erros:
        print(f"ERRO: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
