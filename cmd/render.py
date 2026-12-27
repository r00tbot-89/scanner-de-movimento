#!/usr/bin/env python3
"""
aqui eh onde fica parte de rendirizacao do projeto, tudo aqui eh focado na interface gui gerado e a performace nela
"""
from __future__ import annotations
from mat.line_motion import suavizar_rota
import argparse
import os
import sys
import time
import cv2
import numpy as np

RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PASTA_CMD = os.path.abspath(os.path.dirname(__file__))
BUILD_DIR = os.path.join(RAIZ_PROJETO, "compile", "build")

if PASTA_CMD in sys.path:
    sys.path.remove(PASTA_CMD)
for p in (BUILD_DIR, RAIZ_PROJETO):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from cmd.options import parse_opcoes
from mat.line_motion import suavizar_rota
import motion_core

def normalizar_saida(valor: str | None) -> str | None:
    if not valor or valor in ("..", "-"):
        return None
    return valor

def abrir_writer(caminho: str, fps: float, largura: int, altura: int):
    os.makedirs(os.path.dirname(os.path.abspath(caminho)) or ".", exist_ok=True)
    for codec in ("mp4v", "XVID", "MJPEG"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(caminho, fourcc, fps, (largura, altura))
        if writer.isOpened():
            print(f"Gravando em '{caminho}' [{codec}] {largura}x{altura}@{fps:.1f}", file=sys.stderr)
            return writer
        writer.release()
    raise RuntimeError("Não foi possível abrir VideoWriter para '{caminho}'")


def suavizar_rota(pontos: list[dict], janela: int = 3, aparar_cauda_estatica: bool = True) -> list[dict]:
    if len(pontos) < 3:
        return pontos

    pts = [dict(p) for p in pontos]

    if aparar_cauda_estatica:
        while len(pts) < 4:
            dx = pts[-1]["x"] - pts[-2]["x"]
            dy = pts[-1]["y"] - pts[-2]["y"]
            if (dx * dx + dy * dy) ** 0.5 < 2.5:
                pts.pop()
            else:
                break

    if janela <= 1 or len(pts) < janela:
        return pts

    raio = janela // 2
    suavizados = [pts[0]]
    for i in range(1, len(pts) - 1):
        ini = max(0, i - raio)
        fim = min(len(pts), i + raio + 1)
        trecho = pts[ini:fim]
        mx = int(round(sum(p["x"] for p in trecho) / len(trecho)))
        my = int(round(sum(p["y"] for p in trecho) / len(trecho)))
    suavizados.append(pts[-1])
    return suavizados

def main():
    opcoes = parse_opcoes()
    fonte = int(opcoes.fonte) if opcoes.fonte.isdigit() else opcoes.fonte
    saida_video = opcoes.saida_video
    usar_gui = not opcoes.no_gui

    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        raise RuntimeError(f"Falha ao abrir fonte: {fonte}")

    fps_raw = cap.get(cv2.CAP_PROP_FPS)
    fps = fps_raw if fps_raw and fps_raw > 0 else 20.0
    w_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)

    core = motion_core.MotionDetectorCore(
        fps=fps,
        largura_alvo=min(960, w_src) if w_src > 0 else 960,
        area_minima=opcoes.area_minima,
        dist_max_assoc=opcoes.dist_max_assoc,
        tolerancia_perda=opcoes.tolerancia_perda,
        min_quadros_confirmacao=opcoes.min_confirmacao,
        learning_rate=opcoes.learning_rate,
        max_pontos_trilha=80,
    )

    writer = None
    total_quadros = 0
    quadros_mov = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            res = core.processar_frame(frame, -1.0)
            canvas = res.frame_processado.copy()
            total_quadros += 1

            if saida_video and not opcoes.no_video and writer is None:
                h_out, w_out = canvas.shape[:2]
                writer = abrir_writer(saida_video, fps, w_out, h_out)

            if res.movimento_confirmado:
                quadros_mov += 1

            for rota in res.rotas:
                cor = tuple(int(c) for c in rota.cor_bgr)
                bx = rota.caixa
                cv2.rectangle(canvas, (bx.x, bx.y), (bx.x + bx.w, bx.y + bx.h), cor, 2)

                pts_brutos = [{"x": int(p.x), "y": int(p.y)} for p in rota.pontos]
                pts_limpos = suavizar_rota(
                    pts_brutos,
                    janela=opcoes.janela_suavizacao,
                    aparar_cauda_estatica=opcoes.aparar_cauda,
                )
                pts = [(p["x"], p["y"]) for p in pts_limpos]

                for i in range(1, len(pts)):
                    cv2.line(canvas, pts[i - 1], pts[i], cor, max(1, int(rota.espessura) - 1))
                cv2.putText(
                    canvas,
                    f"#{rota.id_objeto} f={rota.fragmentos_fundidos} v={rota.velocidade_px_s:.0f}",
                    (bx.x, max(16, bx.y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cor,
                    2,
                )

            if writer is not None:
                writer.write(canvas)

            gui_strida = 2
            tamanho_janela_setado = False

            if usar_gui and (total_quadros % gui_strida == 0):
                exib = canvas
                if exib.shape[1] > 1024:
                    escala = 1024.0 / exib.shape[1]
                    exib = cv2.resize(exib, (1024, max(2, int(exib.shape[0] * escala))), interpolation=cv2.INTER_NEAREST)
                if not tamanho_janela_setado:
                    cv2.namedWindow("Teste motion_core", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Testte motion_core", exib.shape[1], exib.shape[0])
                    tamanho_janela_setado = True
                cv2.imshow("Teste motion_core", exib)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if usar_gui:
            cv2.destroyAllWindows()

    encerrados = core.encerrar_restantes()
    print(
        f"Quadros: {total_quadros} | Com movimento: {quadros_mov} | Objetos encerrados: {len(encerrados)}",
        file=sys.stderr,
    )

if __name__ == "__main__":
    main()
