#!/usr/bin/env python3
#aqui eh onde fica parte de rendirizacao do projeto, tudo aqui eh focado na interface gui gerado e a performace nela

from __future__ import annotations

import json
import os
import sys
from typing import Any

import cv2
import numpy as np

RAIZ_PROJETO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD_DIR = os.path.join(RAIZ_PROJETO, "compile", "build")
for p in (RAIZ_PROJETO, BUILD_DIR):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


from cmd.options import OpcoesScan, parse_opcoes
from mat.esp_motion import (
   avaliar_cruzamento_portal,
    construir_contornos_movimento,
    filtrar_rotas_duplicadas,
)
from mat.line_motion import (
    atualizar_rastro_multiponto,
    pontos_cobertura_objeto,
    recorte_visual_rota,
    suavizar_rota,
)
from mat.mov_motion import calcular_deslocamento_rota, resumir_quadro_movimento
import motion_core

NOME_JANELA = "Scanner de Movimento"


# redimencionamento da janela, se nao fica gigante :)
def ajustar_para_janela(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        return img
    escala = min(max_w / w, max_h / h, 1.0)
    novo_w = max(2, int(round(w * escala)))
    novo_h = max(2, int(round(h * escala)))
    novo_w -= novo_w % 2
    novo_h -= novo_h % 2
    if novo_w == w and novo_h == h:
        return img
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(img, (novo_w, novo_h), interpolation=interp)


def abrir_writer(caminho: str, fps: float, largura: int, altura: int) -> cv2.VideoWriter:
    os.makedirs(os.path.dirname(os.path.abspath(caminho)) or ".", exist_ok=True)
    for codec in ("mp4v", "XVID", "MJPG"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(caminho, fourcc, fps, (largura, altura))
        if writer.isOpened():
            print(f"Gravando em '{caminho}' [{codec}] {largura}x{altura}@{fps:.1f}", file=sys.stderr)
            return writer
        writer.release()
    raise RuntimeError(f"Não foi possível abrir VideoWriter para '{caminho}'")


def serializar_objeto_encerrado(obj: Any) -> dict[str, Any]:
    xp = obj.caixa_uniao
    return {
        "id_objeto": int(obj.id_objeto),
        "inicio_quadro": int(obj.inicio_quadro),
        "inicio_seg": float(obj.inicio_seg),
        "fim_quadro": int(obj.fim_quadro),
        "fim_seg": float(obj.fim_seg),
        "duracao_seg": float(obj.duracao_seg),
        "quadros_vistos": int(obj.quadros_vistos),
        "nivel_maximo": int(obj.nivel_maximo),
        "tipo_maximo": str(obj.tipo_maximo),
        "area_maxima": float(obj.area_maxima),
        "area_media": float(obj.area_media),
        "deslocamento_total_px": float(obj.deslocamento_total_px),
        "caixa_uniao": {"x": int(xp.x), "y": int(xp.y), "w": int(xp.w), "h": int(xp.h)},
    }


def desenhar_overlay(
    canvas: np.ndarray,
    rotas_render: list[dict[str, Any]],
    contornos: dict[int, list[tuple[int, int]]],
    historico_rastro: dict[int, list[tuple[int, int]]],
    opcoes: OpcoesScan,
    contagem_portal: int,
) -> None:
    h_img, w_img = canvas.shape[:2]

    if opcoes.linha_portal_norm is not None and opcoes.modo_scan in ("portais", "hibrido"):
        y_portal = int(round(opcoes.linha_portal_norm * h_img))
        cv2.line(canvas, (0, y_portal), (w_img, y_portal), (0, 255, 255), 2)
        cv2.putText(
            canvas,
            f"PORTAL ({contagem_portal})",
            (12, max(22, y_portal - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

    for r in rotas_render:
        obj_id = int(r["id_objeto"])
        cor = tuple(int(c) for c in r["cor_bgr"])
        bx = r["caixa"]
        pts = r["_pts_tuple"]
        esp = max(1, int(r["espessura"]) - 1)

        if opcoes.modo_scan in ("caixa", "hibrido"):
            poli = contornos.get(obj_id)
            if poli and len(poli) >= 3:
                arr_poli = np.array(poli, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [arr_poli], isClosed=True, color=cor, thickness=2)
            else:
                cv2.rectangle(canvas, (bx["x"], bx["y"]), (bx["x"] + bx["w"], bx["y"] + bx["h"]), cor, 2)

        pts_vis = recorte_visual_rota(pts, modo_linha=opcoes.modo_linha)
        if opcoes.modo_scan in ("caixa", "portais", "hibrido") and len(pts_vis) >= 2:
            for i in range(1, len(pts_vis)):
                cv2.line(canvas, pts_vis[i - 1], pts_vis[i], cor, esp)

        if opcoes.modo_scan in ("pontos", "hibrido"):
            rastro_mp = recorte_visual_rota(
                historico_rastro.get(obj_id, []),
                modo_linha=opcoes.modo_linha,
                janela_rastro=36,
            )
            for rx, ry in rastro_mp:
                cv2.circle(canvas, (rx, ry), 2, cor, -1)

            for px, py in r["_pts_cobertura"]:
                cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1)
                cv2.circle(canvas, (px, py), 2, cor, -1)

        label = f"#{obj_id} {r['porte_estimado'][0].upper()} f={r['fragmentos_fundidos']} v={r['velocidade_px_s']:.0f}"
        cv2.putText(
            canvas,
            label,
            (bx["x"], max(16, bx["y"] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            cor,
            2,
        )


def main() -> int:
    opcoes = parse_opcoes()
    fonte: int | str = int(opcoes.fonte) if opcoes.fonte.isdigit() else opcoes.fonte
    saida_video = None if opcoes.no_video else opcoes.saida_video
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

    if usar_gui:
        cv2.namedWindow(NOME_JANELA, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(NOME_JANELA, opcoes.max_tela_largura, opcoes.max_tela_altura)
        cv2.moveWindow(NOME_JANELA, 40, 40)

    writer: cv2.VideoWriter | None = None
    ultimo_tam_janela: tuple[int, int] | None = None
    ultimo_centroide_portal: dict[int, tuple[int, int]] = {}
    historico_rastro: dict[int, list[tuple[int, int]]] = {}
    ids_contados_portal: set[int] = set()
    contagem_portal = 0

    quadros_json: list[dict[str, Any]] = []
    encerrados_json: list[dict[str, Any]] = []
    total_quadros = 0
    quadros_mov = 0
    precisa_dados_json = opcoes.save_json or opcoes.jsonl

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            res = core.processar_frame(frame, -1.0)
            total_quadros += 1
            if res.movimento_confirmado:
                quadros_mov += 1

            rotas_raw: list[dict[str, Any]] = []
            ids_ativos_quadro: set[int] = set()

            for rota in res.rotas:
                pts_brutos = [(int(p.x), int(p.y)) for p in rota.pontos]
                pts_limpos = suavizar_rota(
                    pts_brutos,
                    janela=opcoes.janela_suavizacao,
                    aparar_cauda_estatica=opcoes.aparar_cauda,
                    como_dict=False,
                )
                pts_tuples = [(int(x), int(y)) for x, y in pts_limpos]
                pts_dicts = [{"x": x, "y": y} for x, y in pts_tuples]

                cx, cy = int(rota.centroide.x), int(rota.centroide.y)
                obj_id = int(rota.id_objeto)
                ids_ativos_quadro.add(obj_id)

                prev_pt = ultimo_centroide_portal.get(obj_id)
                if avaliar_cruzamento_portal(prev_pt, (cx, cy), opcoes.linha_portal_norm, res.altura):
                    if obj_id not in ids_contados_portal:
                        ids_contados_portal.add(obj_id)
                        contagem_portal += 1
                ultimo_centroide_portal[obj_id] = (cx, cy)

                bx = rota.caixa
                cn = rota.caixa_norm
                caixa_dict = {"x": int(bx.x), "y": int(bx.y), "w": int(bx.w), "h": int(bx.h)}
                pts_cob = pontos_cobertura_objeto(caixa_dict)
                atualizar_rastro_multiponto(historico_rastro, obj_id, pts_cob)

                rotas_raw.append(
                    {
                        "id_objeto": obj_id,
                        "area": float(rota.area),
                        "caixa": caixa_dict,
                        "caixa_norm": {
                            "x": float(cn.x),
                            "y": float(cn.y),
                            "w": float(cn.w),
                            "h": float(cn.h),
                        },
                        "centroide": {"x": cx, "y": cy},
                        "vx_s": float(rota.vx_s),
                        "vy_s": float(rota.vy_s),
                        "velocidade_px_s": float(rota.velocidade_px_s),
                        "confianca": float(rota.confianca),
                        "fragmentos_fundidos": int(rota.fragmentos_fundidos),
                        "nivel": int(rota.nivel),
                        "tipo_movimento": str(rota.tipo_movimento),
                        "cor_bgr": [int(c) for c in rota.cor_bgr],
                        "espessura": int(rota.espessura),
                        "duracao_objeto_seg": float(rota.duracao_objeto_seg),
                        "deslocamento_rota_px": calcular_deslocamento_rota(pts_dicts),
                        "pontos": pts_dicts,
                        "_pts_tuple": pts_tuples,
                        "_pts_cobertura": pts_cob,
                    }
                )

            for id_antigo in list(historico_rastro.keys()):
                if id_antigo not in ids_ativos_quadro:
                    del historico_rastro[id_antigo]
                    ultimo_centroide_portal.pop(id_antigo, None)

            rotas_render = filtrar_rotas_duplicadas(rotas_raw)
            resumo_mov = resumir_quadro_movimento(rotas_render)
            contornos = construir_contornos_movimento(rotas_render, res.largura, res.altura)

            precisa_canvas = (saida_video is not None) or usar_gui
            if precisa_canvas:
                canvas = res.frame_processado.copy()
                if saida_video and writer is None:
                    h_out, w_out = canvas.shape[:2]
                    writer = abrir_writer(saida_video, fps, w_out, h_out)

                desenhar_overlay(canvas, rotas_render, contornos, historico_rastro, opcoes, contagem_portal)

                if writer is not None:
                    writer.write(canvas)

                if usar_gui:
                    exibicao = ajustar_para_janela(canvas, opcoes.max_tela_largura, opcoes.max_tela_altura)
                    eh, ew = exibicao.shape[:2]
                    if ultimo_tam_janela != (ew, eh):
                        cv2.resizeWindow(NOME_JANELA, ew, eh)
                        ultimo_tam_janela = (ew, eh)
                    cv2.imshow(NOME_JANELA, exibicao)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

            for enc in res.objetos_encerrados:
                encerrados_json.append(serializar_objeto_encerrado(enc))
                obj_enc_id = int(enc.id_objeto)
                ids_contados_portal.discard(obj_enc_id)
                ultimo_centroide_portal.pop(obj_enc_id, None)

            if precisa_dados_json:
                rotas_json = [
                    {k: v for k, v in r.items() if not k.startswith("_")}
                    for r in rotas_render
                ]
                registro = {
                    "numero_quadro": int(res.numero_quadro),
                    "tempo_seg": float(res.tempo_seg),
                    "largura": int(res.largura),
                    "altura": int(res.altura),
                    "movimento_confirmado": bool(res.movimento_confirmado),
                    "energia_movimento": float(res.energia_movimento),
                    "energia_normalizada": float(res.energia_normalizada),
                    "snr_fundo": float(res.snr_fundo),
                    "objetos_ativos_qtd": int(res.objetos_ativos_qtd),
                    "contagem_portal": contagem_portal,
                    "resumo_movimento": resumo_mov,
                    "rotas": rotas_json,
                }
                if opcoes.jsonl:
                    print(json.dumps(registro, ensure_ascii=False))
                if opcoes.save_json:
                    quadros_json.append(registro)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if usar_gui:
            cv2.destroyAllWindows()

    for enc in core.encerrar_restantes():
        encerrados_json.append(serializar_objeto_encerrado(enc))
        ids_contados_portal.discard(int(enc.id_objeto))

    if opcoes.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(opcoes.saida_json)) or ".", exist_ok=True)
        payload = {
            "fonte": str(fonte),
            "fps": float(fps),
            "modo_scan": opcoes.modo_scan,
            "modo_linha": opcoes.modo_linha,
            "total_quadros": total_quadros,
            "total_quadros_com_movimento": quadros_mov,
            "contagem_portal": contagem_portal,
            "objetos_encerrados": encerrados_json,
            "quadros": quadros_json,
        }
        with open(opcoes.saida_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"JSON salvo em '{opcoes.saida_json}'", file=sys.stderr)

    print(
        f"Quadros: {total_quadros} | Com movimento: {quadros_mov} | Portal: {contagem_portal} | Encerrados: {len(encerrados_json)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
