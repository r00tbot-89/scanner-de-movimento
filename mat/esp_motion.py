#Parte responsavel pela parte de separar objetos pra melhor contagem
from __future__ import annotations

from typing import Any


def _iou_caixa(a: dict[str, int], b: dict[str, int]) -> float:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["w"], ay1 + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["w"], by1 + b["h"]

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, a["w"] * a["h"])
    area_b = max(1, b["w"] * b["h"])
    uniao = area_a + area_b - inter
    return inter / max(1, uniao)


def filtrar_rotas_duplicadas(
    rotas_dict: list[dict[str, Any]],
    limiar_iou: float = 0.72,
) -> list[dict[str, Any]]:
    ordenadas = sorted(
        rotas_dict,
        key=lambda r: (float(r.get("confianca", 0.0)), float(r.get("area", 0.0))),
        reverse=True,
    )
    aceitas: list[dict[str, Any]] = []
    for cand in ordenadas:
        cx_cand = cand.get("caixa", {})
        duplicada = False
        for aceita in aceitas:
            if _iou_caixa(cx_cand, aceita.get("caixa", {})) >= limiar_iou:
                duplicada = True
                break
        if not duplicada:
            aceitas.append(cand)
    return aceitas


def contornar_caixa_separada(
    caixa: dict[str, int],
    outras_caixas: list[dict[str, int]],
    largura_frame: int,
    altura_frame: int,
    chanfro_px: int = 8,
) -> list[tuple[int, int]]:
    """Gera um contorno octogonal recortado nas bordas que encostam em outros objetos."""
    orig_x1 = max(0, int(caixa["x"]))
    orig_y1 = max(0, int(caixa["y"]))
    orig_x2 = min(max(0, largura_frame - 1), orig_x1 + max(1, int(caixa["w"])))
    orig_y2 = min(max(0, altura_frame - 1), orig_y1 + max(1, int(caixa["h"])))

    x1, y1, x2, y2 = orig_x1, orig_y1, orig_x2, orig_y2
    caixa_key = (
        int(caixa["x"]),
        int(caixa["y"]),
        int(caixa["w"]),
        int(caixa["h"]),
    )
    ja_ignorada = False

    # Recuo leve onde há colisão lateral/vertical para reforçar a separação visual
    for outra in outras_caixas:
        outra_key = (
            int(outra["x"]),
            int(outra["y"]),
            int(outra["w"]),
            int(outra["h"]),
        )
        if outra is caixa or (not ja_ignorada and outra_key == caixa_key):
            ja_ignorada = True
            continue       

        ox1 = int(outra["x"])
        oy1 = int(outra["y"])
        ox2 = ox1 + int(outra["w"])
        oy2 = oy1 + int(outra["h"])


        inter_x = min(orig_x2, ox2) - max(orig_x1, ox1)
        inter_y = min(orig_y2, oy2) - max(orig_y1, oy1)
        if inter_x > 0 and inter_y > 0:
            if inter_x < inter_y:
                if (orig_x1 + orig_x2) < (ox1 + ox2):
                    x2 = max(x1 + 2, ox1 - 1)
                else:
                    x1 = min(x2 - 2, ox2 + 1)
            else:
                if (y1 + y2) < (oy1 + oy2):
                    y2 = max(y1 + 2, oy1 - 1)
                else:
                    y1 = min(y2 - 2, oy2 + 1)


    if x2 <= x1:
        x2 = min(max(0, largura_frame - 1), x1 + 2)
    if y2 <= y1:
        y2 = min(max(0, altura_frame - 1), y1 + 2)


    w = max(2, x2 - x1)
    h = max(2, y2 - y1)
    c = min(chanfro_px, w // 4, h // 4)
    if c <= 1:
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    return [
        (x1 + c, y1),
        (x2 - c, y1),
        (x2, y1 + c),
        (x2, y2 - c),
        (x2 - c, y2),
        (x1 + c, y2),
        (x1, y2 - c),
        (x1, y1 + c),
    ]


def construir_contornos_movimento(
    rotas_dict: list[dict[str, Any]],
    largura_frame: int,
    altura_frame: int,
) -> dict[int, list[tuple[int, int]]]:
    caixas = [r["caixa"] for r in rotas_dict]
    contornos: dict[int, list[tuple[int, int]]] = {}
    for rota in rotas_dict:
        obj_id = int(rota["id_objeto"])
        contornos[obj_id] = contornar_caixa_separada(
            rota["caixa"],
            caixas,
            largura_frame=largura_frame,
            altura_frame=altura_frame,
        )
    return contornos


def avaliar_cruzamento_portal(
    ponto_anterior: tuple[int, int] | None,
    ponto_atual: tuple[int, int],
    linha_y_norm: float | None,
    altura_frame: int,
) -> bool:
    if linha_y_norm is None or ponto_anterior is None or altura_frame <= 0:
        return False
    y_linha = linha_y_norm * altura_frame
    y0, y1 = ponto_anterior[1], ponto_atual[1]
    return (y0 < y_linha <= y1) or (y1 < y_linha <= y0)
