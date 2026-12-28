#onde fica a parte espesifica pra a exadidao da linha de rota dos objetos

from __future__ import annotations

from typing import Any


def _extrair_xy(pontos: list[Any]) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for p in pontos:
        if isinstance(p, dict):
            xs.append(float(p["x"]))
            ys.append(float(p["y"]))
        elif hasattr(p, "x") and hasattr(p, "y"):
            xs.append(float(p.x))
            ys.append(float(p.y))
        else:
            xs.append(float(p[0]))
            ys.append(float(p[1]))
    return xs, ys


def suavizar_rota(
    pontos: list[Any],
    janela: int = 3,
    aparar_cauda_estatica: bool = True,
    limiar_cauda_px: float = 2.5,
    como_dict: bool = True,
) -> list[dict[str, int]] | list[tuple[int, int]]:
    n = len(pontos)
    if n == 0:
        return []
    if n < 3:
        xs, ys = _extrair_xy(pontos)
        if como_dict:
            return [{"x": int(round(x)), "y": int(round(y))} for x, y in zip(xs, ys)]
        return [(int(round(x)), int(round(y))) for x, y in zip(xs, ys)]

    xs, ys = _extrair_xy(pontos)

    if aparar_cauda_estatica:
        limiar_sq = limiar_cauda_px * limiar_cauda_px
        while len(xs) >= 4:
            dx = xs[-1] - xs[-2]
            dy = ys[-1] - ys[-2]
            if (dx * dx + dy * dy) < limiar_sq:
                xs.pop()
                ys.pop()
            else:
                break

    m = len(xs)
    if janela <= 1 or m < janela:
        out_x = [int(round(v)) for v in xs]
        out_y = [int(round(v)) for v in ys]
    else:
        raio = janela // 2
        px = [0.0] * (m + 1)
        py = [0.0] * (m + 1)
        for i in range(m):
            px[i + 1] = px[i] + xs[i]
            py[i + 1] = py[i] + ys[i]

        out_x = [0] * m
        out_y = [0] * m
        out_x[0] = int(round(xs[0]))
        out_y[0] = int(round(ys[0]))
        for i in range(1, m - 1):
            ini = max(0, i - raio)
            fim = min(m, i + raio + 1)
            cnt = fim - ini
            out_x[i] = int(round((px[fim] - px[ini]) / cnt))
            out_y[i] = int(round((py[fim] - py[ini]) / cnt))
        out_x[-1] = int(round(xs[-1]))
        out_y[-1] = int(round(ys[-1]))

    if como_dict:
        return [{"x": out_x[i], "y": out_y[i]} for i in range(m)]
    return [(out_x[i], out_y[i]) for i in range(m)]


def pontos_cobertura_objeto(
    caixa: dict[str, int],
    cols: int = 3,
    linhas: int = 2,
    margem_frac: float = 0.18,
) -> list[tuple[int, int]]:
    """Distribui vários pontos dentro da caixa para cobrir o corpo do objeto."""
    w = int(caixa.get("w", 0))
    h = int(caixa.get("h", 0))
    if w <= 0 or h <= 0:
        return []

    x0 = int(caixa["x"]) + int(round(w * margem_frac))
    y0 = int(caixa["y"]) + int(round(h * margem_frac))
    x1 = int(caixa["x"]) + w - int(round(w * margem_frac))
    y1 = int(caixa["y"]) + h - int(round(h * margem_frac))

    if x1 <= x0:
        x0 = x1 = int(caixa["x"]) + w // 2
    if y1 <= y0:
        y0 = y1 = int(caixa["y"]) + h // 2

    xs = [x0] if cols <= 1 else [int(round(x0 + (x1 - x0) * i / (cols - 1))) for i in range(cols)]
    ys = [y0] if linhas <= 1 else [int(round(y0 + (y1 - y0) * j / (linhas - 1))) for j in range(linhas)]

    return [(x, y) for y in ys for x in xs]


def atualizar_rastro_multiponto(
    historico: dict[int, list[tuple[int, int]]],
    obj_id: int,
    pontos_atuais: list[tuple[int, int]],
    max_rastro: int = 48,
) -> list[tuple[int, int]]:
    """Acumula o rastro de pontos que cobriram o objeto ao longo do tempo."""
    fila = historico.setdefault(obj_id, [])
    for pt in pontos_atuais:
        if not fila or fila[-1] != pt:
            fila.append(pt)
    if len(fila) > max_rastro:
        del fila[: len(fila) - max_rastro]
    return fila


def recorte_visual_rota(
    pts: list[tuple[int, int]],
    modo_linha: str = "rastro",
    janela_rastro: int = 24,
) -> list[tuple[int, int]]:
    if not pts:
        return []
    if modo_linha == "janela":
        return pts[-max(2, janela_rastro) :]
    if modo_linha == "vetor":
        # Mantém nome de opção por compatibilidade, mas como rastro curto sem seta
        return pts[-6:] if len(pts) >= 6 else pts
    return pts
