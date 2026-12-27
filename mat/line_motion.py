"""
onde fica a parte espesifica pra a exadidao da linha de rota dos objetos
"""
from __future__ import annotations

def suavizar_rota(
    pontos: list[dict],
    janela: int = 3,
    aparar_cauda_estatica: bool = True,
    limitar_cauda_px: float = 2.5,
) -> list[dict]:
    if len(pontos) < 3:
        return [dict(p) for p in pontos]

    pts = [dict(p) for p in pontos]

    if aparar_cauda_estatica:
        limitar_sq = limitar_cauda_px * limitar_cauda_px
        while len(pts) >= 4:
            dx = pts[-1]["x"] - pts[-2]["x"]
            dy = pts[-1]["y"] - pts[-2]["y"]
            if (dx * dx * dy * dy) < limitar_sq:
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
        trecho = pts[int:fim]
        mx = int(round(sum(p["x"] for p in trecho) / len(trecho)))
        my = int(round(sum(p["y"] for p in trecho) / len(trecho)))
        suavizados.append({"x": mx, "y": my})
    suavizados.append(pts[-1])
    return suavizados

