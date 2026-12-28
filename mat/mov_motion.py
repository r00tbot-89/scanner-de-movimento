#Pwrte responsavel pela parte espesifica de scan de movimentos

from __future__ import annotations

import math
from typing import Any


def classificar_porte_veiculo(area: float, largura: int, altura: int) -> str:
    proporcao = largura / max(1.0, float(altura))
    if area >= 22000.0 or (area >= 12000.0 and proporcao >= 1.8):
        return "pesado"
    if area >= 6500.0:
        return "medio"
    return "leve"


def calcular_deslocamento_rota(pontos: list[dict[str, int]]) -> float:
    if len(pontos) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(pontos)):
        dx = pontos[i]["x"] - pontos[i - 1]["x"]
        dy = pontos[i]["y"] - pontos[i - 1]["y"]
        total += math.hypot(dx, dy)
    return round(total, 2)


def resumir_quadro_movimento(rotas_dict: list[dict[str, Any]]) -> dict[str, Any]:
    portes = {"leve": 0, "medio": 0, "pesado": 0}
    vel_soma = 0.0
    frags_total = 0

    for r in rotas_dict:
        caixa = r.get("caixa", {})
        porte = classificar_porte_veiculo(
            float(r.get("area", 0.0)),
            int(caixa.get("w", 0)),
            int(caixa.get("h", 0)),
        )
        r["porte_estimado"] = porte
        portes[porte] += 1
        vel_soma += float(r.get("velocidade_px_s", 0.0))
        frags_total += int(r.get("fragmentos_fundidos", 1))

    qtd = len(rotas_dict)
    return {
        "portes": portes,
        "velocidade_media_px_s": round(vel_soma / qtd, 2) if qtd else 0.0,
        "fragmentos_fundidos_total": frags_total,
    }
