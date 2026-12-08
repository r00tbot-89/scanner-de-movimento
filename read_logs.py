import json
import os
import re
import sys
from collections import Counter
import cv2
import numpy as np

caminho_json = sys.argv[1] if len(sys.argv) > 1 else "mapa_movimento.json"
pasta_saida = sys.argv[2] if len(sys.argv) > 2 else "rotas_por_cor"

os.makedirs(pasta_saida, exist_ok=True)

with open(caminho_json, "r", encoding="utf-8") as f:
    dados = json.load(f)

cfg = dados.get("configuracao", {})
resumo = dados.get("resumo", {})
eventos = dados.get("eventos_movimento", [])
quadros = dados.get("quadros", [])

largura = int(cfg.get("largura", 960))
altura = int(cfg.get("altura", 540))

escala_padrao = [
    {"nivel": 1, "tipo": "suave",       "cor_bgr": [255, 220, 100]},
    {"nivel": 2, "tipo": "moderado",    "cor_bgr": [80,  230, 120]},
    {"nivel": 3, "tipo": "persistente", "cor_bgr": [0,   220, 255]},
    {"nivel": 4, "tipo": "intenso",     "cor_bgr": [0,   120, 255]},
    {"nivel": 5, "tipo": "critico",     "cor_bgr": [80,  30,  255]},
]
escala = cfg.get("escala_movimento") or escala_padrao

mapa_cor_por_tipo = {
    item["tipo"]: tuple(int(c) for c in item["cor_bgr"])
    for item in escala
}


def nome_arquivo_seguro(texto: str) -> str:
    limpo = re.sub(r"[^a-zA-Z0-9_-]+", "_", texto.strip().lower())
    return limpo.strip("_") or "tipo"


print("=== Resumo do Mapa de Movimento ===")
print(f"Resolução: {largura}x{altura} @ {cfg.get('fps')} fps")
print(f"Quadros lidos: {resumo.get('total_quadros_lidos')} | Com movimento: {resumo.get('total_quadros_com_movimento')}")
print(f"Pico de energia: {resumo.get('pico_energia_movimento')}")
print(f"Eventos contínuos detectados: {len(eventos)}")

for ev in eventos[:10]:
    print(
        f"  Evento #{ev['id_evento']}: quadro {ev['inicio_quadro']} ({ev['inicio_seg']}s) "
        f"-> quadro {ev['fim_quadro']} ({ev['fim_seg']}s)"
    )

altura_cabecalho = 34
y_offset = altura_cabecalho

rotas_por_tipo = {item["tipo"]: [] for item in escala}
contagem_rotas_por_tipo = Counter()

for item in quadros:
    for rota in item.get("rotas", []):
        tipo = rota.get("tipo_movimento", "suave")
        if tipo not in rotas_por_tipo:
            rotas_por_tipo[tipo] = []
            cor_lista = rota.get("cor_bgr")
            if cor_lista and len(cor_lista) == 3:
                mapa_cor_por_tipo[tipo] = tuple(int(c) for c in cor_lista)
            else:
                mapa_cor_por_tipo[tipo] = (0, 255, 255)
            escala.append({
                "nivel": int(rota.get("nivel", 0)),
                "tipo": tipo,
                "cor_bgr": list(mapa_cor_por_tipo[tipo]),
            })

        rotas_por_tipo[tipo].append(rota)
        contagem_rotas_por_tipo[tipo] += 1

print(f"\n=== Imagens Geradas em '{pasta_saida}/' ===")
for item in escala:
    tipo = item["tipo"]
    cor = tuple(int(c) for c in mapa_cor_por_tipo.get(tipo, item["cor_bgr"]))
    lista_rotas = rotas_por_tipo.get(tipo, [])
    qtd = len(lista_rotas)

    canvas = np.zeros((altura + altura_cabecalho, largura, 3), dtype=np.uint8)
    marcadores_inicio = []
    marcadores_fim = []

    for rota in lista_rotas:
        nivel = int(rota.get("nivel", 1))
        espessura = max(1, min(5, nivel))
        pontos = rota.get("pontos", [])

        for idx, p in enumerate(pontos):
            px, py = int(p["x"]), int(p["y"]) + y_offset
            cv2.circle(canvas, (px, py), 2, cor, -1)
            if idx > 0:
                p_ant = pontos[idx - 1]
                ax, ay = int(p_ant["x"]), int(p_ant["y"]) + y_offset
                cv2.line(canvas, (ax, ay), (px, py), cor, espessura)

        p_ini = rota.get("ponto_inicio")
        p_fim = rota.get("ponto_fim")
        if p_ini:
            marcadores_inicio.append((int(p_ini["x"]), int(p_ini["y"]) + y_offset))
        if p_fim:
            marcadores_fim.append((int(p_fim["x"]), int(p_fim["y"]) + y_offset))

    for x, y in marcadores_inicio:
        cv2.circle(canvas, (x, y), 4, (0, 255, 0), 1)
    for x, y in marcadores_fim:
        cv2.circle(canvas, (x, y), 4, (0, 0, 255), 1)

    cv2.rectangle(canvas, (0, 0), (largura, altura_cabecalho), (25, 25, 25), -1)
    cv2.rectangle(canvas, (12, 9), (26, 23), cor, -1)
    titulo = f"Tipo: {tipo} | Rotas: {qtd}"
    cv2.putText(
        canvas,
        titulo,
        (34, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
    )

    nome_arquivo = f"rotas_{nome_arquivo_seguro(tipo)}.png"
    caminho_img = os.path.join(pasta_saida, nome_arquivo)
    cv2.imwrite(caminho_img, canvas)
    print(f"  {tipo}: {qtd} rotas -> '{caminho_img}'")
