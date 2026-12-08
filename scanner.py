#!/usr/bin/env python3
import sys
import json
import math
import cv2

if len(sys.argv) > 1:
    alvo = sys.argv[1]
    fonte = int(alvo) if alvo.isdigit() else alvo
else:
    fonte = 0

saida = sys.argv[2] if len(sys.argv) > 2 else "saida_compactada.mp4"
saida_json = "mapa_movimento.json"

# Reduz largura mantendo proporção exata (use None para manter original)
largura_alvo = 960

# Parâmetros de rastreamento individual por objeto
DISTANCIA_MAX_ASSOC = 85.0   # pixels máximos para considerar o mesmo objeto entre quadros
QUADROS_TOLERANCIA_PERDA = 6  # quadros que um objeto pode sumir antes de encerrar seu track

# Escala progressiva: (nome, cor_bgr, espessura)
NIVEIS_MOVIMENTO = [
    ("suave",       (255, 220, 100), 2),
    ("moderado",    (80,  230, 120), 2),
    ("persistente", (0,   220, 255), 3),
    ("intenso",     (0,   120, 255), 4),
    ("critico",     (80,  30,  255), 5),
]


def nivel_base_por_area(area: float) -> int:
    if area < 5000:
        return 1
    if area < 2000:
        return 2
    return 3


def bonus_por_duracao(duracao_seg: float) -> int:
    if duracao_seg >= 8.0:
        return 2
    if duracao_seg >= 3.0:
        return 1
    return 0


def resolver_estilo_movimento(area: float, duracao_objeto_seg: float) -> dict:
    base = nivel_base_por_area(area)
    bonus = bonus_por_duracao(duracao_objeto_seg)
    indice = min(len(NIVEIS_MOVIMENTO) - 1, (base - 1) + bonus)
    nome, cor_bgr, espessura = NIVEIS_MOVIMENTO[indice]
    return {
        "nivel": indice + 1,
        "tipo": nome,
        "cor_bgr": list(cor_bgr),
        "espessura": espessura,
        "duracao_objeto_seg": round(max(0.0, duracao_objeto_seg), 3),
    }


cap = cv2.VideoCapture(fonte)
if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {fonte}")

fps_origem = cap.get(cv2.CAP_PROP_FPS)
fps = fps_origem if fps_origem and fps_origem > 0 else 20.0
delay = int(1000 / fps) if isinstance(fonte, str) else 1

ret, frame_anterior = cap.read()
if not ret:
    raise RuntimeError("Não foi possível ler o primeiro quadro do vídeo.")


def preparar_frame(img, largura):
    if largura and img.shape[1] > largura:
        proporcao = largura / img.shape[1]
        nova_largura = largura - (largura % 2)
        nova_altura = int(img.shape[0] * proporcao)
        nova_altura = nova_altura - (nova_altura % 2)
        return cv2.resize(img, (nova_largura, nova_altura), interpolation=cv2.INTER_AREA)
    return img


frame_anterior = preparar_frame(frame_anterior, largura_alvo)
altura_out, largura_out = frame_anterior.shape[:2]

writer = None
for codec in ("mp4v", "avc1", "H264"):
    fourcc = cv2.VideoWriter_fourcc(*codec)
    w = cv2.VideoWriter(saida, fourcc, fps, (largura_out, altura_out))
    if w.isOpened():
        writer = w
        print(f"Gravando em '{saida}' usando codec '{codec}' ({largura_out}x{altura_out} @ {fps:.1f} fps)")
        break

if writer is None:
    raise RuntimeError("Não foi possível inicializar o gravador de vídeo.")

gray_ant = cv2.cvtColor(frame_anterior, cv2.COLOR_BGR2GRAY)
gray_ant = cv2.GaussianBlur(gray_ant, (21, 21), 0)

numero_quadro = 0
quadros_com_movimento = 0
historico_energia = []

movimento_ativo = False
eventos_movimento = []
evento_atual = None
quadros_registrados = []

# Rastreamento individual por objeto
proximo_id_objeto = 1
objetos_ativos = {}      # id_objeto -> dict com estado atual
objetos_finalizados = [] # lista de objetos encerrados


def finalizar_objeto(obj: dict, quadro_fim: int, tempo_fim: float):
    duracao = max(0.0, round(tempo_fim - obj["inicio_seg"], 3))
    objetos_finalizados.append({
        "id_objeto": obj["id_objeto"],
        "inicio_quadro": obj["inicio_quadro"],
        "inicio_seg": obj["inicio_seg"],
        "fim_quadro": quadro_fim,
        "fim_seg": round(tempo_fim, 3),
        "duracao_seg": duracao,
        "nivel_maximo": obj["nivel_maximo"],
        "tipo_maximo": obj["tipo_maximo"],
        "area_maxima": round(obj["area_maxima"], 1),
    })


while True:
    ret, frame = cap.read()
    if not ret:
        break

    numero_quadro += 1
    tempo_seg = round(numero_quadro / fps, 3)

    frame = preparar_frame(frame, largura_alvo)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)

    diff = cv2.absdiff(gray_ant, gray_blur)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    deteccoes = []
    energia_quadro = 0.0
    for c in contornos:
        area = cv2.contourArea(c)
        if area < 1500:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx = x + w / 2.0
        cy = y + h / 2.0
        deteccoes.append({
            "contorno": c,
            "area": float(area),
            "caixa": (int(x), int(y), int(w), int(h)),
            "centroide": (cx, cy),
        })
        energia_quadro += float(area)

    # Associa detecções atuais aos objetos rastreados por proximidade de centroide
    pares_candidatos = []
    for obj_id, obj in objetos_ativos.items():
        ox, oy = obj["centroide"]
        for det_idx, det in enumerate(deteccoes):
            dx, dy = det["centroide"]
            dist = math.hypot(dx - ox, dy - oy)
            if dist <= DISTANCIA_MAX_ASSOC:
                pares_candidatos.append((dist, obj_id, det_idx))

    pares_candidatos.sort(key=lambda item: item[0])

    ids_associados = set()
    dets_associadas = set()
    associacao_det_para_obj = {}

    for _, obj_id, det_idx in pares_candidatos:
        if obj_id in ids_associados or det_idx in dets_associadas:
            continue
        ids_associados.add(obj_id)
        dets_associadas.add(det_idx)
        associacao_det_para_obj[det_idx] = obj_id

    # Atualiza objetos que reapareceram neste quadro
    for det_idx, obj_id in associacao_det_para_obj.items():
        det = deteccoes[det_idx]
        obj = objetos_ativos[obj_id]
        obj["centroide"] = det["centroide"]
        obj["quadros_sem_ver"] = 0
        obj["ultimo_quadro"] = numero_quadro
        obj["ultimo_seg"] = tempo_seg
        if det["area"] > obj["area_maxima"]:
            obj["area_maxima"] = det["area"]

    # Cria novos objetos para detecções que não correspondem a nenhum objeto ativo
    for det_idx, det in enumerate(deteccoes):
        if det_idx not in dets_associadas:
            novo_id = proximo_id_objeto
            proximo_id_objeto += 1
            objetos_ativos[novo_id] = {
                "id_objeto": novo_id,
                "inicio_quadro": numero_quadro,
                "inicio_seg": tempo_seg,
                "ultimo_quadro": numero_quadro,
                "ultimo_seg": tempo_seg,
                "quadros_sem_ver": 0,
                "centroide": det["centroide"],
                "area_maxima": det["area"],
                "nivel_maximo": 1,
                "tipo_maximo": NIVEIS_MOVIMENTO[0][0],
            }
            associacao_det_para_obj[det_idx] = novo_id

    # Incrementa ausência dos objetos não vistos e encerra os que passaram da tolerância
    ids_para_remover = []
    for obj_id, obj in objetos_ativos.items():
        if obj_id not in ids_associados:
            obj["quadros_sem_ver"] += 1
            if obj["quadros_sem_ver"] > QUADROS_TOLERANCIA_PERDA:
                ids_para_remover.append(obj_id)

    for obj_id in ids_para_remover:
        obj_encerrado = objetos_ativos.pop(obj_id)
        finalizar_objeto(obj_encerrado, obj_encerrado["ultimo_quadro"], obj_encerrado["ultimo_seg"])

    movimento = len(deteccoes) > 0
    historico_energia.append(energia_quadro)

    # Eventos globais continuam úteis para resumo temporal
    if movimento and not movimento_ativo:
        movimento_ativo = True
        evento_atual = {
            "id_evento": len(eventos_movimento) + 1,
            "inicio_quadro": numero_quadro,
            "inicio_seg": tempo_seg,
            "fim_quadro": None,
            "fim_seg": None,
        }
    elif not movimento and movimento_ativo:
        movimento_ativo = False
        if evento_atual is not None:
            evento_atual["fim_quadro"] = numero_quadro - 1
            evento_atual["fim_seg"] = round((numero_quadro - 1) / fps, 3)
            eventos_movimento.append(evento_atual)
            evento_atual = None

    rotas_quadro = []
    estilo_destaque = (1, NIVEIS_MOVIMENTO[0][0], NIVEIS_MOVIMENTO[0][1])

    for det_idx, det in enumerate(deteccoes):
        obj_id = associacao_det_para_obj[det_idx]
        obj = objetos_ativos[obj_id]
        duracao_obj = max(0.0, tempo_seg - obj["inicio_seg"])

        c = det["contorno"]
        area = det["area"]
        x, y, w, h = det["caixa"]

        amostra = c[::10]
        if len(amostra) == 0:
            continue

        estilo = resolver_estilo_movimento(area, duracao_obj)
        cor = tuple(estilo["cor_bgr"])
        esp = estilo["espessura"]

        if estilo["nivel"] > obj["nivel_maximo"]:
            obj["nivel_maximo"] = estilo["nivel"]
            obj["tipo_maximo"] = estilo["tipo"]

        if estilo["nivel"] > estilo_destaque[0]:
            estilo_destaque = (estilo["nivel"], estilo["tipo"], cor)

        pontos_rota = []
        for idx, ponto in enumerate(amostra):
            px, py = int(ponto[0][0]), int(ponto[0][1])
            pontos_rota.append({"x": px, "y": py})

            if idx == 0:
                cv2.circle(frame, (px, py), 6, (0, 255, 0), -1)
            elif idx == len(amostra) - 1:
                cv2.circle(frame, (px, py), 6, (0, 0, 255), -1)
            else:
                cv2.circle(frame, (px, py), 3, cor, -1)

        if len(pontos_rota) > 1:
            for i in range(1, len(pontos_rota)):
                p_ant = (pontos_rota[i - 1]["x"], pontos_rota[i - 1]["y"])
                p_atu = (pontos_rota[i]["x"], pontos_rota[i]["y"])
                cv2.line(frame, p_ant, p_atu, cor, max(1, esp - 1))

        cv2.putText(
            frame,
            f"#{obj_id} N{estilo['nivel']}:{estilo['tipo']} ({duracao_obj:.1f}s)",
            (x, max(15, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            cor,
            2,
        )

        rotas_quadro.append({
            "id_objeto": obj_id,
            "area": round(area, 1),
            "caixa": {"x": x, "y": y, "w": w, "h": h},
            "nivel": estilo["nivel"],
            "tipo_movimento": estilo["tipo"],
            "cor_bgr": estilo["cor_bgr"],
            "duracao_objeto_seg": estilo["duracao_objeto_seg"],
            "ponto_inicio": pontos_rota[0],
            "ponto_fim": pontos_rota[-1],
            "pontos": pontos_rota,
        })

    if movimento:
        quadros_com_movimento += 1
        quadros_registrados.append({
            "quadro": numero_quadro,
            "tempo_seg": tempo_seg,
            "energia_movimento": round(energia_quadro, 1),
            "rotas": rotas_quadro,
        })
        _, nome_destaque, cor_destaque = estilo_destaque
        cv2.putText(
            frame,
            f"OBJETOS ATIVOS: {len(objetos_ativos)} | MAX [{nome_destaque.upper()}] | Q:{numero_quadro}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            cor_destaque,
            2,
        )

    # Espectrograma temporal de intensidade no rodapé do frame
    altura_barra = 60
    y_base = frame.shape[0]
    cv2.rectangle(frame, (0, y_base - altura_barra), (frame.shape[1], y_base), (20, 20, 20), -1)

    janela = historico_energia[-frame.shape[1]:]
    max_val = max(janela) if janela and max(janela) > 0 else 1.0

    for i, val in enumerate(janela):
        if val > 0:
            altura_pico = int((val / max_val) * (altura_barra - 6))
            cor_barra = tuple(NIVEIS_MOVIMENTO[min(4, nivel_base_por_area(val) - 1)][1])
            cv2.line(frame, (i, y_base), (i, y_base - altura_pico), cor_barra, 1)

    writer.write(frame)
    cv2.imshow("Detector de Movimento", frame)
    gray_ant = gray_blur

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

# Encerra objetos restantes e último evento global ao sair
for obj_id, obj_restante in objetos_ativos.items():
    finalizar_objeto(obj_restante, numero_quadro, tempo_seg if numero_quadro > 0 else 0.0)

if movimento_ativo and evento_atual is not None:
    evento_atual["fim_quadro"] = numero_quadro
    evento_atual["fim_seg"] = round(numero_quadro / fps, 3)
    eventos_movimento.append(evento_atual)

cap.release()
writer.release()
cv2.destroyAllWindows()

pico_energia = max(historico_energia) if historico_energia else 0.0

escala_json = [
    {"nivel": i + 1, "tipo": nome, "cor_bgr": list(cor)}
    for i, (nome, cor, _) in enumerate(NIVEIS_MOVIMENTO)
]

dados_finais = {
    "configuracao": {
        "fonte": str(fonte),
        "video_saida": saida,
        "largura": largura_out,
        "altura": altura_out,
        "fps": round(float(fps), 2),
        "escala_movimento": escala_json,
    },
    "resumo": {
        "total_quadros_lidos": numero_quadro,
        "total_quadros_com_movimento": quadros_com_movimento,
        "total_eventos": len(eventos_movimento),
        "total_objetos_rastreados": len(objetos_finalizados),
        "pico_energia_movimento": round(float(pico_energia), 1),
    },
    "eventos_movimento": eventos_movimento,
    "objetos_rastreados": objetos_finalizados,
    "quadros": quadros_registrados,
}

with open(saida_json, "w", encoding="utf-8") as f:
    json.dump(dados_finais, f, indent=2, ensure_ascii=False)

print(f"Total de quadros com movimento: {quadros_com_movimento}")
print(f"Total de objetos rastreados: {len(objetos_finalizados)}")
print(f"JSON detalhado salvo em '{saida_json}'")
