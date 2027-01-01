#Onde fica as opcoes no render, eu preferi fazer isolado do render porque era mais limpo :)
# e onde seleciona os scan

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class OpcoesScan:
    fonte: str
    saida_video: str | None
    saida_json: str
    modo_scan: str
    modo_linha: str
    linha_portal_norm: float | None
    max_tela_largura: int
    max_tela_altura: int
    no_gui: bool
    no_video: bool
    jsonl: bool
    save_json: bool
    area_minima: float
    dist_max_assoc: float
    tolerancia_perda: int
    min_confirmacao: int
    learning_rate: float
    janela_suavizacao: int
    aparar_cauda: bool


def normalizar_posicional(valor: str | None, padrao: str, permitir_vazio: bool = False) -> str | None:
    if valor is None or valor == "..":
        return None if permitir_vazio else padrao
    if permitir_vazio and valor == "-":
        return None
    return valor


def parse_dimensao_tela(valor: str) -> tuple[int, int]:
    partes = valor.lower().replace(" ", "").split("x")
    if len(partes) != 2:
        return (1024, 600)
    try:
        w = max(320, int(partes[0]))
        h = max(240, int(partes[1]))
        return (w, h)
    except ValueError:
        return (1024, 600)


def parse_opcoes(argv: list[str] | None = None) -> OpcoesScan:
    parser = argparse.ArgumentParser(
        description="Scanner e renderizador de movimento",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ordem posicional:\n"
            "  render.py [FONTE] [SAIDA_VIDEO] [SAIDA_JSON] [OPCOES]\n"
            "  Use '..' ou '-' para omitir/usar padrão em argumentos posicionais.\n\n"
            "Exemplos:\n"
            "  python3 play/run.py video3.mp4 out/saida.mp4 out/mapa.json --save-json\n"
            "  python3 play/run.py video3.mp4 .. out/mapa.json --no-video --save-json"
        ),
    )
    parser.add_argument("fonte", nargs="?", default="0", help="Vídeo, imagem ou índice de câmera")
    parser.add_argument("saida", nargs="?", default="out/saida_compactada.mp4", help="Vídeo de saída (ou '..'/'-')")
    parser.add_argument("saida_json", nargs="?", default="out/mapa_movimento.json", help="JSON de saída (ou '-')")

    parser.add_argument(
        "--modo-scan",
        choices=("caixa", "pontos", "portais", "hibrido"),
        default="hibrido",
        help="Variante de contorno/cobertura/portal no render",
    )
    parser.add_argument(
        "--modo-linha",
        choices=("rastro", "janela", "vetor"),
        default="rastro",
        help="Recorte visual do rastro (sem seta de direção)",
    )
    parser.add_argument(
        "--linha-portal",
        type=float,
        default=None,
        help="Linha horizontal normalizada (0.0..1.0) para contagem/separação",
    )
    parser.add_argument("--max-tela", default="1024x600", help="Limite da janela OpenCV (ex. 1024x600)")

    parser.add_argument("--no-gui", action="store_true", help="Não abre janela OpenCV")
    parser.add_argument("--no-video", action="store_true", help="Não grava vídeo")
    parser.add_argument("--jsonl", action="store_true", help="Emite 1 JSON por linha no stdout")
    parser.add_argument("--save-json", "--salvar-json", dest="save_json", action="store_true", help="Salva JSON final")

    parser.add_argument("--area-minima", type=float, default=1500.0)
    parser.add_argument("--dist-max-assoc", type=float, default=85.0)
    parser.add_argument("--tolerancia-perda", type=int, default=6)
    parser.add_argument("--min-confirmacao", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--janela-suavizacao", type=int, default=3)
    parser.add_argument("--no-aparar-cauda", action="store_true", help="Não apara cauda estática no fim da rota")

    args = parser.parse_args(argv)
    fonte = normalizar_posicional(args.fonte, "0") or "0"
    saida_video = normalizar_posicional(args.saida, "out/saida_compactada.mp4", permitir_vazio=True)
    saida_json = normalizar_posicional(args.saida_json, "out/mapa_movimento.json") or "out/mapa_movimento.json"
    max_w, max_h = parse_dimensao_tela(args.max_tela)

    linha_norm = args.linha_portal
    if linha_norm is not None and not (0.0 <= linha_norm <= 1.0):
        print(
            f"Aviso: --linha-portal ({linha_norm}) fora do intervalo [0.0, 1.0]; a ignorar.",
            file=sys.stderr,
        )
        linha_norm = None

    return OpcoesScan(
        fonte=fonte,
        saida_video=saida_video,
        saida_json=saida_json,
        modo_scan=args.modo_scan,
        modo_linha=args.modo_linha,
        linha_portal_norm=linha_norm,
        max_tela_largura=max_w,
        max_tela_altura=max_h,
        no_gui=args.no_gui,
        no_video=args.no_video,
        jsonl=args.jsonl,
        save_json=args.save_json,
        area_minima=args.area_minima,
        dist_max_assoc=args.dist_max_assoc,
        tolerancia_perda=args.tolerancia_perda,
        min_confirmacao=args.min_confirmacao,
        learning_rate=args.learning_rate,
        janela_suavizacao=max(1, args.janela_suavizacao),
        aparar_cauda=not args.no_aparar_cauda,
    )
