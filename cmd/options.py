"""
onde fica as opcoes no render, eu preferi fazer isolado do render porque era mais limpo :)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

@dataclass(frozen=True)
class OpcoesScan:
    fonte: str
    saida_video: str | None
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

def normalizar_posicinonal(valor: str | None, padrao: str, permitir_vazio: bool = False) -> str | None:
    if valor is None or valor == "..":
        return None if permitir_vazio else padrao
    if permitir_vazio and valor == "-":
        return None
    return valor

def parse_opcoes(args: list[str] | None = None) -> OpcoesScan:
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

    args = parser.parse_args(args)
    fonte = normalizar_posicinonal(args.fonte, "0") or "0"
    saida_video = normalizar_posicinonal(args.saida, "out/saida_compactada.mp4", permitir_vazio=True)
    save_json = normalizar_posicinonal(args.save_json, "out/mapa_movimento.json") or "out/mapa_movimento.json"

    return OpcoesScan(
        fonte=fonte,
        saida_video=saida_video,
        save_json=save_json,
        no_gui=args.no_gui,
        no_video=args.no_video,
        jsonl=args.jsonl,
        area_minima=args.area_minima,
        dist_max_assoc=args.dist_max_assoc,
        tolerancia_perda=args.tolerancia_perda,
        min_confirmacao=args.min_confirmacao,
        learning_rate=args.learning_rate,
        janela_suavizacao=max(1, args.janela_suavizacao),
        aparar_cauda=not args.no_aparar_cauda,
    )
