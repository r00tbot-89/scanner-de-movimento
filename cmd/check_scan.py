#!/usr/bin/env python3
#Checagem de scan para ver se tudo esta conforme o json

from __future__ import annotations

import argparse
import json
import os
import sys


def validar_mapa(caminho_json: str) -> tuple[bool, list[str]]:
    erros: list[str] = []
    if not os.path.isfile(caminho_json):
        return False, [f"Arquivo JSON não encontrado: {caminho_json}"]

    try:
        with open(caminho_json, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except Exception as exc:
        return False, [f"JSON inválido: {exc}"]

    if not isinstance(dados, dict):
        return False, ["Raiz do JSON deve ser um objeto"]

    for campo in ("fonte", "total_quadros", "total_quadros_com_movimento", "objetos_encerrados", "quadros"):
        if campo not in dados:
            erros.append(f"Campo obrigatório ausente: {campo}")

    quadros = dados.get("quadros")
    if isinstance(quadros, list):
        ultimo_q = -1
        for idx, q in enumerate(quadros):
            nq = q.get("numero_quadro", -1)
            if nq <= ultimo_q:
                erros.append(f"Ordem de quadro inválida no índice {idx}: {nq}")
            ultimo_q = nq
            for r in q.get("rotas", []):
                cn = r.get("caixa_norm", {})
                for k in ("x", "y", "w", "h"):
                    val = cn.get(k, 0.0)
                    if not (-0.05 <= float(val) <= 1.05):
                        erros.append(f"caixa_norm.{k} fora do intervalo no quadro {nq}: {val}")
                        break

    return len(erros) == 0, erros


def main() -> int:
    parser = argparse.ArgumentParser(description="Valida consistência do JSON gerado pelo scanner")
    parser.add_argument("json_path", nargs="?", default="out/mapa_movimento.json")
    args = parser.parse_args()

    ok, erros = validar_mapa(args.json_path)
    if ok:
        print(f"OK: {args.json_path}")
        return 0

    for e in erros:
        print(f"ERRO: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
