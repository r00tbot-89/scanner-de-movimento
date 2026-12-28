# Scanner de Movimento (C++ Core + Python)

Scanner minimalista de detecção e rastreamento de movimento com núcleo em C++ (`pybind11`), renderização em Python e análise pós-processamento em JSON/PNG.

## Ideias

* Modos de visualização para a linha de movimento (rastro completo, janela deslizante, vetores).
* Variantes de scanner/overlay (pontos, caixas, linhas, mapas de calor e contagem de IDs).

## Problemas atuais e hipóteses

* **Objetos grandes fragmentados**: uma única entidade pode virar várias detecções menores.
* **Compartilhamento de linha entre objetos**: trilhas podem se misturar em cruzamentos ou perdas curtas de ID.
* **Hipótese de arquitetura**: quebrar CLI, renderização, validação e matemática em módulos menores em vez de manter tudo em um único `render.py` — combinando isso com regras melhores de fusão/associação no núcleo.

## Arquitetura proposta

```text
scanner-de-movimento/
    cmd/
        render.py       # Loop de renderização e gravação de vídeo e onde se seleciona os tipos de scan
        check_scan.py   # Validação de consistência do JSON e artefatos
        options.py      # Definição e normalização de argumentos (CLI / sentinelas)
    out/                # Saídas geradas (JSON, JSONL, vídeos, mapas PNG)
    mat/
        motion.cpp      # Núcleo C++ (MOG2, Kalman 2D, Húngaro via pybind11)
        line_motion.py  # Cálculos auxiliares para a parte de direcao e onde este indo o objeto
        mov_motion.py   # Calculos auxiliares para a parte expesificas de movimento do scan
        esp_motion.py   # Calculos auxiliares para a parte separar objetos com mais precisao
    play/
        run.py          # Orquestrador (build opcional, PYTHONPATH, repasse de args)
    compile/
        CMakeLists.txt
        build/          # Ignorado no git
```

# Uso previsto
```bash
python3 play/run.py video3.mp4 saida.mp4 mapa.json
python3 play/run.py video3.mp4 .. mapa.json --no-video --save-json
```
