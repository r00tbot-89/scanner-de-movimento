# Scanner de Movimento (C++ Core + Python)

Scanner minimalista de detecção e rastreamento de movimento com núcleo em C++ (`pybind11`), renderização em Python e análise pós-processamento em JSON/PNG.

## Arquitetura

```text
Fonte (vídeo ou webcam ou lista de imagens)
  -> motion_core (C++ / pybind11)
  -> render.py (overlay minimalista + AVI/XVID -> FFmpeg MP4 + mapa_movimento.json)
