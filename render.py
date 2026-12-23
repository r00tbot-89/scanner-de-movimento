#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np
import motion_core


EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def comprimir_medidas(
    largura_orig: int,
    altura_orig: int,
    max_largura: int | None = 960,
    max_altura: int | None = 540,
) -> tuple[int, int]:
    # Garante dimensões pares (exigência comum de codecs como H.264/yuv420p)
    if largura_orig <= 0 or altura_orig <= 0:
        return largura_orig, altura_orig

    escala = 1.0
    if max_largura and largura_orig > max_largura:
        escala = min(escala, max_largura / largura_orig)
    if max_altura and altura_orig > max_altura:
        escala = min(escala, max_altura / altura_orig)

    if escala >= 1.0:
        nova_w = largura_orig - (largura_orig % 2)
        nova_h = altura_orig - (altura_orig % 2)
        return max(2, nova_w), max(2, nova_h)

    nova_w = max(2, int(round(largura_orig * escala)) - (int(round(largura_orig * escala)) % 2))
    nova_h = max(2, int(round(altura_orig * escala)) - (int(round(altura_orig * escala)) % 2))
    return nova_w, nova_h


def redimensionar_proporcional(img: np.ndarray, max_largura: int | None, max_altura: int | None) -> np.ndarray:
    h, w = img.shape[:2]
    novo_w, novo_h = comprimir_medidas(w, h, max_largura=max_largura, max_altura=max_altura)
    if novo_w != w or novo_h != h:
        interp = cv2.INTER_AREA if (novo_w < w or novo_h < h) else cv2.INTER_LINEAR
        return cv2.resize(img, (novo_w, novo_h), interpolation=interp)
    return img


def normalizar_posicional(valor: str | None, padrao: str, permitir_vazio: bool = False) -> str | None:
    if valor is None or valor == "..":
        return None if permitir_vazio else padrao
    if permitir_vazio and valor == "-":
        return None
    return valor


class GravadorVideo:
    """Grava quadros BGR via pipe rawvideo->ffmpeg e faz fallback para VideoWriter se necessário."""

    def __init__(self, caminho: str, fps: float, largura: int, altura: int):
        if largura <= 0 or altura <= 0 or fps <= 0:
            raise RuntimeError(f"Dimensões/FPS inválidos para gravação: {largura}x{altura} @ {fps}")

        self.caminho = caminho
        self.caminho_final = caminho
        self.fps = float(fps)
        self.largura = int(largura)
        self.altura = int(altura)
        self.writer = None
        self.proc_ffmpeg = None
        self.modo_pipe_ffmpeg = False
        self.caminho_gravacao = None
        self.erros: list[str] = []

        pasta = os.path.dirname(os.path.abspath(caminho)) or "."
        os.makedirs(pasta, exist_ok=True)
        self._pasta = pasta

        ext = os.path.splitext(caminho)[1].lower()
        self.converter_para_mp4 = ext == ".mp4"
        self.ffmpeg_bin = shutil.which("ffmpeg") if self.converter_para_mp4 else None

        # Caminho preferencial: pipe direto sem arquivo temporário.
        if self.converter_para_mp4 and self.ffmpeg_bin:
            if self._abrir_pipe_ffmpeg(rotulo="libx264"):
                return
            if self._abrir_pipe_ffmpeg(codec_args=["-c:v", "mpeg4", "-q:v", "5"], rotulo="mpeg4"):
                return

        self._ativar_fallback_writer()

    def _ativar_fallback_writer(self, motivo: str | None = None):
        """Abre um VideoWriter de contingência para não perder o restante do stream."""
        if motivo:
            self.erros.append(motivo)
            print(f"Aviso: {motivo}; alternando para VideoWriter de fallback.", file=sys.stderr)

        if self.writer is not None:
            return

        if self.converter_para_mp4:
            if not self.ffmpeg_bin:
                self.erros.append("ffmpeg não encontrado no PATH para saída .mp4")
            try:
                fd, self.caminho_gravacao = tempfile.mkstemp(suffix=".avi", dir=self._pasta)
                os.close(fd)
            except OSError as exc:
                raise RuntimeError(f"Falha ao criar arquivo temporário em '{self._pasta}': {exc}") from exc
        else:
            self.caminho_gravacao = self.caminho

        self.writer = self._abrir_writer(self.caminho_gravacao)
        if self.writer is None:
            detalhes = " | ".join(self.erros) if self.erros else "sem detalhes"
            raise RuntimeError(f"Não foi possível inicializar o gravador de vídeo ({detalhes}).")

    def _abrir_pipe_ffmpeg(self, codec_args: list[str] | None = None, rotulo: str = "libx264") -> bool:
        vcodec = codec_args if codec_args is not None else [
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ]
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.largura}x{self.altura}",
            "-r", f"{self.fps:.3f}",
            "-i", "-",
            *vcodec,
            self.caminho_final,
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            prazo = time.monotonic() + 0.25
            while time.monotonic() < prazo:
                if proc.poll() is not None:
                    err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace").strip()
                    self.erros.append(f"pipe ffmpeg ({rotulo}) encerrou cedo: {err}")
                    return False
                time.sleep(0.025)
            self.proc_ffmpeg = proc
            self.modo_pipe_ffmpeg = True
            print(
                f"Gravando MP4 via pipe ffmpeg [{rotulo}] em '{self.caminho_final}' "
                f"({self.largura}x{self.altura} @ {self.fps:.1f} fps)",
                file=sys.stderr,
            )
            return True
        except OSError as exc:
            self.erros.append(f"falha ao iniciar pipe ffmpeg ({rotulo}): {exc}")
            return False

    def _abrir_writer(self, destino: str):
        for codec in ("XVID", "MJPG", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(destino, fourcc, self.fps, (self.largura, self.altura))
            if writer.isOpened():
                print(
                    f"Gravando base em '{destino}' [{codec}] "
                    f"({self.largura}x{self.altura} @ {self.fps:.1f} fps)",
                    file=sys.stderr,
                )
                return writer
            writer.release()
            self.erros.append(f"VideoWriter falhou com codec {codec}")
        return None

    def escrever(self, frame_bgr: np.ndarray):
        if frame_bgr.dtype != np.uint8:
            frame_bgr = frame_bgr.astype(np.uint8)
        if frame_bgr.shape[1] != self.largura or frame_bgr.shape[0] != self.altura:
            frame_bgr = cv2.resize(frame_bgr, (self.largura, self.altura), interpolation=cv2.INTER_AREA)
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)

        if self.modo_pipe_ffmpeg and self.proc_ffmpeg is not None and self.proc_ffmpeg.stdin is not None:
            try:
                self.proc_ffmpeg.stdin.write(frame_bgr.tobytes())
                return
            except (BrokenPipeError, OSError) as exc:
                # Encerra o pipe quebrado e retoma a gravação no VideoWriter sem perder o resto do vídeo.
                self.modo_pipe_ffmpeg = False
                try:
                    self.proc_ffmpeg.stdin.close()
                except OSError:
                    pass
                stderr_bytes = self.proc_ffmpeg.stderr.read() if self.proc_ffmpeg.stderr else b""
                rc = self.proc_ffmpeg.wait()
                err = stderr_bytes.decode("utf-8", errors="replace").strip()
                self.proc_ffmpeg = None
                self._ativar_fallback_writer(f"pipe ffmpeg quebrou (rc={rc}, {exc}): {err}")

        if self.writer is not None:
            self.writer.write(frame_bgr)

    def fechar(self):
        if self.modo_pipe_ffmpeg and self.proc_ffmpeg is not None:
            try:
                if self.proc_ffmpeg.stdin is not None:
                    self.proc_ffmpeg.stdin.close()
                stderr_bytes = self.proc_ffmpeg.stderr.read() if self.proc_ffmpeg.stderr else b""
                rc = self.proc_ffmpeg.wait()
                if rc == 0:
                    print(f"MP4 final gerado em '{self.caminho_final}'", file=sys.stderr)
                else:
                    err = stderr_bytes.decode("utf-8", errors="replace").strip()
                    print(f"Falha no pipe ffmpeg (rc={rc}): {err}", file=sys.stderr)
            finally:
                self.proc_ffmpeg = None
                self.modo_pipe_ffmpeg = False
            return

        if self.writer is not None:
            self.writer.release()
            self.writer = None

        if not self.caminho_gravacao or not self.converter_para_mp4 or not os.path.exists(self.caminho_gravacao):
            return

        if not self.ffmpeg_bin:
            print(f"AVI salvo em '{self.caminho_gravacao}' (instale ffmpeg para .mp4)", file=sys.stderr)
            return

        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-i", self.caminho_gravacao,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            self.caminho_final,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

        if proc.returncode == 0:
            try:
                os.remove(self.caminho_gravacao)
            except OSError:
                pass
            print(f"MP4 final gerado em '{self.caminho_final}'", file=sys.stderr)
        else:
            print(
                f"Falha ao converter para MP4; AVI preservado em '{self.caminho_gravacao}'. "
                f"Detalhe: {proc.stderr.strip()}",
                file=sys.stderr,
            )


def serializar_objeto(enc) -> dict:
    return {
        "id_objeto": enc.id_objeto,
        "inicio_quadro": enc.inicio_quadro,
        "inicio_seg": enc.inicio_seg,
        "fim_quadro": enc.fim_quadro,
        "fim_seg": enc.fim_seg,
        "duracao_seg": enc.duracao_seg,
        "quadros_vistos": enc.quadros_vistos,
        "nivel_maximo": enc.nivel_maximo,
        "tipo_maximo": enc.tipo_maximo,
        "area_maxima": enc.area_maxima,
        "area_media": enc.area_media,
        "deslocamento_total_px": enc.deslocamento_total_px,
        "caixa_uniao": {
            "x": enc.caixa_uniao.x,
            "y": enc.caixa_uniao.y,
            "w": enc.caixa_uniao.w,
            "h": enc.caixa_uniao.h,
        },
    }


def formatar_status_texto(res) -> str:
    # Resumo em uma linha para acompanhar o andamento sem virar TUI/ASCII
    if not res.movimento_confirmado or not res.rotas:
        return f"q={res.numero_quadro} t={res.tempo_seg:.2f}s sem movimento"

    alvos = ", ".join(
        f"#{r.id_objeto}({r.caixa_norm.x:.2f},{r.caixa_norm.y:.2f})"
        for r in res.rotas
    )
    return (
        f"q={res.numero_quadro} t={res.tempo_seg:.2f}s ativos={res.objetos_ativos_qtd} "
        f"max={res.tipo_destaque} energia={res.energia_movimento:.0f} [{alvos}]"
    )


def desenhar_minimalista(
    canvas: np.ndarray,
    res,
    historico_energia: list[float],
    escala_json: list[dict],
    mostrar_hud: bool,
) -> list[dict]:
    rotas_dict = []

    for rota in res.rotas:
        cor = tuple(int(c) for c in rota.cor_bgr)
        esp = int(rota.espessura)
        pts = [(int(p.x), int(p.y)) for p in rota.pontos]
        w = int(rota.caixa.w)
        h = int(rota.caixa.h)
        razao_aspecto = round(w / h, 3) if h > 0 else 0.0
        fragmentos_fundidos = int(getattr(rota, "fragmentos_fundidos", 1))

        if mostrar_hud:
            for idx, (px, py) in enumerate(pts):
                if idx == 0:
                    cv2.circle(canvas, (px, py), 5, (0, 255, 0), -1)
                elif idx == len(pts) - 1:
                    cv2.circle(canvas, (px, py), 5, (0, 0, 255), -1)
                else:
                    cv2.circle(canvas, (px, py), 2, cor, -1)

            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], cor, max(1, esp - 1))

            cv2.rectangle(
                canvas,
                (int(rota.caixa.x), int(rota.caixa.y)),
                (int(rota.caixa.x) + w, int(rota.caixa.y) + h),
                cor,
                1,
            )
            cv2.putText(
                canvas,
                f"#{rota.id_objeto} N{rota.nivel}:{rota.tipo_movimento} ({rota.confianca:.2f})",
                (int(rota.caixa.x), max(15, int(rota.caixa.y) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                cor,
                2,
            )

        rotas_dict.append({
            "id_objeto": rota.id_objeto,
            "area": rota.area,
            "razao_aspecto": razao_aspecto,
            "fragmentos_fundidos": fragmentos_fundidos,
            "caixa": {"x": rota.caixa.x, "y": rota.caixa.y, "w": w, "h": h},
            "caixa_norm": {
                "x": rota.caixa_norm.x,
                "y": rota.caixa_norm.y,
                "w": rota.caixa_norm.w,
                "h": rota.caixa_norm.h,
            },
            "centroide": {"x": rota.centroide.x, "y": rota.centroide.y},
            "velocidade_px_s": rota.velocidade_px_s,
            "confianca": rota.confianca,
            "nivel": rota.nivel,
            "tipo_movimento": rota.tipo_movimento,
            "cor_bgr": list(rota.cor_bgr),
            "duracao_objeto_seg": rota.duracao_objeto_seg,
            "ponto_inicio": {"x": rota.ponto_inicio.x, "y": rota.ponto_inicio.y},
            "ponto_fim": {"x": rota.ponto_fim.x, "y": rota.ponto_fim.y},
            "pontos": [{"x": px, "y": py} for px, py in pts],
        })

    if mostrar_hud and res.movimento_confirmado:
        cv2.putText(
            canvas,
            f"ATIVOS: {res.objetos_ativos_qtd} | MAX [{res.tipo_destaque.upper()}] | Q:{res.numero_quadro}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            tuple(int(c) for c in res.cor_destaque),
            2,
        )

    if mostrar_hud:
        altura_barra = 48
        y_base = canvas.shape[0]
        cv2.rectangle(canvas, (0, y_base - altura_barra), (canvas.shape[1], y_base), (20, 20, 20), -1)

        janela_energia = historico_energia[-canvas.shape[1]:]
        max_val = max(janela_energia) if janela_energia and max(janela_energia) > 0 else 1.0
        cor_barra = tuple(int(c) for c in escala_json[0]["cor_bgr"]) if escala_json else (200, 200, 200)
        for i, val in enumerate(janela_energia):
            if val > 0:
                altura_pico = int((val / max_val) * (altura_barra - 6))
                cv2.line(canvas, (i, y_base), (i, y_base - altura_pico), cor_barra, 1)

    return rotas_dict


def parse_args():
    parser = argparse.ArgumentParser(
        description="Scanner e renderizador de movimento",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Ordem posicional:\n"
            "  render.py [FONTE] [SAIDA_VIDEO] [SAIDA_JSON] [OPCOES]\n"
            "  Use '..' ou '-' para omitir/usar padrão em argumentos posicionais.\n\n"
            "Exemplos:\n"
            "  render.py video.mp4 saida.mp4 mapa.json --jsonl --save-json\n"
            "  render.py video3.mp4 .. mapa.json --no-video --save-json"
        ),
    )
    parser.add_argument("fonte", nargs="?", default="0", help="Vídeo, imagem ou índice de câmera (ex: 0)")
    parser.add_argument("saida", nargs="?", default="saida_compactada.mp4", help="Vídeo de saída (.mp4 ou .avi)")
    parser.add_argument("saida_json", nargs="?", default="mapa_movimento.json", help="JSON de saída (ou '-' para stdout)")
    parser.add_argument("--frame-b", default=None, help="Segundo frame para comparação direta em imagem")
    parser.add_argument("--no-gui", action="store_true", help="Não abre janela de visualização")
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--show-map", action="store_true", help="Mostra o mapa no terminal (stderr) em tempo real")
    parser.add_argument("--no-video", action="store_true", help="Não grava vídeo, apenas gera JSON/stream")
    parser.add_argument("--no-hud", action="store_true", help="Grava vídeo limpo sem HUD")
    parser.add_argument("--jsonl", action="store_true", help="Emite 1 JSON por linha com movimento no stdout")
    parser.add_argument("--save-json", "--salvar-json", dest="save_json", action="store_true", help="Salva JSON final em arquivo mesmo com --jsonl")
    parser.add_argument("--area-minima", type=float, default=1500.0)
    parser.add_argument("--dist-max-assoc", type=float, default=85.0)
    parser.add_argument("--tolerancia-perda", type=int, default=6)
    parser.add_argument("--min-confirmacao", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--histerese-saida", type=int, default=3)
    return parser.parse_args()


def iterar_frames(fonte, frame_b_path: str | None):
    if isinstance(fonte, str) and os.path.splitext(fonte)[1].lower() in EXTENSOES_IMAGEM:
        img_a = cv2.imread(fonte)
        if img_a is None:
            raise RuntimeError(f"Não foi possível abrir imagem: {fonte}")
        h, w = img_a.shape[:2]
        yield 20.0, w, h, True, img_a, 0.0
        if frame_b_path:
            img_b = cv2.imread(frame_b_path)
            if img_b is None:
                raise RuntimeError(f"Não foi possível abrir frame-b: {frame_b_path}")
            yield 20.0, w, h, True, img_b, 0.05
        return

    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {fonte}")

    fps_origem = cap.get(cv2.CAP_PROP_FPS)
    fps = fps_origem if fps_origem and fps_origem > 0 else 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    eh_arquivo = isinstance(fonte, str)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts_override = (pos_msec / 1000.0) if (eh_arquivo and pos_msec and pos_msec > 0) else -1.0
            yield fps, w, h, eh_arquivo, frame, ts_override
    finally:
        cap.release()


def main():
    args = parse_args()
    fonte_str = normalizar_posicional(args.fonte, "0") or "0"
    saida_video = normalizar_posicional(args.saida, "saida_compactada.mp4", permitir_vazio=True)
    saida_json = normalizar_posicional(args.saida_json, "mapa_movimento.json") or "mapa_movimento.json"

    fonte = int(fonte_str) if fonte_str.isdigit() else fonte_str
    eh_imagem = isinstance(fonte, str) and os.path.splitext(fonte)[1].lower() in EXTENSOES_IMAGEM
    usar_gui = not (args.no_gui or args.headless)
    # Gravação de vídeo depende apenas da opção de vídeo e do destino, sem mágica por nome padrão.
    gravar_video = not (args.no_video or eh_imagem) and bool(saida_video)

    max_largura_video, max_altura_video = 960, 540
    max_largura_tela, max_altura_tela = 1024, 600

    core = None
    escala_json = []
    gravador = None
    w_out = None
    h_out = None
    fps_final = 20.0
    mostrar_hud = not args.no_hud

    historico_energia = []
    quadros_com_movimento = 0
    objetos_por_id = {}
    quadros_registrados = []

    movimento_ativo = False
    quadros_vazios_consecutivos = 0
    eventos_movimento = []
    evento_atual = None
    ultimo_quadro_lido = 0
    ultimo_tempo_lido = 0.0
    ultimo_quadro_movimento = 0
    ultimo_tempo_movimento = 0.0

    nome_janela = "Detector de Movimento"
    if usar_gui:
        cv2.namedWindow(nome_janela, cv2.WINDOW_NORMAL)

    try:
        for fps, w_src, h_src, eh_arquivo, frame, ts_override in iterar_frames(fonte, args.frame_b):
            t_inicio = time.perf_counter()

            if core is None:
                fps_final = fps
                largura_alvo, _ = comprimir_medidas(w_src, h_src, max_largura_video, max_altura_video)
                min_conf = 1 if eh_imagem else args.min_confirmacao
                core = motion_core.MotionDetectorCore(
                    fps=fps,
                    largura_alvo=largura_alvo,
                    area_minima=args.area_minima,
                    dist_max_assoc=args.dist_max_assoc,
                    tolerancia_perda=args.tolerancia_perda,
                    min_quadros_confirmacao=min_conf,
                    learning_rate=args.learning_rate,
                    max_pontos_trilha=80,
                )
                escala_json = [
                    {"nivel": nivel, "tipo": tipo, "cor_bgr": list(cor)}
                    for nivel, tipo, cor in core.escala()
                ]

            res = core.processar_frame(frame, ts_override)
            ultimo_quadro_lido = res.numero_quadro
            ultimo_tempo_lido = res.tempo_seg
            canvas = res.frame_processado.copy()

            if gravador is None and gravar_video and saida_video:
                h_out, w_out = canvas.shape[:2]
                gravador = GravadorVideo(saida_video, fps, w_out, h_out)
            elif w_out is None:
                h_out, w_out = canvas.shape[:2]

            for enc in res.objetos_encerrados:
                objetos_por_id[enc.id_objeto] = serializar_objeto(enc)

            movimento = res.movimento_confirmado
            historico_energia.append(res.energia_movimento)

            if movimento:
                quadros_vazios_consecutivos = 0
                ultimo_quadro_movimento = res.numero_quadro
                ultimo_tempo_movimento = res.tempo_seg
                if not movimento_ativo:
                    movimento_ativo = True
                    evento_atual = {
                        "id_evento": len(eventos_movimento) + 1,
                        "inicio_quadro": res.numero_quadro,
                        "inicio_seg": res.tempo_seg,
                        "fim_quadro": None,
                        "fim_seg": None,
                    }
            elif movimento_ativo:
                quadros_vazios_consecutivos += 1
                if quadros_vazios_consecutivos >= max(1, args.histerese_saida):
                    movimento_ativo = False
                    if evento_atual is not None:
                        evento_atual["fim_quadro"] = ultimo_quadro_movimento
                        evento_atual["fim_seg"] = ultimo_tempo_movimento
                        eventos_movimento.append(evento_atual)
                        evento_atual = None

            rotas_dict = desenhar_minimalista(
                canvas=canvas,
                res=res,
                historico_energia=historico_energia,
                escala_json=escala_json,
                mostrar_hud=mostrar_hud,
            )

            if args.show_map:
                print(formatar_status_texto(res), file=sys.stderr, flush=True)

            if movimento:
                quadros_com_movimento += 1
                registro_quadro = {
                    "quadro": res.numero_quadro,
                    "tempo_seg": res.tempo_seg,
                    "energia_movimento": res.energia_movimento,
                    "nivel_destaque": res.nivel_destaque,
                    "tipo_destaque": res.tipo_destaque,
                    "rotas": rotas_dict,
                }
                if not args.jsonl or args.save_json:
                    quadros_registrados.append(registro_quadro)
                if args.jsonl:
                    print(json.dumps(registro_quadro, ensure_ascii=False), flush=True)

            if gravador is not None:
                gravador.escrever(canvas)

            if usar_gui:
                frame_exibicao = redimensionar_proporcional(canvas, max_largura_tela, max_altura_tela)
                cv2.resizeWindow(nome_janela, frame_exibicao.shape[1], frame_exibicao.shape[0])
                cv2.imshow(nome_janela, frame_exibicao)

                delay_ms_alvo = int(1000 / fps) if eh_arquivo else 1
                gasto_ms = int((time.perf_counter() - t_inicio) * 1000)
                espera = max(1, delay_ms_alvo - gasto_ms) if eh_arquivo else 1
                tecla = cv2.waitKey(espera) & 0xFF
                if tecla == ord("q"):
                    break
                elif tecla == ord("h"):
                    mostrar_hud = not mostrar_hud
    finally:
        if gravador is not None:
            gravador.fechar()
        if usar_gui:
            cv2.destroyAllWindows()

    if core is not None:
        for enc in core.encerrar_restantes():
            objetos_por_id[enc.id_objeto] = serializar_objeto(enc)

    if movimento_ativo and evento_atual is not None:
        evento_atual["fim_quadro"] = ultimo_quadro_movimento or ultimo_quadro_lido
        evento_atual["fim_seg"] = ultimo_tempo_lido if ultimo_tempo_movimento == 0.0 else ultimo_tempo_movimento
        eventos_movimento.append(evento_atual)

    objetos_finalizados = [objetos_por_id[k] for k in sorted(objetos_por_id.keys())]
    pico_energia = max(historico_energia) if historico_energia else 0.0

    dados_finais = {
        "schema_version": "1.2",
        "modo_entrada": "imagem" if eh_imagem else ("camera" if isinstance(fonte, int) else "video"),
        "configuracao": {
            "fonte": str(fonte),
            "video_saida": saida_video if gravar_video else None,
            "largura": w_out or 0,
            "altura": h_out or 0,
            "fps": round(float(fps_final), 2),
            "area_minima": args.area_minima,
            "dist_max_assoc": args.dist_max_assoc,
            "tolerancia_perda": args.tolerancia_perda,
            "min_quadros_confirmacao": 1 if eh_imagem else args.min_confirmacao,
            "learning_rate": args.learning_rate,
            "escala_movimento": escala_json,
        },
        "resumo": {
            "total_quadros_lidos": ultimo_quadro_lido,
            "total_quadros_com_movimento": quadros_com_movimento,
            "total_eventos": len(eventos_movimento),
            "total_objetos_rastreados": len(objetos_finalizados),
            "pico_energia_movimento": round(float(pico_energia), 1),
        },
        "eventos_movimento": eventos_movimento,
        "objetos_rastreados": objetos_finalizados,
        "quadros": quadros_registrados,
    }

    if not args.jsonl:
        if saida_json == "-":
            print(json.dumps(dados_finais, indent=2, ensure_ascii=False))
        else:
            with open(saida_json, "w", encoding="utf-8") as f:
                json.dump(dados_finais, f, indent=2, ensure_ascii=False)
            print(f"JSON detalhado salvo em '{saida_json}'", file=sys.stderr)
    elif args.save_json and saida_json != "-":
        with open(saida_json, "w", encoding="utf-8") as f:
            json.dump(dados_finais, f, indent=2, ensure_ascii=False)
        print(f"JSON detalhado salvo em '{saida_json}'", file=sys.stderr)

    print(
        f"Quadros: {ultimo_quadro_lido} | Com movimento: {quadros_com_movimento} | "
        f"Objetos: {len(objetos_finalizados)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
