/* core do projeto inteiro, os calculos sao feitos em c++ para maior performace,
 e compatibilidade com python*/

#include <cstdlib>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <opencv2/opencv.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <algorithm>
#include <deque>

namespace py = pybind11;

namespace motion_mat {

struct Ponto {
    int x;
    int y;
};

struct Caixa {
    int x;
    int y;
    int w;
    int h;
};

struct CaixaNorm {
    double x;
    double y;
    double w;
    double h;
};

struct RotaSaida {
    int id_objeto;
    double area;
    Caixa caixa;
    CaixaNorm caixa_norm;
    Ponto centroide;
    double vx_s;
    double vy_s;
    double velocidade_px_s;
    double confianca;
    int fragmentos_fundidos;
    int nivel;
    std::string tipo_movimento;
    std::vector<int> cor_bgr;
    int espessura;
    double duracao_objeto_seg;
    Ponto ponto_inicio;
    Ponto ponto_fim;
    std::vector<Ponto> pontos;
};

struct ObjetoFinalizado {
    int id_objeto;
    int inicio_quadro;
    double inicio_seg;
    int fim_quadro;
    double fim_seg;
    double duracao_seg;
    int quadros_vistos;
    int nivel_maximo;
    std::string tipo_maximo;
    double area_maxima;
    double area_media;
    double deslocamento_total_px;
    Caixa caixa_uniao;
};

struct ResultadoQuadro {
    int numero_quadro;
    double tempo_seg;
    int largura;
    int altura;
    bool movimento_confirmado;
    double energia_movimento;
    double energia_normalizada;
    double snr_fundo;
    int objetos_ativos_qtd;
    int nivel_destaque;
    std::string tipo_destaque;
    std::vector<int> cor_destaque;
    std::vector<RotaSaida> rotas;
    std::vector<ObjetoFinalizado> objetos_encerrados;
    py::array_t<uint8_t> frame_processado;
};

struct NivelInfo {
    std::string nome;
    std::vector<int> cor_bgr;
    int espessura;
};

struct ObjetoAtivo {
    int id_objeto;
    int inicio_quadro;
    double inicio_seg;
    int ultimo_quadro;
    double ultimo_seg;
    int quadros_sem_ver;
    int quadros_vistos;
    double cx;
    double cy;
    double vx_s;
    double vy_s;
    double p_pos;
    double p_vel;
    double pred_cx;
    double pred_cy;
    double area_media_tracker;
    double area_maxima;
    double soma_area;
    double deslocamento_total_px;
    cv::Rect caixa_atual;
    cv::Rect caixa_uniao;
    int nivel_maximo;
    std::string tipo_maximo;
    std::deque<Ponto> trilha;
};

struct Deteccao {
    double area;
    cv::Rect caixa;
    double cx;
    double cy;
    double preenchimento;
    double energia_norm;
    int fragmentos_fundidos;
};

static double arredondar(double val, int casas) {
    double fator = std::pow(10.0, casas);
    return std::round(val * fator) / fator;
}

static double calcular_iou(const cv::Rect& a, const cv::Rect& b) {
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.width, b.x + b.width);
    int y2 = std::min(a.y + a.height, b.y + b.height);
    int inter_w = std::max(0, x2 - x1);
    int inter_h = std::max(0, y2 - y1);
    double inter = static_cast<double>(inter_w) * static_cast<double>(inter_h);
    double uniao = static_cast<double>(a.area()) + static_cast<double>(b.area()) - inter;
    return uniao > 0.0 ? inter / uniao : 0.0;
}

static double razao_contencao(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect inter = a & b;
    if (inter.empty()) return 0.0;
    double menor_area = static_cast<double>(std::min(a.area(), b.area()));
    return menor_area > 0.0 ? static_cast<double>(inter.area()) / menor_area : 0.0;
}

class MotionDetectorCore {
public:
    MotionDetectorCore(
        double fps,
        int largura_alvo = 960,
        double area_minima = 1500.0,
        double dist_max_assoc = 85.0,
        int tolerancia_perda = 6,
        int min_quadros_confirmacao = 2,
        double learning_rate = 0.005,
        size_t max_pontos_trilha = 80
    )
        : fps_(fps > 0.0 ? fps : 20.0),
          largura_alvo_(largura_alvo),
          area_minima_(area_minima),
          dist_max_assoc_(dist_max_assoc),
          tolerancia_perda_(tolerancia_perda),
          min_quadros_confirmacao_(std::max(1, min_quadros_confirmacao)),
          learning_rate_(learning_rate),
          max_pontos_trilha_(std::max<size_t>(2, max_pontos_trilha)),
          numero_quadro_(0),
          proximo_id_(1) {
        niveis_ = {
            {"suave",       {255, 220, 100}, 2},
            {"moderado",    {80,  230, 120}, 2},
            {"persistente", {0,   220, 255}, 3},
            {"intenso",     {0,   120, 255}, 4},
            {"critico",     {80,  30,  255}, 5},
        };
        bg_sub_ = cv::createBackgroundSubtractorMOG2(500, 16.0, true);
        bg_sub_->setShadowValue(127);
        bg_sub_->setShadowThreshold(0.55);
        kernel_open_ = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        kernel_close_curto_ = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(13, 7));
    }

    std::vector<std::tuple<int, std::string, std::vector<int>>> escala() const {
        std::vector<std::tuple<int, std::string, std::vector<int>>> out;
        for (size_t i = 0; i < niveis_.size(); ++i) {
            out.emplace_back(static_cast<int>(i + 1), niveis_[i].nome, niveis_[i].cor_bgr);
        }
        return out;
    }

    ResultadoQuadro processar_frame(
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> frame_py,
        double timestamp_override_seg = -1.0,
        bool modo_comparacao_direta = false,
        bool retornar_frame = true
    ) {
        py::buffer_info buf = frame_py.request();
        if (buf.ndim < 2 || buf.shape.size() < 2) {
            throw std::invalid_argument("Frame invalido: esperado array 2D (H, W) ou 3D (H, W, C).");
        }
        int h_orig = static_cast<int>(buf.shape[0]);
        int w_orig = static_cast<int>(buf.shape[1]);
        if (h_orig <= 0 || w_orig <= 0 || buf.ptr == nullptr) {
            throw std::invalid_argument("Frame vazio ou ponteiro nulo.");
        }

        int c_orig = 1;
        if (buf.ndim == 3) {
            if (buf.shape.size() < 3) {
                throw std::invalid_argument("Frame 3D sem dimensao de canais.");
            }
            c_orig = static_cast<int>(buf.shape[2]);
            if (c_orig != 1 && c_orig != 3 && c_orig != 4) {
                throw std::invalid_argument("Numero de canais nao suportado (esperado 1, 3 ou 4).");
            }
        } else if (buf.ndim > 3) {
            throw std::invalid_argument("Frame com mais de 3 dimensoes nao e suportado.");
        }

        int cv_type = (c_orig == 3) ? CV_8UC3 : (c_orig == 4 ? CV_8UC4 : CV_8UC1);
        cv::Mat img_orig(h_orig, w_orig, cv_type, buf.ptr);

        cv::Mat img_bgr;
        if (c_orig == 4) {
            cv::cvtColor(img_orig, img_bgr, cv::COLOR_BGRA2BGR);
        } else if (c_orig == 1) {
            cv::cvtColor(img_orig, img_bgr, cv::COLOR_GRAY2BGR);
        } else {
            img_bgr = img_orig;
        }

        cv::Mat frame_redim = preparar_frame(img_bgr);

        numero_quadro_++;
        double tempo_seg = (timestamp_override_seg >= 0.0)
            ? arredondar(timestamp_override_seg, 3)
            : arredondar(static_cast<double>(numero_quadro_) / fps_, 3);
        ultimo_tempo_seg_ = tempo_seg;

        cv::GaussianBlur(frame_redim, frame_blur_, cv::Size(7, 7), 0);

        cv::cvtColor(frame_redim, buf_gray_, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(buf_gray_, buf_gray_blur_, cv::Size(7, 7), 0);
        if (ultimo_gray_.empty()) {
            ultimo_gray_ = buf_gray_blur_.clone();
        }

        cv::Mat fg_limpa;
        if (modo_comparacao_direta) {
            if (numero_quadro_ == 1) {
                fg_limpa = cv::Mat::zeros(buf_gray_blur_.size(), CV_8UC1);
            } else {
                cv::absdiff(buf_gray_blur_, ultimo_gray_, fg_limpa);
                cv::threshold(fg_limpa, fg_limpa, 28.0, 255.0, cv::THRESH_BINARY);
            }
        } else {
            bg_sub_->apply(frame_blur_, fg_mask_, learning_rate_);
            cv::threshold(fg_mask_, fg_limpa, 200.0, 255.0, cv::THRESH_BINARY);
        }

        // Abertura e fechamento via buffers reaproveitáveis
        cv::erode(fg_limpa, buf_morph_, kernel_open_, cv::Point(-1, -1), 1);
        cv::dilate(buf_morph_, fg_limpa, kernel_open_, cv::Point(-1, -1), 1);
        cv::dilate(fg_limpa, buf_morph_, kernel_close_curto_, cv::Point(-1, -1), 1);
        cv::erode(buf_morph_, fg_limpa, kernel_close_curto_, cv::Point(-1, -1), 1);

        cv::absdiff(buf_gray_blur_, ultimo_gray_, buf_diff_gray_);
        cv::bitwise_and(buf_diff_gray_, fg_limpa, buf_diff_fg_);

        if (numero_quadro_ == 1 || (numero_quadro_ % 4) == 0) {
            cv::bitwise_not(fg_limpa, buf_mask_inv_);
            int pixels_fundo = cv::countNonZero(buf_mask_inv_);
            if (pixels_fundo > 0) {
                cv::Scalar media_ruido = cv::mean(buf_diff_gray_, buf_mask_inv_);
                ruido_fundo_cache_ = std::max(1.0, media_ruido[0]);
            } else {
                ruido_fundo_cache_ = 1.0;
            }
        }
        double ruido_fundo = ruido_fundo_cache_;
        double area_total_frame = std::max(1.0, static_cast<double>(fg_limpa.cols * fg_limpa.rows));

        std::vector<std::vector<cv::Point>> contornos;
        cv::findContours(fg_limpa, contornos, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        double area_frag_min = std::max(300.0, area_minima_ * 0.30);
        std::vector<Deteccao> brutas;
        cv::Rect limites_frame(0, 0, fg_limpa.cols, fg_limpa.rows);

        for (const auto& c : contornos) {
            double area = cv::contourArea(c);
            if (area < area_frag_min) {
                continue;
            }
            cv::Rect box = cv::boundingRect(c) & limites_frame;
            if (box.width <= 0 || box.height <= 0) {
                continue;
            }

            cv::Mat roi_mask = fg_limpa(box);
            cv::Moments m = cv::moments(roi_mask, true);
            double cx = box.x + box.width / 2.0;
            double cy = box.y + box.height / 2.0;
            double massa_mask = area;
            if (m.m00 > 1e-6) {
                cx = box.x + (m.m10 / m.m00);
                cy = box.y + (m.m01 / m.m00);
                massa_mask = m.m00;
            }

            double preench = massa_mask / (static_cast<double>(box.width) * static_cast<double>(box.height));
            if (preench < 0.14) {
                continue;
            }

            cv::Scalar soma_delta = cv::sum(buf_diff_fg_(box));
            double energia_norm = (soma_delta[0] / ruido_fundo) / area_total_frame;

            brutas.push_back({area, box, cx, cy, preench, energia_norm, 1});
        }

        std::sort(brutas.begin(), brutas.end(),
                  [](const Deteccao& a, const Deteccao& b) { return a.area > b.area; });

        std::vector<bool> consumido(brutas.size(), false);
        std::vector<Deteccao> agrupadas;

        for (size_t i = 0; i < brutas.size(); ++i) {
            if (consumido[i]) continue;
            consumido[i] = true;

            cv::Rect caixa_acc = brutas[i].caixa;
            double area_acc = brutas[i].area;
            double energia_acc = brutas[i].energia_norm;
            int frags = 1;

            bool mudou = true;
            while (mudou) {
                mudou = false;
                for (size_t j = 0; j < brutas.size(); ++j) {
                    if (consumido[j]) continue;

                    const cv::Rect& b = brutas[j].caixa;
                    int base_dim = std::min(caixa_acc.width, caixa_acc.height);
                    int margem_x = std::clamp(static_cast<int>(caixa_acc.width * 0.10), 10, 32);
                    int margem_y = std::clamp(static_cast<int>(caixa_acc.height * 0.10), 10, 32);
                    cv::Rect expandida(
                        caixa_acc.x - margem_x,
                        caixa_acc.y - margem_y,
                        caixa_acc.width + 2 * margem_x,
                        caixa_acc.height + 2 * margem_y
                    );

                    bool encosta = !(expandida & b).empty();
                    double iou = calcular_iou(caixa_acc, b);
                    double contencao = razao_contencao(caixa_acc, b);

                    int ov_x = std::max(0, std::min(caixa_acc.x + caixa_acc.width, b.x + b.width) - std::max(caixa_acc.x, b.x));
                    int ov_y = std::max(0, std::min(caixa_acc.y + caixa_acc.height, b.y + b.height) - std::max(caixa_acc.y, b.y));
                    double cob_x = ov_x / static_cast<double>(std::max(1, std::min(caixa_acc.width, b.width)));
                    double cob_y = ov_y / static_cast<double>(std::max(1, std::min(caixa_acc.height, b.height)));

                    int gap_x = std::max(0, std::max(b.x - (caixa_acc.x + caixa_acc.width), caixa_acc.x - (b.x + b.width)));
                    int gap_y = std::max(0, std::max(b.y - (caixa_acc.y + caixa_acc.height), caixa_acc.y - (b.y + b.height)));

                    bool mesmo_bloco_x = (cob_y >= 0.65) && (gap_x <= std::max(20, base_dim / 4));
                    bool mesmo_bloco_y = (cob_x >= 0.65) && (gap_y <= std::max(20, base_dim / 4));
                    bool eh_subparte = (contencao >= 0.55 || iou >= 0.25);
                    double razao_area = brutas[j].area / std::max(1.0, area_acc);
                    bool eh_satelite = encosta && (razao_area <= 0.50) && (mesmo_bloco_x || mesmo_bloco_y);

                    if (eh_subparte || eh_satelite) {
                        caixa_acc |= b;
                        area_acc += brutas[j].area;
                        energia_acc += brutas[j].energia_norm;
                        frags += brutas[j].fragmentos_fundidos;
                        consumido[j] = true;
                        mudou = true;
                    }
                }
            }

            if (area_acc < area_minima_) {
                continue;
            }

            cv::Rect caixa_clip = caixa_acc & limites_frame;
            if (caixa_clip.width <= 0 || caixa_clip.height <= 0) {
                continue;
            }

            cv::Mat roi_uniao = fg_limpa(caixa_clip);
            cv::Moments m_uniao = cv::moments(roi_uniao, true);
            double cx = caixa_clip.x + caixa_clip.width / 2.0;
            double cy = caixa_clip.y + caixa_clip.height / 2.0;
            double massa_uniao = area_acc;
            if (m_uniao.m00 > 1e-6) {
                cx = caixa_clip.x + (m_uniao.m10 / m_uniao.m00);
                cy = caixa_clip.y + (m_uniao.m01 / m_uniao.m00);
                massa_uniao = m_uniao.m00;
            }

            double denom = static_cast<double>(caixa_clip.width) * static_cast<double>(caixa_clip.height);
            double preench = denom > 0.0 ? massa_uniao / denom : 0.0;

            agrupadas.push_back({area_acc, caixa_clip, cx, cy, preench, energia_acc, frags});
        }

        std::sort(agrupadas.begin(), agrupadas.end(),
                  [](const Deteccao& a, const Deteccao& b) { return a.area > b.area; });

        std::vector<Deteccao> deteccoes;
        double energia_quadro = 0.0;
        double energia_norm_quadro = 0.0;

        for (size_t i = 0; i < agrupadas.size(); ++i) {
            bool redundante = false;
            for (const auto& aceita : deteccoes) {
                if (razao_contencao(aceita.caixa, agrupadas[i].caixa) >= 0.75) {
                    redundante = true;
                    break;
                }
            }
            if (redundante) continue;

            deteccoes.push_back(std::move(agrupadas[i]));
            energia_quadro += deteccoes.back().area;
            energia_norm_quadro += deteccoes.back().energia_norm;
        }

        std::swap(buf_gray_blur_, ultimo_gray_);

        // 1. Predição temporal do Kalman 2D
        std::vector<int> ids_ativos;
        ids_ativos.reserve(objetos_ativos_.size());
        const double q_pos = 12.0;
        const double q_vel = 180.0;

        for (auto& kv : objetos_ativos_) {
            ObjetoAtivo& obj = kv.second;
            double dt_pred = std::max(1.0 / fps_, tempo_seg - obj.ultimo_seg);
            obj.pred_cx = obj.cx + obj.vx_s * dt_pred;
            obj.pred_cy = obj.cy + obj.vy_s * dt_pred;
            obj.p_pos += obj.p_vel * dt_pred * dt_pred + q_pos * dt_pred;
            obj.p_vel += q_vel * dt_pred;
            ids_ativos.push_back(kv.first);
        }

        // 2. Associação ótima via algoritmo Húngaro
        std::set<int> ids_associados;
        std::set<size_t> dets_associadas;
        std::map<size_t, int> det_para_obj;

        int n_obj = static_cast<int>(ids_ativos.size());
        int n_det = static_cast<int>(deteccoes.size());

        if (n_obj > 0 && n_det > 0) {
            int n_dim = std::max(n_obj, n_det);
            const double CUSTO_PROIBIDO = 1e7;

            if (static_cast<int>(buf_matriz_custo_.size()) < n_dim) {
                buf_matriz_custo_.assign(n_dim, std::vector<double>(n_dim, CUSTO_PROIBIDO));
            }
            for (int i = 0; i < n_dim; ++i) {
                if (static_cast<int>(buf_matriz_custo_[i].size()) < n_dim) {
                    buf_matriz_custo_[i].resize(n_dim, CUSTO_PROIBIDO);
                }
                std::fill_n(buf_matriz_custo_[i].begin(), n_dim, CUSTO_PROIBIDO);
            }

            if (static_cast<int>(buf_valido_.size()) < n_obj) {
                buf_valido_.assign(n_obj, std::vector<char>(n_det, 0));
            }
            for (int i = 0; i < n_obj; ++i) {
                if (static_cast<int>(buf_valido_[i].size()) < n_det) {
                    buf_valido_[i].resize(n_det, 0);
                }
                std::fill_n(buf_valido_[i].begin(), n_det, 0);
            }

            for (int i = 0; i < n_obj; ++i) {
                const ObjetoAtivo& obj = objetos_ativos_.at(ids_ativos[i]);
                double fator_perda = 1.0 + 0.20 * static_cast<double>(obj.quadros_sem_ver);
                double diag_box = std::hypot(obj.caixa_atual.width, obj.caixa_atual.height);
                double raio_gate = std::max(dist_max_assoc_, diag_box * 0.45) * fator_perda +
                                   std::sqrt(obj.p_pos) * 0.35;
                double raio_gate_sq = raio_gate * raio_gate;
                double dt_gate = std::max(1.0 / fps_, tempo_seg - obj.ultimo_seg);
                double inv_dt_gate = 1.0 / dt_gate;
                double sigma_pos = std::sqrt(std::max(16.0, obj.p_pos));
                double inv_sigma_pos = 1.0 / sigma_pos;

                for (int j = 0; j < n_det; ++j) {
                    const Deteccao& det = deteccoes[j];
                    double dx = det.cx - obj.pred_cx;
                    double dy = det.cy - obj.pred_cy;
                    double dist_sq = dx * dx + dy * dy;

                    bool interseta_caixa = !(obj.caixa_atual & det.caixa).empty();
                    double iou = interseta_caixa ? calcular_iou(obj.caixa_atual, det.caixa) : 0.0;
                    if (dist_sq > raio_gate_sq && iou < 0.25) {
                        continue;
                    }

                    double dist = std::sqrt(dist_sq);
                    double dist_norm = dist * inv_sigma_pos;
                    double razao_area = std::max(det.area, obj.area_media_tracker) /
                                       std::max(1.0, std::min(det.area, obj.area_media_tracker));
                    double pen_area = std::min(1.5, 0.15 * std::log(razao_area));

                    double pen_vel = 0.0;
                    if (obj.quadros_vistos >= 3) {
                        double vel_det_x = (det.cx - obj.cx) * inv_dt_gate;
                        double vel_det_y = (det.cy - obj.cy) * inv_dt_gate;
                        double diff_vel = std::hypot(vel_det_x - obj.vx_s, vel_det_y - obj.vy_s);
                        pen_vel = std::min(1.0, diff_vel / std::max(120.0, dist_max_assoc_ * fps_)) * 0.35;
                    }

                    double custo = dist_norm * (1.0 - 0.50 * iou) + pen_area + pen_vel;
                    buf_matriz_custo_[i][j] = std::max(0.0, custo);
                    buf_valido_[i][j] = 1;
                }
            }

            std::vector<int> par_obj_det = resolver_hungaro_buf(buf_matriz_custo_, n_dim);
            for (int i = 0; i < n_obj; ++i) {
                int j = par_obj_det[i];
                if (j >= 0 && j < n_det && buf_valido_[i][j]) {
                    int obj_id = ids_ativos[i];
                    size_t det_idx = static_cast<size_t>(j);
                    ids_associados.insert(obj_id);
                    dets_associadas.insert(det_idx);
                    det_para_obj[det_idx] = obj_id;
                }
            }

            if (buf_matriz_custo_.capacity() > static_cast<size_t>(std::max(32, n_dim * 3))) {
                buf_matriz_custo_.resize(n_dim);
                buf_matriz_custo_.shrink_to_fit();
            }
            if (buf_valido_.capacity() > static_cast<size_t>(std::max(32, n_dim * 3))) {
                buf_valido_.resize(n_dim);
                buf_valido_.shrink_to_fit();
            }
        }

        // 3. Atualização do Kalman 2D
        const double r_med = 18.0;
        for (const auto& kv : det_para_obj) {
            size_t det_idx = kv.first;
            int obj_id = kv.second;
            const auto& det = deteccoes[det_idx];
            auto& obj = objetos_ativos_.at(obj_id);

            double dt_real = std::max(1.0 / fps_, tempo_seg - obj.ultimo_seg);
            double inov_x = det.cx - obj.pred_cx;
            double inov_y = det.cy - obj.pred_cy;

            double razao_area_atual = det.area / std::max(1.0, obj.area_media_tracker);
            bool objeto_sumindo = (razao_area_atual < 0.55 && obj.quadros_vistos >= min_quadros_confirmacao_);
            bool em_confirmacao = (obj.quadros_vistos < min_quadros_confirmacao_);

            double k_pos = obj.p_pos / (obj.p_pos + r_med);
            if (objeto_sumindo) {
                k_pos *= 0.35;
            }

            double k_vel = 0.0;
            if (em_confirmacao) {
                k_vel = (k_pos * 0.15) / dt_real;
            } else if (!objeto_sumindo) {
                k_vel = (k_pos * 0.5) / dt_real;
            }

            double novo_cx = obj.pred_cx + k_pos * inov_x;
            double novo_cy = obj.pred_cy + k_pos * inov_y;

            if (objeto_sumindo) {
                obj.vx_s *= 0.65;
                obj.vy_s *= 0.65;
            } else {
                obj.vx_s += k_vel * inov_x;
                obj.vy_s += k_vel * inov_y;
            }

            double vel_max = std::max(500.0, dist_max_assoc_ * fps_ * 1.5);
            double vel_norm = std::hypot(obj.vx_s, obj.vy_s);
            if (vel_norm > vel_max) {
                double escala = vel_max / vel_norm;
                obj.vx_s *= escala;
                obj.vy_s *= escala;
            }

            double passo = std::hypot(novo_cx - obj.cx, novo_cy - obj.cy);
            obj.cx = novo_cx;
            obj.cy = novo_cy;
            obj.p_pos = (1.0 - k_pos) * obj.p_pos;
            obj.p_vel = std::max(10.0, obj.p_vel * (1.0 - 0.3 * k_pos));

            obj.deslocamento_total_px += passo;
            obj.quadros_sem_ver = 0;
            obj.quadros_vistos += 1;
            obj.ultimo_quadro = numero_quadro_;
            obj.ultimo_seg = tempo_seg;
            obj.soma_area += det.area;
            obj.area_media_tracker = obj.soma_area / static_cast<double>(obj.quadros_vistos);

            int w_suave = static_cast<int>(std::round(0.7 * obj.caixa_atual.width + 0.3 * det.caixa.width));
            int h_suave = static_cast<int>(std::round(0.7 * obj.caixa_atual.height + 0.3 * det.caixa.height));
            int x_suave = static_cast<int>(std::round(0.7 * obj.caixa_atual.x + 0.3 * det.caixa.x));
            int y_suave = static_cast<int>(std::round(0.7 * obj.caixa_atual.y + 0.3 * det.caixa.y));
            obj.caixa_atual = cv::Rect(x_suave, y_suave, std::max(1, w_suave), std::max(1, h_suave)) & limites_frame;
            obj.caixa_uniao = obj.caixa_uniao | det.caixa;

            if (det.area > obj.area_maxima) {
                obj.area_maxima = det.area;
            }

            if (!objeto_sumindo) {
                empurrar_trilha(obj, {
                    static_cast<int>(std::round(obj.cx)),
                    static_cast<int>(std::round(obj.cy))
                });
            }
        }

        // 4. Cria novos objetos
        for (size_t i = 0; i < deteccoes.size(); ++i) {
            if (!dets_associadas.count(i)) {
                int novo_id = proximo_id_++;
                ObjetoAtivo novo;
                novo.id_objeto = novo_id;
                novo.inicio_quadro = numero_quadro_;
                novo.inicio_seg = tempo_seg;
                novo.ultimo_quadro = numero_quadro_;
                novo.ultimo_seg = tempo_seg;
                novo.quadros_sem_ver = 0;
                novo.quadros_vistos = 1;
                novo.cx = deteccoes[i].cx;
                novo.cy = deteccoes[i].cy;
                novo.vx_s = 0.0;
                novo.vy_s = 0.0;
                novo.p_pos = 36.0;
                novo.p_vel = 400.0;
                novo.pred_cx = novo.cx;
                novo.pred_cy = novo.cy;
                novo.area_media_tracker = deteccoes[i].area;
                novo.area_maxima = deteccoes[i].area;
                novo.soma_area = deteccoes[i].area;
                novo.deslocamento_total_px = 0.0;
                novo.caixa_atual = deteccoes[i].caixa;
                novo.caixa_uniao = deteccoes[i].caixa;
                novo.nivel_maximo = 1;
                novo.tipo_maximo = niveis_[0].nome;
                novo.trilha.push_back({
                    static_cast<int>(std::round(deteccoes[i].cx)),
                    static_cast<int>(std::round(deteccoes[i].cy))
                });

                objetos_ativos_[novo_id] = novo;
                det_para_obj[i] = novo_id;
            }
        }

        // 5. Encerra objetos perdidos
        std::vector<int> ids_remover;
        for (auto& kv : objetos_ativos_) {
            if (!ids_associados.count(kv.first)) {
                kv.second.quadros_sem_ver += 1;
                if (kv.second.quadros_sem_ver > tolerancia_perda_) {
                    ids_remover.push_back(kv.first);
                }
            }
        }

        ResultadoQuadro res;
        res.numero_quadro = numero_quadro_;
        res.tempo_seg = tempo_seg;
        res.largura = frame_redim.cols;
        res.altura = frame_redim.rows;
        res.movimento_confirmado = false;
        res.energia_movimento = 0.0;
        res.energia_normalizada = 0.0;
        res.snr_fundo = arredondar(ruido_fundo, 3);
        res.objetos_ativos_qtd = 0;
        res.nivel_destaque = 1;
        res.tipo_destaque = niveis_[0].nome;
        res.cor_destaque = niveis_[0].cor_bgr;

        for (int id_rem : ids_remover) {
            ObjetoAtivo enc = objetos_ativos_.at(id_rem);
            objetos_ativos_.erase(id_rem);
            res.objetos_encerrados.push_back(montar_finalizado(enc));
        }

        int confirmados_qtd = 0;
        double inv_w = frame_redim.cols > 0 ? 1.0 / frame_redim.cols : 0.0;
        double inv_h = frame_redim.rows > 0 ? 1.0 / frame_redim.rows : 0.0;

        for (size_t i = 0; i < deteccoes.size(); ++i) {
            int obj_id = det_para_obj[i];
            auto& obj = objetos_ativos_.at(obj_id);

            if (obj.quadros_vistos < min_quadros_confirmacao_) {
                continue;
            }
            confirmados_qtd++;

            double duracao_obj = std::max(0.0, tempo_seg - obj.inicio_seg);
            auto [nivel, tipo, cor, esp] = resolver_estilo(deteccoes[i].area, duracao_obj);

            if (nivel > obj.nivel_maximo) {
                obj.nivel_maximo = nivel;
                obj.tipo_maximo = tipo;
            }
            if (nivel > res.nivel_destaque) {
                res.nivel_destaque = nivel;
                res.tipo_destaque = tipo;
                res.cor_destaque = cor;
            }

            std::vector<Ponto> pontos_rota(obj.trilha.begin(), obj.trilha.end());
            if (pontos_rota.empty()) {
                continue;
            }

            double vel_px_s = std::hypot(obj.vx_s, obj.vy_s);
            double confianca = std::min(1.0, 0.5 * deteccoes[i].preenchimento + 0.5 * std::min(1.0, obj.quadros_vistos / 5.0));

            RotaSaida rota;
            rota.id_objeto = obj_id;
            rota.area = arredondar(deteccoes[i].area, 1);
            rota.caixa = {deteccoes[i].caixa.x, deteccoes[i].caixa.y, deteccoes[i].caixa.width, deteccoes[i].caixa.height};
            rota.caixa_norm = {
                arredondar(deteccoes[i].caixa.x * inv_w, 4),
                arredondar(deteccoes[i].caixa.y * inv_h, 4),
                arredondar(deteccoes[i].caixa.width * inv_w, 4),
                arredondar(deteccoes[i].caixa.height * inv_h, 4),
            };
            rota.centroide = {
                static_cast<int>(std::round(obj.cx)),
                static_cast<int>(std::round(obj.cy))
            };
            rota.vx_s = arredondar(obj.vx_s, 2);
            rota.vy_s = arredondar(obj.vy_s, 2);
            rota.velocidade_px_s = arredondar(vel_px_s, 2);
            rota.confianca = arredondar(confianca, 3);
            rota.fragmentos_fundidos = deteccoes[i].fragmentos_fundidos;
            rota.nivel = nivel;
            rota.tipo_movimento = tipo;
            rota.cor_bgr = cor;
            rota.espessura = esp;
            rota.duracao_objeto_seg = arredondar(duracao_obj, 3);
            rota.ponto_inicio = pontos_rota.front();
            rota.ponto_fim = pontos_rota.back();
            rota.pontos = std::move(pontos_rota);
            res.rotas.push_back(std::move(rota));
        }

        res.movimento_confirmado = confirmados_qtd > 0;
        res.energia_movimento = res.movimento_confirmado ? arredondar(energia_quadro, 1) : 0.0;
        res.energia_normalizada = res.movimento_confirmado ? arredondar(energia_norm_quadro, 6) : 0.0;
        res.objetos_ativos_qtd = confirmados_qtd;
        res.frame_processado = retornar_frame ? mat_para_numpy(frame_redim) : py::array_t<uint8_t>();
        return res;
    }

    std::vector<ObjetoFinalizado> encerrar_restantes() {
        std::vector<ObjetoFinalizado> finais;
        for (const auto& kv : objetos_ativos_) {
            finais.push_back(montar_finalizado(kv.second));
        }
        objetos_ativos_.clear();
        return finais;
    }

private:
    double fps_;
    int largura_alvo_;
    double area_minima_;
    double dist_max_assoc_;
    int tolerancia_perda_;
    int min_quadros_confirmacao_;
    double learning_rate_;
    size_t max_pontos_trilha_;

    int numero_quadro_;
    int proximo_id_;
    double ultimo_tempo_seg_ = 0.0;
    double ruido_fundo_cache_ = 1.0;

    cv::Ptr<cv::BackgroundSubtractorMOG2> bg_sub_;
    cv::Mat kernel_open_;
    cv::Mat kernel_close_curto_;
    cv::Mat frame_blur_;
    cv::Mat fg_mask_;
    cv::Mat ultimo_gray_;

    cv::Mat buf_gray_;
    cv::Mat buf_gray_blur_;
    cv::Mat buf_diff_gray_;
    cv::Mat buf_diff_fg_;
    cv::Mat buf_mask_inv_;
    cv::Mat buf_morph_;
    cv::Mat buf_frame_redim_;

    std::vector<std::vector<double>> buf_matriz_custo_;
    std::vector<std::vector<char>> buf_valido_;
    std::vector<double> buf_u_, buf_v_, buf_minv_;
    std::vector<int> buf_p_, buf_way_;
    std::vector<char> buf_used_;

    std::vector<NivelInfo> niveis_;
    std::map<int, ObjetoAtivo> objetos_ativos_;

    std::vector<int> resolver_hungaro_buf(const std::vector<std::vector<double>>& custo, int n) {
        buf_u_.assign(n + 1, 0.0);
        buf_v_.assign(n + 1, 0.0);
        buf_p_.assign(n + 1, 0);
        buf_way_.assign(n + 1, 0);
        buf_minv_.resize(n + 1);
        buf_used_.resize(n + 1);
        const double INF = 1e12;

        for (int i = 1; i <= n; ++i) {
            buf_p_[0] = i;
            int j0 = 0;
            std::fill(buf_minv_.begin(), buf_minv_.end(), INF);
            std::fill(buf_used_.begin(), buf_used_.end(), 0);

            do {
                buf_used_[j0] = 1;
                int i0 = buf_p_[j0];
                double delta = INF;
                int j1 = 0;

                for (int j = 1; j <= n; ++j) {
                    if (!buf_used_[j]) {
                        double cur = custo[i0 - 1][j - 1] - buf_u_[i0] - buf_v_[j];
                        if (cur < buf_minv_[j]) {
                            buf_minv_[j] = cur;
                            buf_way_[j] = j0;
                        }
                        if (buf_minv_[j] < delta) {
                            delta = buf_minv_[j];
                            j1 = j;
                        }
                    }
                }

                for (int j = 0; j <= n; ++j) {
                    if (buf_used_[j]) {
                        buf_u_[buf_p_[j]] += delta;
                        buf_v_[j] -= delta;
                    } else {
                        buf_minv_[j] -= delta;
                    }
                }
                j0 = j1;
            } while (buf_p_[j0] != 0);

            do {
                int j1 = buf_way_[j0];
                buf_p_[j0] = buf_p_[j1];
                j0 = j1;
            } while (j0 != 0);
        }

        std::vector<int> atribuicao(n, -1);
        for (int j = 1; j <= n; ++j) {
            if (buf_p_[j] > 0) {
                atribuicao[buf_p_[j] - 1] = j - 1;
            }
        }
        return atribuicao;
    }

    void empurrar_trilha(ObjetoAtivo& obj, Ponto p) const {
        if (!obj.trilha.empty()) {
            const Ponto& ult = obj.trilha.back();
            if (std::hypot(p.x - ult.x, p.y - ult.y) < 3.0) {
                return;
            }
        }
        obj.trilha.push_back(p);
        while (obj.trilha.size() > max_pontos_trilha_) {
            obj.trilha.pop_front();
        }
    }

    void preparar_frame_em_buffer(const cv::Mat& img, cv::Mat& destino) const {
        if (largura_alvo_ > 0 && img.cols != largura_alvo_) {
            double proporcao = static_cast<double>(largura_alvo_) / static_cast<double>(img.cols);
            int nova_largura = largura_alvo_ - (largura_alvo_ % 2);
            int nova_altura = std::max(2, static_cast<int>(std::round(img.rows * proporcao)));
            nova_altura = nova_altura - (nova_altura % 2);
            int interp = (nova_largura < img.cols) ? cv::INTER_AREA : cv::INTER_LINEAR;
            cv::resize(img, destino, cv::Size(nova_largura, nova_altura), 0.0, 0.0, interp);
            return;
        }
        if (img.data == destino.data && img.size() == destino.size() && img.type() == destino.type()) {
            return;
        }
        img.copyTo(destino);
    }

    cv::Mat preparar_frame(const cv::Mat& img) const {
        if (largura_alvo_ > 0 && img.cols != largura_alvo_) {
            double proporcao = static_cast<double>(largura_alvo_) / static_cast<double>(img.cols);
            int nova_largura = largura_alvo_ - (largura_alvo_ % 2);
            int nova_altura = std::max(2, static_cast<int>(std::round(img.rows * proporcao)));
            nova_altura = nova_altura - (nova_altura % 2);
            int interp = (nova_largura < img.cols) ? cv::INTER_AREA : cv::INTER_LINEAR;
            cv::Mat out;
            cv::resize(img, out, cv::Size(nova_largura, nova_altura), 0.0, 0.0, interp);
            return out;
        }
        return img.clone();
    }

    int nivel_base_por_area(double area) const {
        if (area < 2000.0) return 1;
        if (area < 5000.0) return 2;
        return 3;
    }

    int bonus_por_duracao(double duracao_seg) const {
        if (duracao_seg >= 8.0) return 2;
        if (duracao_seg >= 3.0) return 1;
        return 0;
    }

    std::tuple<int, std::string, std::vector<int>, int> resolver_estilo(double area, double duracao_seg) const {
        int base = nivel_base_por_area(area);
        int bonus = bonus_por_duracao(duracao_seg);
        int idx = std::min(static_cast<int>(niveis_.size()) - 1, (base - 1) + bonus);
        const auto& info = niveis_[idx];
        return {idx + 1, info.nome, info.cor_bgr, info.espessura};
    }

    ObjetoFinalizado montar_finalizado(const ObjetoAtivo& obj) const {
        double duracao = std::max(0.0, arredondar(obj.ultimo_seg - obj.inicio_seg, 3));
        double area_media = obj.quadros_vistos > 0 ? obj.soma_area / obj.quadros_vistos : 0.0;
        return {
            obj.id_objeto,
            obj.inicio_quadro,
            obj.inicio_seg,
            obj.ultimo_quadro,
            obj.ultimo_seg,
            duracao,
            obj.quadros_vistos,
            obj.nivel_maximo,
            obj.tipo_maximo,
            arredondar(obj.area_maxima, 1),
            arredondar(area_media, 1),
            arredondar(obj.deslocamento_total_px, 1),
            {obj.caixa_uniao.x, obj.caixa_uniao.y, obj.caixa_uniao.width, obj.caixa_uniao.height},
        };
    }

    static py::array_t<uint8_t> mat_para_numpy(const cv::Mat& mat) {
        cv::Mat contigua = mat.isContinuous() ? mat : mat.clone();
        py::array_t<uint8_t> arr({contigua.rows, contigua.cols, contigua.channels()});
        std::memcpy(arr.mutable_data(), contigua.data, contigua.total() * contigua.elemSize());
        return arr;
    }
};

} // namespace motion_mat

PYBIND11_MODULE(motion_core, m) {
    using namespace motion_mat;
    m.doc() = "Nucleo de calculo e verificacao de movimento em C++ com OpenCV";

    py::class_<Ponto>(m, "Ponto")
        .def_readonly("x", &Ponto::x)
        .def_readonly("y", &Ponto::y);

    py::class_<Caixa>(m, "Caixa")
        .def_readonly("x", &Caixa::x)
        .def_readonly("y", &Caixa::y)
        .def_readonly("w", &Caixa::w)
        .def_readonly("h", &Caixa::h);

    py::class_<CaixaNorm>(m, "CaixaNorm")
        .def_readonly("x", &CaixaNorm::x)
        .def_readonly("y", &CaixaNorm::y)
        .def_readonly("w", &CaixaNorm::w)
        .def_readonly("h", &CaixaNorm::h);

    py::class_<RotaSaida>(m, "RotaSaida")
        .def_readonly("id_objeto", &RotaSaida::id_objeto)
        .def_readonly("area", &RotaSaida::area)
        .def_readonly("caixa", &RotaSaida::caixa)
        .def_readonly("caixa_norm", &RotaSaida::caixa_norm)
        .def_readonly("centroide", &RotaSaida::centroide)
        .def_readonly("vx_s", &RotaSaida::vx_s)
        .def_readonly("vy_s", &RotaSaida::vy_s)
        .def_readonly("velocidade_px_s", &RotaSaida::velocidade_px_s)
        .def_readonly("confianca", &RotaSaida::confianca)
        .def_readonly("fragmentos_fundidos", &RotaSaida::fragmentos_fundidos)
        .def_readonly("nivel", &RotaSaida::nivel)
        .def_readonly("tipo_movimento", &RotaSaida::tipo_movimento)
        .def_readonly("cor_bgr", &RotaSaida::cor_bgr)
        .def_readonly("espessura", &RotaSaida::espessura)
        .def_readonly("duracao_objeto_seg", &RotaSaida::duracao_objeto_seg)
        .def_readonly("ponto_inicio", &RotaSaida::ponto_inicio)
        .def_readonly("ponto_fim", &RotaSaida::ponto_fim)
        .def_readonly("pontos", &RotaSaida::pontos);

    py::class_<ObjetoFinalizado>(m, "ObjetoFinalizado")
        .def_readonly("id_objeto", &ObjetoFinalizado::id_objeto)
        .def_readonly("inicio_quadro", &ObjetoFinalizado::inicio_quadro)
        .def_readonly("inicio_seg", &ObjetoFinalizado::inicio_seg)
        .def_readonly("fim_quadro", &ObjetoFinalizado::fim_quadro)
        .def_readonly("fim_seg", &ObjetoFinalizado::fim_seg)
        .def_readonly("duracao_seg", &ObjetoFinalizado::duracao_seg)
        .def_readonly("quadros_vistos", &ObjetoFinalizado::quadros_vistos)
        .def_readonly("nivel_maximo", &ObjetoFinalizado::nivel_maximo)
        .def_readonly("tipo_maximo", &ObjetoFinalizado::tipo_maximo)
        .def_readonly("area_maxima", &ObjetoFinalizado::area_maxima)
        .def_readonly("area_media", &ObjetoFinalizado::area_media)
        .def_readonly("deslocamento_total_px", &ObjetoFinalizado::deslocamento_total_px)
        .def_readonly("caixa_uniao", &ObjetoFinalizado::caixa_uniao);

    py::class_<ResultadoQuadro>(m, "ResultadoQuadro")
        .def_readonly("numero_quadro", &ResultadoQuadro::numero_quadro)
        .def_readonly("tempo_seg", &ResultadoQuadro::tempo_seg)
        .def_readonly("largura", &ResultadoQuadro::largura)
        .def_readonly("altura", &ResultadoQuadro::altura)
        .def_readonly("movimento_confirmado", &ResultadoQuadro::movimento_confirmado)
        .def_readonly("energia_movimento", &ResultadoQuadro::energia_movimento)
        .def_readonly("energia_normalizada", &ResultadoQuadro::energia_normalizada)
        .def_readonly("snr_fundo", &ResultadoQuadro::snr_fundo)
        .def_readonly("objetos_ativos_qtd", &ResultadoQuadro::objetos_ativos_qtd)
        .def_readonly("nivel_destaque", &ResultadoQuadro::nivel_destaque)
        .def_readonly("tipo_destaque", &ResultadoQuadro::tipo_destaque)
        .def_readonly("cor_destaque", &ResultadoQuadro::cor_destaque)
        .def_readonly("rotas", &ResultadoQuadro::rotas)
        .def_readonly("objetos_encerrados", &ResultadoQuadro::objetos_encerrados)
        .def_readonly("frame_processado", &ResultadoQuadro::frame_processado);

    py::class_<MotionDetectorCore>(m, "MotionDetectorCore")
        .def(py::init<double, int, double, double, int, int, double, size_t>(),
             py::arg("fps"),
             py::arg("largura_alvo") = 960,
             py::arg("area_minima") = 1500.0,
             py::arg("dist_max_assoc") = 85.0,
             py::arg("tolerancia_perda") = 6,
             py::arg("min_quadros_confirmacao") = 2,
             py::arg("learning_rate") = 0.005,
             py::arg("max_pontos_trilha") = 80)
        .def("escala", &MotionDetectorCore::escala)
        .def("processar_frame", &MotionDetectorCore::processar_frame,
             py::arg("frame"),
             py::arg("timestamp_override_seg") = -1.0,
             py::arg("modo_comparacao_direta") = false,
             py::arg("retornar_frame") = true)
        .def("encerrar_restantes", &MotionDetectorCore::encerrar_restantes);
}
