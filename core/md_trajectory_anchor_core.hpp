// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Alexander Allan (MDMAchine) -- A&E Concepts
//
// MD Trajectory Anchor V4 -- Header-Only C++20 Core
// Stateful latent path stabilizer for flow-matching and diffusion ODE/SDE trajectories.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace md::trajectory_anchor {

inline constexpr double kEpsilon = 1e-8;
inline constexpr double kPressureCap = 5e-4;

struct Config {
    int warmup_steps = 2;
    bool inertia_engine = true;
    double inertia_alpha = 0.15;
    bool memory_buffer = false;
    double memory_blend = 0.12;
    bool concept_lock = true;
    double concept_sigma_power = 1.0;
    bool identity_anchor = false;
    double anchor_sigma = 0.5;
    double anchor_blend = 0.08;
    bool tonal_anchor = true;
    double tonal_strength = 0.15;
    bool look_back_enabled = false;
    double look_back_lambda = 0.15;
    double look_back_snr_power = 1.3;
    bool rms_servo = false;
    double rms_target_min = 1.2;
    double rms_target_max = 2.5;
    double rms_servo_gain = 0.6;
    bool latent_pressure = false;
    double pressure_target_rms = 2.0;
    double pressure_target_entropy = 7.5;
    double safety_clamp = 2.5;
};

inline double compute_rms(std::span<const float> a) noexcept {
    if (a.empty()) return 0.0;
    double s = 0.0;
    for (float v : a) s += static_cast<double>(v) * static_cast<double>(v);
    return std::sqrt(s / static_cast<double>(a.size()) + kEpsilon);
}

inline double compute_shannon_entropy(std::span<const float> a) noexcept {
    if (a.empty()) return 5.0;
    double sum = 0.0;
    for (float v : a) sum += std::abs(static_cast<double>(v)) + 1e-7;
    const double inv_sum = 1.0 / (sum + 1e-8);
    const double inv_ln2 = 1.0 / std::log(2.0);
    double h = 0.0;
    for (float v : a) {
        const double p = (std::abs(static_cast<double>(v)) + 1e-7) * inv_sum;
        h -= p * std::log(p + kEpsilon) * inv_ln2;
    }
    h = std::max(0.05, h);
    return std::isfinite(h) ? h : 5.0;
}

inline double compute_spectral_centroid(std::span<const float> a) noexcept {
    double sum_mag = 0.0;
    double sum_w = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double m = std::abs(static_cast<double>(a[i]));
        sum_mag += m;
        sum_w += m * static_cast<double>(i);
    }
    if (sum_mag < kEpsilon) return 0.0;
    return sum_w / sum_mag;
}

inline std::array<double, 4> compute_band_energy(std::span<const float> a) noexcept {
    std::array<double, 4> bands{0.0, 0.0, 0.0, 0.0};
    const std::size_t n = a.size();
    if (n == 0) return bands;
    const std::size_t bsize = n / 4;
    for (std::size_t b = 0; b < 4; ++b) {
        const std::size_t lo = b * bsize;
        const std::size_t hi = (b == 3) ? (n - 1) : (lo + bsize - 1);
        double s = 0.0;
        std::size_t count = 0;
        for (std::size_t i = lo; i <= hi && i < n; ++i) {
            s += std::abs(static_cast<double>(a[i]));
            ++count;
        }
        bands[b] = s / static_cast<double>(std::max<std::size_t>(count, 1));
    }
    return bands;
}

inline bool is_safe(std::span<const float> a) noexcept {
    for (float v : a) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

class Solver {
public:
    explicit Solver(Config cfg = {}) : cfg_(cfg) {}

    [[nodiscard]] const Config& config() const noexcept { return cfg_; }
    void set_config(const Config& cfg) noexcept { cfg_ = cfg; }

    void reset(std::size_t n = 0) {
        has_sigma_max_ = false;
        sigma_max_ = 1.0;
        has_prev_ = false;
        has_velocity_ = false;
        has_anchor_ = false;
        has_tonal_ref_ = false;
        tonal_ref_centroid_ = 0.0;
        tonal_ref_bands_ = {0.0, 0.0, 0.0, 0.0};
        last_entropy_ = 7.5;
        hist_head_ = 0;
        hist_count_ = 0;
        last_n_ = n;
        out_buf_.assign(n, 0.0f);
        fallback_buf_.assign(n, 0.0f);
        vel_old_buf_.assign(n, 0.0f);
        vel_raw_buf_.assign(n, 0.0f);
        anchor_buf_.assign(n, 0.0f);
        prev_out_buf_.assign(n, 0.0f);
        for (auto& slot : history_) slot.assign(n, 0.0f);
    }

    void step(std::span<float> xt,
              std::span<const float> vt,
              double t_curr,
              double t_prev,
              int step_index = 0) {
        const std::size_t n = xt.size();
        if (n == 0 || vt.size() != n) return;

        // 1. State reset on generation start or latent length change
        if (n != last_n_ || step_index == 0) {
            reset(n);
        }

        if (!has_sigma_max_) {
            sigma_max_ = t_curr;
            has_sigma_max_ = true;
        }

        const double sigma_ratio = std::clamp(t_curr / std::max(sigma_max_, kEpsilon), 0.0, 1.0);
        const bool past_warmup = (step_index >= cfg_.warmup_steps);

        // 2. Entropy measurement from xt
        last_entropy_ = compute_shannon_entropy(xt);

        // 3. Euler advance
        const double dt = t_prev - t_curr;
        for (std::size_t i = 0; i < n; ++i) {
            const float v = static_cast<float>(static_cast<double>(xt[i]) + dt * static_cast<double>(vt[i]));
            out_buf_[i] = v;
            fallback_buf_[i] = v;
        }

        // 4. Latent pressure
        if (cfg_.latent_pressure) {
            const double cur_rms = compute_rms(out_buf_);
            const double target_product = cfg_.pressure_target_entropy * cfg_.pressure_target_rms;
            const double cur_product = last_entropy_ * cur_rms;
            const double corr = std::clamp(
                (target_product - cur_product) / (target_product + kEpsilon),
                -kPressureCap,
                kPressureCap);
            if (std::abs(corr) > 1e-6) {
                const double scale = 1.0 + corr;
                for (std::size_t i = 0; i < n; ++i) {
                    out_buf_[i] = static_cast<float>(static_cast<double>(out_buf_[i]) * scale);
                }
            }
        }

        // 5. Memory buffer (3-step ring buffer)
        if (cfg_.memory_buffer && past_warmup && hist_count_ > 0) {
            const double hw = 1.0 / static_cast<double>(hist_count_);
            const double mb = cfg_.memory_blend;
            const double inv_mb = 1.0 - mb;
            for (std::size_t i = 0; i < n; ++i) {
                double sum_h = 0.0;
                for (std::size_t h = 0; h < hist_count_; ++h) sum_h += history_[h][i];
                out_buf_[i] = static_cast<float>(inv_mb * out_buf_[i] + mb * (sum_h * hw));
            }
        }

        // 6. Inertia engine (EMA velocity carry-over)
        if (cfg_.inertia_engine && past_warmup && has_prev_) {
            for (std::size_t i = 0; i < n; ++i) {
                vel_raw_buf_[i] = out_buf_[i] - prev_out_buf_[i];
            }
            if (has_velocity_) {
                for (std::size_t i = 0; i < n; ++i) {
                    vel_old_buf_[i] = static_cast<float>(0.8 * vel_old_buf_[i] + 0.2 * vel_raw_buf_[i]);
                }
            } else {
                std::copy(vel_raw_buf_.begin(), vel_raw_buf_.end(), vel_old_buf_.begin());
                has_velocity_ = true;
            }
            const double alpha = cfg_.inertia_alpha * std::clamp(last_entropy_ / 7.5, 0.0, 1.5);
            for (std::size_t i = 0; i < n; ++i) {
                out_buf_[i] = static_cast<float>(out_buf_[i] + alpha * vel_old_buf_[i]);
            }
        }

        // 7. Concept lock (sigma-adaptive stability mask)
        if (cfg_.concept_lock && past_warmup && has_prev_) {
            const double sigma_mod = std::pow(sigma_ratio, cfg_.concept_sigma_power);
            if (sigma_mod > 1e-4) {
                for (std::size_t i = 0; i < n; ++i) {
                    const double delta = std::abs(static_cast<double>(out_buf_[i] - prev_out_buf_[i]));
                    const double arg = std::clamp(delta * 40.0 - 2.0, -60.0, 60.0);
                    const double lock_w = (1.0 / (1.0 + std::exp(arg))) * sigma_mod;
                    out_buf_[i] = static_cast<float>((1.0 - lock_w) * out_buf_[i] + lock_w * prev_out_buf_[i]);
                }
            }
        }

        // 8. Identity anchor
        if (cfg_.identity_anchor && past_warmup) {
            if (!has_anchor_ && sigma_ratio <= cfg_.anchor_sigma) {
                std::copy(out_buf_.begin(), out_buf_.end(), anchor_buf_.begin());
                has_anchor_ = true;
            } else if (has_anchor_) {
                const double ab = cfg_.anchor_blend;
                const double inv_ab = 1.0 - ab;
                for (std::size_t i = 0; i < n; ++i) {
                    out_buf_[i] = static_cast<float>(inv_ab * out_buf_[i] + ab * anchor_buf_[i]);
                }
            }
        }

        // 9. Tonal anchor (spectral centroid + 4-band ratio correction)
        if (cfg_.tonal_anchor && past_warmup) {
            if (!has_tonal_ref_ && sigma_ratio <= cfg_.anchor_sigma) {
                tonal_ref_centroid_ = compute_spectral_centroid(out_buf_);
                tonal_ref_bands_ = compute_band_energy(out_buf_);
                has_tonal_ref_ = true;
            } else if (has_tonal_ref_) {
                const double eff_str = cfg_.tonal_strength * sigma_ratio;
                if (eff_str > 1e-6) {
                    const double curr_centroid = compute_spectral_centroid(out_buf_);
                    const auto curr_bands = compute_band_energy(out_buf_);

                    const double drift_norm = (curr_centroid - tonal_ref_centroid_) /
                                              (std::abs(tonal_ref_centroid_) + kEpsilon);
                    const double tilt = std::clamp(-drift_norm * eff_str, -1e-3, 1e-3);
                    const double center = static_cast<double>(n - 1) / 2.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        const double dist_w = (static_cast<double>(i) - center) / (center + kEpsilon);
                        out_buf_[i] = static_cast<float>(
                            out_buf_[i] + tilt * dist_w * std::abs(static_cast<double>(out_buf_[i])));
                    }

                    double ref_total = 0.0;
                    double curr_total = 0.0;
                    for (std::size_t b = 0; b < 4; ++b) {
                        ref_total += tonal_ref_bands_[b];
                        curr_total += curr_bands[b];
                    }
                    if (ref_total > kEpsilon && curr_total > kEpsilon) {
                        const std::size_t bsize = n / 4;
                        for (std::size_t b = 0; b < 4; ++b) {
                            const double ref_ratio = tonal_ref_bands_[b] / ref_total;
                            const double curr_ratio = curr_bands[b] / curr_total;
                            const double band_corr = std::clamp((ref_ratio - curr_ratio) * eff_str, -1e-3, 1e-3);
                            const std::size_t lo = b * bsize;
                            const std::size_t hi = (b == 3) ? (n - 1) : (lo + bsize - 1);
                            for (std::size_t i = lo; i <= hi && i < n; ++i) {
                                out_buf_[i] = static_cast<float>(
                                    out_buf_[i] + band_corr * std::abs(static_cast<double>(out_buf_[i])));
                            }
                        }
                    }
                }
            }
        }

        // 10. Look-back smoother
        if (cfg_.look_back_enabled && past_warmup && has_prev_) {
            const double lb_w = cfg_.look_back_lambda * std::pow(sigma_ratio, cfg_.look_back_snr_power);
            if (lb_w > 1e-6) {
                const double inv_lb = 1.0 - lb_w;
                for (std::size_t i = 0; i < n; ++i) {
                    out_buf_[i] = static_cast<float>(inv_lb * out_buf_[i] + lb_w * prev_out_buf_[i]);
                }
            }
        }

        // 11. RMS servo (downward-only descending ceiling)
        if (cfg_.rms_servo) {
            const double rms_target = cfg_.rms_target_min +
                                      std::pow(sigma_ratio, 0.6) * (cfg_.rms_target_max - cfg_.rms_target_min);
            const double cur_rms = compute_rms(out_buf_);
            if (cur_rms > rms_target) {
                const double servo_rms = cur_rms + cfg_.rms_servo_gain * (rms_target - cur_rms);
                const double scale = servo_rms / cur_rms;
                for (std::size_t i = 0; i < n; ++i) {
                    out_buf_[i] = static_cast<float>(out_buf_[i] * scale);
                }
            }
        }

        // 12. Safety clamp + NaN/Inf rollback
        if (!is_safe(out_buf_)) {
            if (is_safe(fallback_buf_)) {
                std::copy(fallback_buf_.begin(), fallback_buf_.end(), out_buf_.begin());
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    out_buf_[i] = std::isfinite(xt[i]) ? xt[i] : 0.0f;
                }
            }
        }
        const float clamp_lo = static_cast<float>(-cfg_.safety_clamp);
        const float clamp_hi = static_cast<float>(cfg_.safety_clamp);
        for (std::size_t i = 0; i < n; ++i) {
            out_buf_[i] = std::clamp(out_buf_[i], clamp_lo, clamp_hi);
        }

        // 13. State update
        if (past_warmup) {
            std::copy(out_buf_.begin(), out_buf_.end(), prev_out_buf_.begin());
            has_prev_ = true;
            if (cfg_.memory_buffer) {
                std::copy(out_buf_.begin(), out_buf_.end(), history_[hist_head_].begin());
                hist_head_ = (hist_head_ + 1) % 3;
                if (hist_count_ < 3) ++hist_count_;
            }
        }

        // 14. Write output
        std::copy(out_buf_.begin(), out_buf_.end(), xt.begin());
    }

private:
    Config cfg_{};
    std::size_t last_n_ = 0;
    bool has_sigma_max_ = false;
    double sigma_max_ = 1.0;
    bool has_prev_ = false;
    bool has_velocity_ = false;
    bool has_anchor_ = false;
    bool has_tonal_ref_ = false;
    double tonal_ref_centroid_ = 0.0;
    std::array<double, 4> tonal_ref_bands_{0.0, 0.0, 0.0, 0.0};
    double last_entropy_ = 7.5;
    std::size_t hist_head_ = 0;
    std::size_t hist_count_ = 0;
    std::vector<float> out_buf_;
    std::vector<float> fallback_buf_;
    std::vector<float> vel_old_buf_;
    std::vector<float> vel_raw_buf_;
    std::vector<float> anchor_buf_;
    std::vector<float> prev_out_buf_;
    std::array<std::vector<float>, 3> history_;
};

}  // namespace md::trajectory_anchor
