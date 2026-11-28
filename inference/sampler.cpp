#include "inference/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace movin::inference {

namespace {

constexpr std::size_t utf8_sequence_length(unsigned char lead) noexcept {
    if ((lead & 0x80U) == 0x00U) return 1;
    if ((lead & 0xE0U) == 0xC0U) return 2;
    if ((lead & 0xF0U) == 0xE0U) return 3;
    if ((lead & 0xF8U) == 0xF0U) return 4;
    return 0;  // Invalid leading byte or stray continuation byte
}

constexpr bool is_utf8_cont(unsigned char b) noexcept {
    return (b & 0xC0U) == 0x80U;
}

}  // namespace

std::uint32_t Sampler::argmax_token(std::span<const float> logits,
                                    std::uint32_t active_vocab_limit) noexcept {
    if (logits.empty()) return 0;
    const std::size_t limit =
        (active_vocab_limit > 0 && active_vocab_limit < logits.size())
            ? static_cast<std::size_t>(active_vocab_limit)
            : logits.size();

    std::uint32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found_finite = false;

    for (std::size_t i = 0; i < limit; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (!found_finite || v > best_val) {
            best_val = v;
            best_id = static_cast<std::uint32_t>(i);
            found_finite = true;
        }
    }
    return best_id;
}

std::uint32_t Sampler::sample_token(std::span<const float> logits,
                                    const SamplingParams& params,
                                    std::mt19937_64& rng,
                                    std::uint32_t active_vocab_limit) {
    if (logits.empty()) return 0;
    if (params.temperature <= 0.0) {
        return argmax_token(logits, active_vocab_limit);
    }

    const std::size_t limit =
        (active_vocab_limit > 0 && active_vocab_limit < logits.size())
            ? static_cast<std::size_t>(active_vocab_limit)
            : logits.size();

    struct Candidate {
        std::uint32_t id;
        double score;
    };

    std::vector<Candidate> candidates;
    candidates.reserve(limit);
    const double inv_temp = 1.0 / params.temperature;

    for (std::size_t i = 0; i < limit; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        candidates.push_back(Candidate{static_cast<std::uint32_t>(i),
                                       static_cast<double>(v) * inv_temp});
    }

    if (candidates.empty()) {
        return 0;
    }
    if (candidates.size() == 1) {
        return candidates[0].id;
    }

    const bool need_sort =
        (params.top_k > 0 && params.top_k < candidates.size()) ||
        (params.top_p > 0.0 && params.top_p < 1.0);

    if (need_sort) {
        if (params.top_k > 0 && params.top_k < candidates.size() &&
            !(params.top_p > 0.0 && params.top_p < 1.0)) {
            std::partial_sort(
                candidates.begin(),
                candidates.begin() + static_cast<std::ptrdiff_t>(params.top_k),
                candidates.end(),
                [](const Candidate& a, const Candidate& b) {
                    if (a.score != b.score) return a.score > b.score;
                    return a.id < b.id;
                });
            candidates.resize(params.top_k);
        } else {
            std::sort(candidates.begin(),
                      candidates.end(),
                      [](const Candidate& a, const Candidate& b) {
                          if (a.score != b.score) return a.score > b.score;
                          return a.id < b.id;
                      });
            if (params.top_k > 0 && params.top_k < candidates.size()) {
                candidates.resize(params.top_k);
            }
        }
    }

    double max_score = -std::numeric_limits<double>::infinity();
    for (const auto& c : candidates) {
        if (c.score > max_score) max_score = c.score;
    }

    double prob_sum = 0.0;
    for (auto& c : candidates) {
        c.score = std::exp(c.score - max_score);
        prob_sum += c.score;
    }

    if (!(prob_sum > 0.0) || !std::isfinite(prob_sum)) {
        return candidates.front().id;
    }
    for (auto& c : candidates) {
        c.score /= prob_sum;
    }

    if (params.top_p > 0.0 && params.top_p < 1.0 && candidates.size() > 1) {
        double cumulative = 0.0;
        std::size_t keep = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            cumulative += candidates[i].score;
            keep = i + 1;
            if (cumulative >= params.top_p) {
                break;
            }
        }
        candidates.resize(keep);

        double renorm = 0.0;
        for (const auto& c : candidates) renorm += c.score;
        if (renorm > 0.0) {
            for (auto& c : candidates) c.score /= renorm;
        }
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng);
    double acc = 0.0;
    for (const auto& c : candidates) {
        acc += c.score;
        if (u <= acc) {
            return c.id;
        }
    }
    return candidates.back().id;
}

void Utf8StreamBuffer::reset() noexcept {
    pending_.clear();
}

std::string Utf8StreamBuffer::push(std::string_view bytes) {
    if (!bytes.empty()) {
        pending_.append(bytes.data(), bytes.size());
    }

    std::size_t ready_len = 0;
    while (ready_len < pending_.size()) {
        const auto lead = static_cast<unsigned char>(pending_[ready_len]);
        const std::size_t expected = utf8_sequence_length(lead);
        if (expected == 0) {
            // Emit invalid lead/continuation byte immediately so stream cannot stall
            ++ready_len;
            continue;
        }
        if (ready_len + expected > pending_.size()) {
            // Incomplete sequence at tail: verify existing continuation bytes are valid
            bool all_cont = true;
            for (std::size_t k = 1; ready_len + k < pending_.size(); ++k) {
                if (!is_utf8_cont(static_cast<unsigned char>(pending_[ready_len + k]))) {
                    all_cont = false;
                    break;
                }
            }
            if (all_cont) {
                break;  // Wait for remaining continuation bytes
            }
            ++ready_len;  // Broken sequence: advance past invalid lead byte
            continue;
        }
        bool valid_seq = true;
        for (std::size_t k = 1; k < expected; ++k) {
            if (!is_utf8_cont(static_cast<unsigned char>(pending_[ready_len + k]))) {
                valid_seq = false;
                break;
            }
        }
        ready_len += valid_seq ? expected : 1;
    }

    if (ready_len == 0) {
        return {};
    }
    std::string out = pending_.substr(0, ready_len);
    pending_.erase(0, ready_len);
    return out;
}

std::string Utf8StreamBuffer::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

}  // namespace movin::inference
