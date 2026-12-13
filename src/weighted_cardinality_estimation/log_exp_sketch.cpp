#include "log_exp_sketch.hpp"
#include "hash_util.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
// Initial base for shifted sketches: low enough that value_of(base) is the
// largest finite value the grid can produce (~e^709, just under DBL_MAX), so
// the initial threshold accepts every representable variate on ANY grid.
// For the k = 2 ratio grid this evaluates to -1022, matching the float64
// exponent floor used by the reference shifted implementation.
std::int32_t shifted_initial_base(double phase, double L) {
    return static_cast<std::int32_t>(std::ceil(phase - 709.0 / L));
}

// Early-exit bound. A variate S with quantize(S) <= (current minimum stored
// index) cannot improve any register, so the loop may stop at the LOWER edge
// of the minimum cell, value_of(min_index + 1) -- one full grid step earlier
// than the minimum's own value. The 4-ulp margin keeps borderline variates
// (log/exp round-trip error) inside the loop, where they fall through as
// no-ops: register states are bit-identical to the untightened exit.
constexpr double kExitMargin = 1.0 + 1e-15;
}  // namespace

// ── construction ─────────────────────────────────────────────────────────────

LogExpSketch::LogExpSketch(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    std::uint8_t amount_bits,
    double log_ratio,
    double phase,
    bool shifted,
    std::int32_t base,
    double threshold,
    RngEngine engine
) : Sketch(sketch_size, master_seed),
    amount_bits_(amount_bits),
    L_(log_ratio),
    phase_(phase),
    shifted_(shifted),
    cap_((1 << amount_bits) - 1),
    top_(shifted ? ((1 << amount_bits) - 1)
                 : (phase == 0.0 ? (1 << amount_bits) - 2
                                 : (1 << amount_bits) - 1)),
    base_(base),
    num_zeros_(static_cast<int>(sketch_size)),
    count_at_min_(static_cast<int>(sketch_size)),
    min_rel_(0),
    threshold_(threshold),
    M_(amount_bits, sketch_size),
    fisher_yates(sketch_size, engine, fisher_yates_salt(master_seed))
{
    if (amount_bits < 2) { throw std::invalid_argument("amount_bits must be >= 2."); }
    if (!(L_ > 0.0)) { throw std::invalid_argument("grid ratio must be > 1."); }
    std::fill(M_.begin(), M_.end(), 0U);
}

LogExpSketch LogExpSketch::with_ratio(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    std::uint8_t amount_bits,
    double k,
    bool shifted,
    RngEngine engine
) {
    if (!(k > 1.0)) { throw std::invalid_argument("k must be > 1."); }
    const double L = std::log(k);
    // Unshifted: signed window [r_min, r_max]; stored rel = a - r_min.
    const std::int32_t r_min = -(1 << (amount_bits - 1)) + 1;
    const std::int32_t base =
        shifted ? shifted_initial_base(0.0, L) : r_min;
    // Threshold = value(base): for the fresh unshifted sketch every register
    // sits at the window bottom, so this is exact; for shifted it is the
    // accept-everything sentinel (~e^709).
    const double threshold =
        std::exp(-(static_cast<double>(base) + 1.0) * L) * kExitMargin;
    return LogExpSketch(sketch_size, master_seed, amount_bits,
                        L, /*phase=*/0.0, shifted, base, threshold, engine);
}

LogExpSketch LogExpSketch::with_range(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    std::uint8_t amount_bits,
    double v_max,
    bool shifted,
    RngEngine engine
) {
    if (!(v_max > 1.0)) { throw std::invalid_argument("v_max must be > 1."); }
    const std::int32_t cap = (1 << amount_bits) - 1;
    const double L = 2.0 * std::log(v_max) / static_cast<double>(cap);
    const double phase = static_cast<double>(cap) / 2.0;
    const std::int32_t base = shifted ? shifted_initial_base(phase, L) : 0;
    const double threshold =
        std::exp(-(static_cast<double>(base) + 1.0 - phase) * L) * kExitMargin;
    return LogExpSketch(sketch_size, master_seed, amount_bits,
                        L, phase, shifted, base, threshold, engine);
}

LogExpSketch::LogExpSketch(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    std::uint8_t amount_bits,
    double log_ratio,
    double phase,
    bool shifted,
    std::int32_t base,
    const std::vector<int>& relative_registers,
    RngEngine engine
) : LogExpSketch(sketch_size, master_seed, amount_bits, log_ratio, phase,
                 shifted, base, /*threshold=*/0.0, engine)
{
    if (relative_registers.size() != sketch_size) {
        throw std::invalid_argument("registers vector size mismatch");
    }
    for (std::size_t i = 0; i < size; ++i) {
        if (relative_registers[i] < 0 || relative_registers[i] > top_) {
            throw std::invalid_argument("register value out of range");
        }
        M_[i] = static_cast<unsigned>(relative_registers[i]);
    }
    refresh_after_bulk_write();
}

// ── grid helpers ─────────────────────────────────────────────────────────────

double LogExpSketch::value_of(int abs_index) const {
    return std::exp(-(static_cast<double>(abs_index) - phase_) * L_);
}

int LogExpSketch::quantize(double S) const {
    // The paper's R = floor(-log X), on either grid: the register stores the
    // grid point just above the variate.
    return static_cast<int>(std::floor(-std::log(S) / L_ + phase_));
}

double LogExpSketch::get_ratio() const { return std::exp(L_); }

// ── bookkeeping ──────────────────────────────────────────────────────────────

void LogExpSketch::recompute_threshold_unshifted() {
    int mn = static_cast<int>(M_[0]);
    int cnt = 1;
    for (std::size_t i = 1; i < size; ++i) {
        const int v = static_cast<int>(M_[i]);
        if (v < mn) { mn = v; cnt = 1; }
        else if (v == mn) { ++cnt; }
    }
    min_rel_ = mn;
    count_at_min_ = cnt;
    threshold_ = value_of(min_rel_ + base_ + 1) * kExitMargin;
}

void LogExpSketch::renormalize_min_to_zero() {
    int min_val = static_cast<int>(M_[0]);
    for (std::size_t i = 1; i < size; ++i) {
        const int v = static_cast<int>(M_[i]);
        if (v < min_val) { min_val = v; }
    }
    num_zeros_ = 0;
    if (min_val > 0) {
        base_ += min_val;
        for (std::size_t i = 0; i < size; ++i) {
            const int v = static_cast<int>(M_[i]) - min_val;
            M_[i] = v;
            if (v == 0) { ++num_zeros_; }
        }
    } else {
        for (std::size_t i = 0; i < size; ++i) {
            if (static_cast<int>(M_[i]) == 0) { ++num_zeros_; }
        }
    }
    threshold_ = value_of(base_ + 1) * kExitMargin;
}

void LogExpSketch::refresh_after_bulk_write() {
    if (shifted_) {
        renormalize_min_to_zero();
    } else {
        recompute_threshold_unshifted();
    }
}

// ── update ───────────────────────────────────────────────────────────────────

void LogExpSketch::add(const std::string& elem, double weight) {
    validate_weight(weight);
    double S = 0;
    bool touched_min = false;

    fisher_yates.initialize(elem);
    for (std::size_t k = 0; k < size; ++k) {
        std::uint64_t hashed = murmur64(elem, seeds_[k]);
        double u = to_unit_interval(hashed);
        double e = -std::log(u) / weight;
        S += e / static_cast<double>(size - k);

        // No register can be improved by this S (or any later, larger one).
        if (S >= threshold_) { break; }

        auto j = fisher_yates.get_fisher_yates_element(k);
        int rel = quantize(S) - base_;

        if (shifted_) {
            // Variates in the last ~0.3 decades below DBL_MAX can land just
            // under the initial window bottom; clamp them to it.
            if (rel < 0) { rel = 0; }
            // Shift-on-overflow: make room at the top, dropping the bottom.
            if (rel > top_) {
                int delta = rel - top_;
                base_ += delta;
                threshold_ = value_of(base_ + 1) * kExitMargin;
                num_zeros_ = 0;
                for (std::size_t i = 0; i < size; ++i) {
                    int v = static_cast<int>(M_[i]) - delta;
                    M_[i] = (v > 0) ? v : 0;
                    if (M_[i] == 0U) { ++num_zeros_; }
                }
                rel = top_;
            }
        } else {
            if (rel > top_) { rel = top_; }
            // rel < 0 cannot beat any register (all rel >= 0); leave as is.
        }

        const int mj = static_cast<int>(M_[j]);
        if (rel > mj) {
            if (shifted_) {
                if (mj == 0) {
                    if (--num_zeros_ == 0) { touched_min = true; }
                }
            } else if (mj == min_rel_) {
                if (--count_at_min_ == 0) { touched_min = true; }
            }
            M_[j] = static_cast<unsigned>(rel);
        }
    }

    if (touched_min) {
        if (shifted_) { renormalize_min_to_zero(); }
        else { recompute_threshold_unshifted(); }
    }
}

// ── estimation ───────────────────────────────────────────────────────────────

double LogExpSketch::sum_values() const {
    double total = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        total += value_of(static_cast<int>(M_[i]) + base_);
    }
    return total;
}

double LogExpSketch::estimate_direct() const {
    // (k-1) m / (ln k * sum): the paper's direct estimator (k = the grid ratio).
    const double m = static_cast<double>(size);
    const double k = std::exp(L_);
    return (k - 1.0) * m / (L_ * sum_values());
}

double LogExpSketch::initial_value() const {
    return (static_cast<double>(size) - 1.0) / sum_values();
}

double LogExpSketch::ffunc_divided_by_dffunc(double w) const {
    double ffunc = 0;
    double dffunc = 0;
    const double k = std::exp(L_);
    for (std::size_t i = 0; i < size; ++i) {
        double c = value_of(static_cast<int>(M_[i]) + base_);
        double a = std::exp(-w * c);
        double b = std::exp(-w * c / k);
        double diff = b - a;
        ffunc += (c * a - (c / k) * b) / diff;
        dffunc += -(c - c / k) * (c - c / k) * a * b / (diff * diff);
    }
    return ffunc / dffunc;
}

std::pair<double, int> LogExpSketch::newton_with_iterations(double c0) const {
    double c1 = c0 - ffunc_divided_by_dffunc(c0);
    int it = 0;
    while (std::abs(c1 - c0) / std::abs(c1) > newton_max_error) {
        c0 = c1;
        c1 = c0 - ffunc_divided_by_dffunc(c0);
        if (++it > newton_max_iterations) {
            throw std::runtime_error("Newton-Raphson did not converge within max iterations");
        }
    }
    return {c1, it};
}

double LogExpSketch::estimate() const {
    // The paper's default: the closed-form direct estimator.
    return estimate_direct();
}

double LogExpSketch::estimate_newton_cold() const {
    return newton_with_iterations(value_of(-(min_rel_ + base_)) /* k^{min abs} */).first;
}

double LogExpSketch::estimate_newton_warm() const {
    return newton_with_iterations(estimate_direct()).first;
}

int LogExpSketch::estimate_newton_cold_iterations() const {
    return newton_with_iterations(value_of(-(min_rel_ + base_))).second;
}

int LogExpSketch::estimate_newton_warm_iterations() const {
    return newton_with_iterations(estimate_direct()).second;
}

// ── set operations ───────────────────────────────────────────────────────────

double LogExpSketch::jaccard_struct(const LogExpSketch& other) const {
    if (other.size != size) { return 0.0; }
    if (other.L_ != L_ || other.phase_ != phase_) {
        throw std::invalid_argument("Cannot compare sketches with different grids.");
    }
    std::size_t equal = 0;
    for (std::size_t i = 0; i < size; ++i) {
        int abs_this = static_cast<int>(M_[i]) + base_;
        int abs_other = static_cast<int>(other.M_[i]) + other.base_;
        if (abs_this == abs_other) { ++equal; }
    }
    return static_cast<double>(equal) / static_cast<double>(size);
}

double LogExpSketch::estimate_union(const LogExpSketch& other) const {
    if (other.size != size) { return 0.0; }
    // Union register = pointwise minimum of the reconstructed register values;
    // the direct-estimator constant (k = the grid ratio) applies as
    // in estimate_direct().
    double sum = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        double va = value_of(static_cast<int>(M_[i]) + base_);
        double vb = value_of(static_cast<int>(other.M_[i]) + other.base_);
        sum += std::min(va, vb);
    }
    const double k = std::exp(L_);
    return (k - 1.0) * static_cast<double>(size) / (L_ * sum);
}

double LogExpSketch::win_fraction(const LogExpSketch& other) const {
    if (other.size != size) { return 0.0; }
    if (other.L_ != L_ || other.phase_ != phase_) {
        throw std::invalid_argument("Cannot compare sketches with different grids.");
    }
    std::size_t wins = 0;
    for (std::size_t i = 0; i < size; ++i) {
        int abs_this = static_cast<int>(M_[i]) + base_;
        int abs_other = static_cast<int>(other.M_[i]) + other.base_;
        if (abs_this > abs_other) { ++wins; }
    }
    return static_cast<double>(wins) / static_cast<double>(size);
}

double LogExpSketch::share_exclusive(const LogExpSketch& other) const {
    // Exact inversion of the win expectation: alpha = (k - k^(1-W)) / (k - 1),
    // evaluated in the cancellation-free form
    //   alpha = k^(1-W) * expm1(W ln k) / expm1(ln k)
    // (the paper's c_k). Increasing from 0 to 1 as W runs over [0, 1], so the
    // result is always a valid share, at any grid ratio.
    const double w = win_fraction(other);
    return std::exp((1.0 - w) * L_) * std::expm1(w * L_) / std::expm1(L_);
}

double LogExpSketch::estimate_difference(const LogExpSketch& other) const {
    return share_exclusive(other) * estimate_union(other);
}

double LogExpSketch::jaccard_corrected(const LogExpSketch& other) const {
    // The paper's corrected Jaccard: J = 1 - alpha - beta with both shares
    // taken from the exact win-statistic inversion, clipped at zero (the
    // shares are each in [0, 1], but their sum can exceed 1 by noise).
    const double alpha = share_exclusive(other);
    const double beta  = other.share_exclusive(*this);
    return std::max(0.0, 1.0 - alpha - beta);
}

void LogExpSketch::merge(const LogExpSketch& other) {
    if (other.size != size) {
        throw std::invalid_argument("Cannot merge sketches of different sizes.");
    }
    if (other.L_ != L_ || other.phase_ != phase_ ||
        other.shifted_ != shifted_) {
        throw std::invalid_argument("Cannot merge sketches with different configurations.");
    }
    if (shifted_) {
        int max_abs = std::numeric_limits<int>::min();
        for (std::size_t i = 0; i < size; ++i) {
            int abs_this = static_cast<int>(M_[i]) + base_;
            int abs_other = static_cast<int>(other.M_[i]) + other.base_;
            max_abs = std::max(max_abs, std::max(abs_this, abs_other));
        }
        int new_base = max_abs - top_;
        for (std::size_t i = 0; i < size; ++i) {
            int abs_this = static_cast<int>(M_[i]) + base_;
            int abs_other = static_cast<int>(other.M_[i]) + other.base_;
            int rel = std::max(abs_this, abs_other) - new_base;
            M_[i] = static_cast<unsigned>((rel > 0) ? rel : 0);
        }
        base_ = new_base;
        renormalize_min_to_zero();
    } else {
        if (other.base_ != base_) {
            throw std::invalid_argument("Cannot merge sketches with different windows.");
        }
        for (std::size_t i = 0; i < size; ++i) {
            M_[i] = std::max(static_cast<unsigned>(M_[i]),
                             static_cast<unsigned>(other.M_[i]));
        }
        recompute_threshold_unshifted();
    }
}

// ── accessors / memory ───────────────────────────────────────────────────────

std::vector<int> LogExpSketch::get_registers() const {
    return std::vector<int>(M_.begin(), M_.end());
}

size_t LogExpSketch::memory_usage(uint64_t flags) const {
    uint64_t f = resolve_flags(flags);
    size_t s = 0;
    if (f & MemoryFlag::REGISTERS) s += M_.bytes();
    if (f & MemoryFlag::ALL_WRITE_NO_REGISTERS) {
        s += sizeof(size) + sizeof(amount_bits_) + sizeof(L_) + sizeof(phase_)
           + sizeof(shifted_) + sizeof(cap_) + sizeof(top_) + sizeof(base_)
           + sizeof(num_zeros_) + sizeof(min_rel_) + sizeof(threshold_);
    }
    s += fisher_yates.memory_usage(f);
    if (f & MemoryFlag::SEEDS) s += seeds_.bytes();
    return s;
}
