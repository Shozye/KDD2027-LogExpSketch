#pragma once
// LogExpSketch — ONE sketch, many configurations (the paper's view).
//
// Registers live on a geometric grid in the logarithmic domain:
//     value(a) = exp(-(a - phase) * L),        L = ln(grid ratio) > 0
// where `a` is the absolute integer grid index (larger a = smaller value,
// i.e. the R-orientation of the paper). A register keeps the MAXIMUM index
// seen, which tracks the minimum exponential value, exactly as in ExpSketch.
//
// Two grid parametrizations share this single implementation:
//   * ratio grid  (Sections 3-4):  L = ln k,  phase = 0
//       - unshifted window [r_min, r_max] = [-(2^{b-1})+1, 2^{b-1}-1]
//       - floor quantization reproduces QSketch registers at k = 2
//   * range grid (low-level):      L = 2 ln(v_max)/cap,  phase = cap/2
//       - indices span [0, cap], cap = 2^b - 1
// The quantizer is always the floor of the log (the paper's R = floor(-log X)):
// a register stores the grid point just above the variate.
//
// Storage is always an unsigned b-bit relative value rel = a - base:
//   * unshifted: base is the fixed window bottom,
//   * shifted:   base is the dynamic offset; the minimum register is kept
//     at rel = 0 (shift-on-overflow + renormalization), so the early-exit
//     threshold is simply value(base).

#include "compact_vector.hpp"
#include "fisher_yates.hpp"
#include "rng_engine_type.hpp"
#include "sketch.hpp"
#include <cstdint>
#include <string>
#include <vector>

class LogExpSketch : public Sketch, public MergeableMixin, public JaccardMixin,
                     public NewtonMixin {
public:
    static constexpr double newton_max_error = 1e-6;
    static constexpr int newton_max_iterations = 100;

    // ── factories ────────────────────────────────────────────────────────────
    // Ratio grid: LogExpSketch(k[, shift]) of the paper.
    static LogExpSketch with_ratio(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        std::uint8_t amount_bits,
        double k,
        bool shifted,
        RngEngine engine = kDefaultRngEngine
    );
    // Range grid: low-level form of the paper's LogExpSketch(delta, shift);
    // v_max = sqrt(m*(m-1)/delta) recovers the paper's configuration.
    static LogExpSketch with_range(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        std::uint8_t amount_bits,
        double v_max,
        bool shifted,
        RngEngine engine = kDefaultRngEngine
    );
    // Raw-state constructor (deserialization / pickle).
    LogExpSketch(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        std::uint8_t amount_bits,
        double log_ratio,
        double phase,
        bool shifted,
        std::int32_t base,
        const std::vector<int>& relative_registers,
        RngEngine engine = kDefaultRngEngine
    );

    void add(const std::string& elem, double weight = 1.0) override;

    // estimate(): the paper's closed-form direct estimator (with k = the
    // grid ratio); Newton MLE remains available via estimate_newton_*.
    [[nodiscard]] double estimate() const override;
    [[nodiscard]] double estimate_direct() const;
    [[nodiscard]] double estimate_newton_cold() const;
    [[nodiscard]] double estimate_newton_warm() const;
    [[nodiscard]] int estimate_newton_cold_iterations() const;
    [[nodiscard]] int estimate_newton_warm_iterations() const;

    [[nodiscard]] double jaccard_struct(const LogExpSketch& other) const;
    // Fraction of positions where this sketch holds the strictly larger
    // absolute index: the win statistic of the paper's set-operations
    // section.
    [[nodiscard]] double win_fraction(const LogExpSketch& other) const;
    // Exclusive share alpha = |this \ other|_w / |union|_w, obtained by the
    // exact closed-form inversion of the win statistic.
    [[nodiscard]] double share_exclusive(const LogExpSketch& other) const;
    // Weighted cardinality of the difference |this \ other|_w
    // (win-statistic route: share_exclusive times the union estimate).
    [[nodiscard]] double estimate_difference(const LogExpSketch& other) const;
    // Weighted Jaccard with the tie-bias correction: J = 1 - alpha - beta,
    // shares from the exact win-statistic inversion, clipped at zero
    // (the paper's Section "Bias Correction for Two Sets").
    [[nodiscard]] double jaccard_corrected(const LogExpSketch& other) const;
    // Weighted cardinality of the union, without mutating either sketch.
    [[nodiscard]] double estimate_union(const LogExpSketch& other) const;
    void merge(const LogExpSketch& other);

    // ── accessors ────────────────────────────────────────────────────────────
    [[nodiscard]] std::uint8_t get_amount_bits() const { return amount_bits_; }
    [[nodiscard]] double get_log_ratio() const { return L_; }
    [[nodiscard]] double get_ratio() const;
    [[nodiscard]] double get_phase() const { return phase_; }
    [[nodiscard]] bool is_shifted() const { return shifted_; }
    [[nodiscard]] int get_base() const { return base_; }
    // Relative (stored) register values; absolute index = rel + base.
    [[nodiscard]] std::vector<int> get_registers() const;

    [[nodiscard]] size_t memory_usage(uint64_t flags) const override;

private:
    LogExpSketch(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        std::uint8_t amount_bits,
        double log_ratio,
        double phase,
        bool shifted,
        std::int32_t base,
        double threshold,
        RngEngine engine
    );

    [[nodiscard]] double value_of(int abs_index) const;
    [[nodiscard]] int quantize(double S) const;
    [[nodiscard]] double sum_values() const;
    void refresh_after_bulk_write();  // recompute num_zeros_/threshold_, normalize
    void renormalize_min_to_zero();   // shifted only
    void recompute_threshold_unshifted();

    double initial_value() const;
    double ffunc_divided_by_dffunc(double w) const;
    std::pair<double, int> newton_with_iterations(double c0) const;

    std::uint8_t amount_bits_;
    double L_;             // ln(grid ratio)
    double phase_;         // grid anchor: 0 (ratio grid) or cap/2 (range grid)
    bool shifted_;
    std::int32_t cap_;     // largest value the b-bit storage can hold (2^b - 1)
    std::int32_t top_;     // largest ADMITTED relative value: cap_ (range grid,
                           // shifted) or cap_ - 1 (unshifted ratio grid, whose
                           // window [r_min, r_max] has 2^b - 1 states)
    std::int32_t base_;    // window bottom (unshifted) / dynamic offset (shifted)
    std::int32_t num_zeros_;   // registers at rel == 0 (shifted bookkeeping)
    std::int32_t count_at_min_; // registers at rel == min_rel_ (unshifted)
    std::int32_t min_rel_;     // minimum stored value (unshifted bookkeeping)
    double threshold_;         // early-exit: S >= threshold_ cannot update anything
    compact::vector<unsigned> M_;
    FisherYates fisher_yates;
};
