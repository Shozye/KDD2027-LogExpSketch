#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <string>
#include <cstdint>
#include "compact_vector.hpp"
#include "fisher_yates.hpp"
#include "hash_util.hpp"
#include "quantize_custom_float.hpp"
#include "rng_engine_type.hpp"
#include "sketch.hpp"

// FastExpSketch with custom (exp_bits, mant_bits) floating-point registers.
// Registers are PHYSICALLY PACKED: each occupies exp_bits + mant_bits bits of
// a compact vector (ALL_NORMAL encoding, no sign / NaN / infinity /
// subnormals). The code is monotone in the value, so the min-update rule,
// Jaccard equality and merge all operate on integer codes; values are decoded
// only for estimation. memory_usage therefore reports the true footprint of
// the reduced-precision registers.
class FastExpSketchCustomFloat : public Sketch, public MergeableMixin, public JaccardMixin {
public:
    FastExpSketchCustomFloat(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        int exp_bits, int mant_bits,
        RngEngine engine = kDefaultRngEngine
    );
    FastExpSketchCustomFloat(
        std::size_t sketch_size,
        std::uint64_t master_seed,
        int exp_bits, int mant_bits,
        const std::vector<double>& registers,
        RngEngine engine = kDefaultRngEngine
    );

    void add(const std::string& elem, double weight = 1.0) override;
    [[nodiscard]] double estimate() const override;
    [[nodiscard]] double jaccard_struct(const FastExpSketchCustomFloat& other) const;
    void merge(const FastExpSketchCustomFloat& other);

    [[nodiscard]] std::vector<double> get_registers() const;
    [[nodiscard]] FastExpSketchCustomFloat clone_with(int exp_bits, int mant_bits) const;

    [[nodiscard]] int get_exp_bits() const { return exp_bits_; }
    [[nodiscard]] int get_mant_bits() const { return mant_bits_; }

    [[nodiscard]] size_t memory_usage(uint64_t flags) const override;

private:
    [[nodiscard]] double decode(std::uint32_t code) const {
        return decode_all_normal(code, exp_bits_, mant_bits_);
    }
    [[nodiscard]] std::uint32_t encode(double value) const {
        return encode_all_normal(value, exp_bits_, mant_bits_);
    }

    int exp_bits_;
    int mant_bits_;
    std::uint32_t max_code_;   // sentinel/all-ones initially; tracked lazily
    double max_value_;         // decode(max_code_): early-exit threshold
    compact::vector<unsigned> M_;
    FisherYates fisher_yates;
};
