#include "fast_exp_sketch_custom_float.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
std::uint32_t all_ones_code(int exp_bits, int mant_bits) {
    return (1U << (exp_bits + mant_bits)) - 1U;  // max biased exp, max mantissa
}
}  // namespace

FastExpSketchCustomFloat::FastExpSketchCustomFloat(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    int exp_bits, int mant_bits,
    RngEngine engine
) : Sketch(sketch_size, master_seed),
    exp_bits_(exp_bits), mant_bits_(mant_bits),
    max_code_(all_ones_code(exp_bits, mant_bits)),
    max_value_(custom_float_max(exp_bits, mant_bits, QuantizationMode::ALL_NORMAL)),
    M_(static_cast<size_t>(exp_bits + mant_bits), sketch_size),
    fisher_yates(sketch_size, engine, fisher_yates_salt(master_seed))
{
    if (exp_bits < 1 || mant_bits < 0 || exp_bits + mant_bits > 31) {
        throw std::invalid_argument("Invalid custom float format");
    }
    std::fill(M_.begin(), M_.end(), max_code_);
}

FastExpSketchCustomFloat::FastExpSketchCustomFloat(
    std::size_t sketch_size,
    std::uint64_t master_seed,
    int exp_bits, int mant_bits,
    const std::vector<double>& registers,
    RngEngine engine
) : FastExpSketchCustomFloat(sketch_size, master_seed, exp_bits, mant_bits, engine)
{
    if (registers.size() != sketch_size) {
        throw std::invalid_argument("registers vector size mismatch");
    }
    max_code_ = 0U;
    for (std::size_t i = 0; i < size; ++i) {
        std::uint32_t c = encode(registers[i]);
        M_[i] = c;
        if (c > max_code_) { max_code_ = c; }
    }
    max_value_ = decode(max_code_);
}

void FastExpSketchCustomFloat::add(const std::string& elem, double weight) {
    validate_weight(weight);
    double S = 0;
    bool update_max = false;

    fisher_yates.initialize(elem);
    for (std::size_t k = 0; k < size; ++k) {
        std::uint64_t hashed = murmur64(elem, seeds_[k]);
        double U = to_unit_interval(hashed);
        double E = -std::log(U) / weight;

        S += E / static_cast<double>(size - k);
        if (S >= max_value_) { break; }

        std::uint32_t j = fisher_yates.get_fisher_yates_element(k);
        std::uint32_t code = encode(S);

        if (code < static_cast<std::uint32_t>(M_[j])) {
            if (static_cast<std::uint32_t>(M_[j]) == max_code_) { update_max = true; }
            M_[j] = code;
        }
    }

    if (update_max) {
        max_code_ = static_cast<std::uint32_t>(
            *std::max_element(M_.begin(), M_.end()));
        max_value_ = decode(max_code_);
    }
}

double FastExpSketchCustomFloat::estimate() const {
    double total = 0.0;
    for (std::size_t i = 0; i < size; ++i) {
        total += decode(static_cast<std::uint32_t>(M_[i]));
    }
    return (static_cast<double>(size) - 1.0) / total;
}

double FastExpSketchCustomFloat::jaccard_struct(const FastExpSketchCustomFloat& other) const {
    if (other.size != size) { return 0.0; }
    if (other.exp_bits_ != exp_bits_ || other.mant_bits_ != mant_bits_) {
        throw std::invalid_argument("Cannot compare sketches with different float formats.");
    }
    std::size_t equal = 0;
    for (std::size_t i = 0; i < size; ++i) {
        if (static_cast<std::uint32_t>(M_[i]) == static_cast<std::uint32_t>(other.M_[i])) {
            ++equal;
        }
    }
    return static_cast<double>(equal) / static_cast<double>(size);
}

std::vector<double> FastExpSketchCustomFloat::get_registers() const {
    std::vector<double> out(size);
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = decode(static_cast<std::uint32_t>(M_[i]));
    }
    return out;
}

void FastExpSketchCustomFloat::merge(const FastExpSketchCustomFloat& other) {
    if (other.size != size)
        throw std::invalid_argument("Cannot merge sketches of different sizes.");
    if (other.exp_bits_ != exp_bits_ || other.mant_bits_ != mant_bits_)
        throw std::invalid_argument("Cannot merge sketches with different float formats.");
    for (std::size_t i = 0; i < size; ++i) {
        M_[i] = std::min(static_cast<std::uint32_t>(M_[i]),
                         static_cast<std::uint32_t>(other.M_[i]));
    }
    max_code_ = static_cast<std::uint32_t>(*std::max_element(M_.begin(), M_.end()));
    max_value_ = decode(max_code_);
}

FastExpSketchCustomFloat FastExpSketchCustomFloat::clone_with(int exp_bits, int mant_bits) const {
    if (exp_bits > exp_bits_ || mant_bits > mant_bits_)
        throw std::invalid_argument("clone_with: new format must not exceed original precision");
    return FastExpSketchCustomFloat(size, get_master_seed(), exp_bits, mant_bits,
                                    get_registers());
}

size_t FastExpSketchCustomFloat::memory_usage(uint64_t flags) const {
    uint64_t f = resolve_flags(flags);
    size_t s = 0;
    if (f & MemoryFlag::REGISTERS) s += M_.bytes();
    if (f & MemoryFlag::ALL_WRITE_NO_REGISTERS)
        s += sizeof(size) + sizeof(exp_bits_) + sizeof(mant_bits_)
           + sizeof(max_code_) + sizeof(max_value_);
    s += fisher_yates.memory_usage(f);
    if (f & MemoryFlag::SEEDS) s += seeds_.bytes();
    return s;
}
