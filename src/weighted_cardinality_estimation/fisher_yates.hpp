#pragma once
#include <compact_vector.hpp>
#include <cstdint>
#include <random>
#include <variant>
#include "memory_flag.hpp"
#include "pcg_random.hpp"
#include "rng_engine_type.hpp"
#include "xoshiro.hpp"

class FisherYates {
public:
    // `salt` must be derived from the sketch's master seed (see
    // fisher_yates_salt in seeds.hpp): it re-randomizes each element's
    // position permutation across seeds while keeping the permutation
    // identical for repeated occurrences of the element within a sketch
    // and across sketches built with the same seed.
    explicit FisherYates(std::uint32_t sketch_size,
                         RngEngine engine = kDefaultRngEngine,
                         std::uint64_t salt = 1);
    void initialize(const std::string& elem);
    uint32_t get_fisher_yates_element(uint32_t index);
    [[nodiscard]] size_t memory_usage(uint64_t flags) const;
    [[nodiscard]] RngEngine engine_type() const { return engine_type_; }
private:
    std::variant<pcg64, std::mt19937_64, xoshiro128pp, xoshiro256pp> rng_engine_;
    RngEngine engine_type_;
    std::uint64_t salt_;
    compact::vector<uint32_t> permInit;
    compact::vector<uint32_t> permWork;
    // Undo log: swaps applied to permWork by the current element. Reverting
    // them (in reverse) restores the identity permutation without the O(m)
    // copy that a full reset costs. Elements that swap more than kUndoCap
    // slots (only the first few of a stream) fall back to the full copy.
    static constexpr std::size_t kUndoCap = 64;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> undo_;
    bool work_dirty_ = false;
};
