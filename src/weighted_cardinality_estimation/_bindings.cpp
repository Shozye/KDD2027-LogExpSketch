#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "memory_flag.hpp"
#include "exp_sketch.hpp"
#include "fast_exp_sketch.hpp"
#include "fast_exp_sketch_t.hpp"
#include "q_sketch.hpp"
#include "fast_exp_sketch_custom_float.hpp"
#include "log_exp_sketch.hpp"
#include "weighted_hyper_log_log.hpp"
#include "rng_engine_type.hpp"

namespace py = pybind11;

// ─── Method binders ──────────────────────────────────────────────────────────

// Weighted sketches: add(x, weight) + add_many(elems, weights) overloads, plus get_registers
template <typename PyClass>
PyClass& bind_sketch_base(PyClass& cls) {
    using Cls = typename PyClass::type;
    return cls
        // Hot methods bound directly on the concrete class: dispatching through
        // the CardinalitySketch base costs ~7-10us per call in pybind's
        // multiple-inheritance cast walk, dwarfing the actual estimator.
        .def("estimate", &Cls::estimate)
        .def("memory_usage", &Cls::memory_usage, py::arg("flags"))
        .def("add",      static_cast<void (Cls::*)(const std::string&, double)>(&Cls::add),
             py::arg("x"), py::arg("weight"))
        .def("add",      static_cast<void (Sketch::*)(const std::string&)>(&Sketch::add),
             py::arg("x"))
        .def("add_many", static_cast<void (Cls::*)(const std::vector<std::string>&, const std::vector<double>&)>(&Cls::add_many),
             py::arg("elems"), py::arg("weights"))
        .def("add_many", static_cast<void (Sketch::*)(const std::vector<std::string>&)>(&Sketch::add_many),
             py::arg("elems"))
        .def("get_registers", &Cls::get_registers);
}

// ─── Pickle helpers ──────────────────────────────────────────────────────────

// Shape: (m, master_seed, registers)
template <typename Cls, typename RegT, typename... Bases>
void bind_pickle_regs(py::class_<Cls, Bases...>& cls) {
    cls.def(py::pickle(
        [](const Cls& p) {
            return py::make_tuple(p.get_sketch_size(), p.get_master_seed(), p.get_registers());
        },
        [](const py::tuple& t) {
            if (t.size() != 3) throw std::runtime_error("Invalid pickle state!");
            return Cls(t[0].cast<std::size_t>(),
                       t[1].cast<std::uint64_t>(),
                       t[2].cast<std::vector<RegT>>());
        }
    ));
}

// Shape: (m, master_seed, amount_bits, registers)
template <typename Cls>
void bind_pickle_q(py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin>& cls) {
    cls.def(py::pickle(
        [](const Cls& p) {
            return py::make_tuple(p.get_sketch_size(), p.get_master_seed(),
                                  p.get_amount_bits(), p.get_registers());
        },
        [](const py::tuple& t) {
            if (t.size() != 4) throw std::runtime_error("Invalid pickle state!");
            return Cls(t[0].cast<std::size_t>(),
                       t[1].cast<std::uint64_t>(),
                       t[2].cast<std::uint8_t>(),
                       t[3].cast<std::vector<int>>());
        }
    ));
}

// ─── Family binders ──────────────────────────────────────────────────────────

// ExpSketch family: (m, seed) ctor, Jaccard + merge + regs pickle
template <typename Cls, typename RegT>
void bind_jaccard_sketch(py::module_& m, const char* name) {
    auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin, JaccardMixin>(m, name)
        .def(py::init<std::size_t, std::uint64_t>(), py::arg("m"), py::arg("seed"));
    bind_sketch_base(cls)
        .def("jaccard_struct", &Cls::jaccard_struct)
        .def("merge", &Cls::merge, py::arg("other"));
    bind_pickle_regs<Cls, RegT>(cls);
}

// Mergeable-only sketches: (m, seed) ctor, merge, regs pickle
template <typename Cls, typename RegT>
void bind_mergeable_sketch(py::module_& m, const char* name) {
    auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin>(m, name)
        .def(py::init<std::size_t, std::uint64_t>(), py::arg("m"), py::arg("seed"));
    bind_sketch_base(cls)
        .def("merge", &Cls::merge, py::arg("other"));
    bind_pickle_regs<Cls, RegT>(cls);
}

// ─── Module definition ───────────────────────────────────────────────────────

PYBIND11_MODULE(_core, m) {

    // ── Base marker classes ──────────────────────────────────────────────────
    py::class_<CardinalitySketch>(m, "CardinalitySketch")
        .def("add",      [](CardinalitySketch& self, const std::string& x) {
            static_cast<SketchBase&>(self).add(x);
        }, py::arg("x"))
        .def("add_many", [](CardinalitySketch& self, const std::vector<std::string>& elems) {
            static_cast<SketchBase&>(self).add_many(elems);
        }, py::arg("elems"))
        .def("estimate",              [](const CardinalitySketch& self) { return static_cast<const SketchBase&>(self).estimate(); })
        .def("memory_usage", [](const CardinalitySketch& self, uint64_t flags) {
            return static_cast<const SketchBase&>(self).memory_usage(flags);
        }, py::arg("flags"));
    py::class_<WeightedMixin>(m, "WeightedMixin");
    py::class_<MergeableMixin>(m, "MergeableMixin");
    py::class_<JaccardMixin>(m, "JaccardMixin");
    py::class_<NewtonMixin>(m, "NewtonMixin");

    auto mf = m.def_submodule("MemoryFlag");
    mf.attr("NOTHING")                    = MemoryFlag::NOTHING;
    mf.attr("REGISTERS")                  = MemoryFlag::REGISTERS;
    mf.attr("ALL_WRITE_NO_REGISTERS")     = MemoryFlag::ALL_WRITE_NO_REGISTERS;
    mf.attr("FISHER_YATES_PERM_INIT")     = MemoryFlag::FISHER_YATES_PERM_INIT;
    mf.attr("FISHER_YATES_NON_PERM_INIT") = MemoryFlag::FISHER_YATES_NON_PERM_INIT;
    mf.attr("SEEDS")                      = MemoryFlag::SEEDS;
    mf.attr("TOTAL")                      = MemoryFlag::TOTAL;
    mf.attr("ALL_WRITE")                  = MemoryFlag::ALL_WRITE;
    mf.attr("FISHER_YATES")               = MemoryFlag::FISHER_YATES;

    // ── RngEngine enum ───────────────────────────────────────────────────────
    py::enum_<RngEngine>(m, "RngEngine")
        .value("PCG64",        RngEngine::PCG64)
        .value("MT19937",      RngEngine::MT19937)
        .value("XOSHIRO128PP", RngEngine::XOSHIRO128PP)
        .value("XOSHIRO256PP", RngEngine::XOSHIRO256PP);

    // ── ExpSketch family ─────────────────────────────────────────────────────
    bind_jaccard_sketch<ExpSketchT<double>, double>(m, "ExpSketch");
    {
        using Cls = FastExpSketchT<float>;
        auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin, JaccardMixin>(m, "FastExpSketchFloat32")
            .def(py::init<std::size_t, std::uint64_t, RngEngine>(),
                 py::arg("m"), py::arg("seed"), py::arg("rng_engine") = kDefaultRngEngine);
        bind_sketch_base(cls)
            .def("jaccard_struct", &Cls::jaccard_struct)
            .def("merge", &Cls::merge, py::arg("other"));
        bind_pickle_regs<Cls, float>(cls);
    }
    {
        using Cls = FastExpSketchT<double>;
        auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin, JaccardMixin>(m, "FastExpSketch")
            .def(py::init<std::size_t, std::uint64_t, RngEngine>(),
                 py::arg("m"), py::arg("seed"), py::arg("rng_engine") = kDefaultRngEngine);
        bind_sketch_base(cls)
            .def("jaccard_struct", &Cls::jaccard_struct)
            .def("merge", &Cls::merge, py::arg("other"));
        bind_pickle_regs<Cls, double>(cls);
    }
    bind_mergeable_sketch<WeightedHyperLogLog, double>(m, "WeightedHyperLogLog");

    // ── QSketch family ───────────────────────────────────────────────────────
    {
        using Cls = QSketch;
        auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin>(m, "QSketch")
            .def(py::init<std::size_t, std::uint64_t, std::uint8_t, RngEngine>(),
                 py::arg("m"), py::arg("seed"), py::arg("amount_bits"), py::arg("rng_engine") = kDefaultRngEngine);
        bind_sketch_base(cls)
            .def("estimate_with_diagnostics", &Cls::estimate_with_diagnostics)
            .def("merge", &Cls::merge, py::arg("other"));
        bind_pickle_q(cls);
    }

    // ── QuantizationMode enum ────────────────────────────────────────────────
    py::enum_<QuantizationMode>(m, "QuantizationMode")
        .value("ALL_NORMAL",      QuantizationMode::ALL_NORMAL)
        .value("WITH_SUBNORMALS", QuantizationMode::WITH_SUBNORMALS)
        .value("LINEAR",          QuantizationMode::LINEAR)
        .value("LOGARITHMIC",     QuantizationMode::LOGARITHMIC);


    // ── FastExpSketchCustomFloat ─────────────────────────────────────────────
    {
        using Cls = FastExpSketchCustomFloat;
        auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin, MergeableMixin, JaccardMixin>(m, "FastExpSketchCustomFloat")
            .def(py::init<std::size_t, std::uint64_t, int, int, RngEngine>(),
                 py::arg("m"), py::arg("seed"),
                 py::arg("exp_bits"), py::arg("mant_bits"),
                 py::arg("rng_engine") = kDefaultRngEngine);
        bind_sketch_base(cls)
            .def("jaccard_struct", &Cls::jaccard_struct)
            .def("merge",      &Cls::merge, py::arg("other"))
            .def("clone_with", &Cls::clone_with, py::arg("exp_bits"), py::arg("mant_bits"))
            .def_property_readonly("exp_bits",  &Cls::get_exp_bits)
            .def_property_readonly("mant_bits", &Cls::get_mant_bits)
            .def(py::pickle(
                [](const Cls& p) {
                    return py::make_tuple(
                        p.get_sketch_size(), p.get_master_seed(),
                        p.get_exp_bits(), p.get_mant_bits(),
                        p.get_registers());
                },
                [](const py::tuple& t) {
                    if (t.size() != 5) throw std::runtime_error("Invalid pickle state!");
                    return Cls(t[0].cast<std::size_t>(),
                               t[1].cast<std::uint64_t>(),
                               t[2].cast<int>(),
                               t[3].cast<int>(),
                               t[4].cast<std::vector<double>>());
                }
            ));
    }


    // ── LogExpSketch (unified: one sketch, many configurations) ─────────────
    {
        using Cls = LogExpSketch;
        auto cls = py::class_<Cls, CardinalitySketch, WeightedMixin,
                              MergeableMixin, JaccardMixin, NewtonMixin>(m, "LogExpSketchCpp")
            .def_static("with_ratio", &Cls::with_ratio,
                 py::arg("m"), py::arg("seed"), py::arg("amount_bits"),
                 py::arg("k"), py::arg("shifted"),
                 py::arg("rng_engine") = kDefaultRngEngine)
            .def_static("with_range", &Cls::with_range,
                 py::arg("m"), py::arg("seed"), py::arg("amount_bits"),
                 py::arg("v_max"), py::arg("shifted"),
                 py::arg("rng_engine") = kDefaultRngEngine);
        bind_sketch_base(cls)
            .def("estimate_direct", &Cls::estimate_direct)
            .def("estimate_newton_cold", &Cls::estimate_newton_cold)
            .def("estimate_newton_warm", &Cls::estimate_newton_warm)
            .def("estimate_newton_cold_iterations", &Cls::estimate_newton_cold_iterations)
            .def("estimate_newton_warm_iterations", &Cls::estimate_newton_warm_iterations)
            .def("jaccard_struct", &Cls::jaccard_struct)
            .def("jaccard_corrected", &Cls::jaccard_corrected)
            .def("win_fraction", &Cls::win_fraction)
            .def("share_exclusive", &Cls::share_exclusive)
            .def("estimate_difference", &Cls::estimate_difference)
            .def("estimate_union", &Cls::estimate_union)
            .def("merge", &Cls::merge, py::arg("other"))
            .def("get_amount_bits", &Cls::get_amount_bits)
            .def("get_log_ratio", &Cls::get_log_ratio)
            .def("get_ratio", &Cls::get_ratio)
            .def("get_phase", &Cls::get_phase)
            .def("is_shifted", &Cls::is_shifted)
            .def("get_base", &Cls::get_base)
            .def("get_offset", &Cls::get_base);
        cls.def(py::pickle(
            [](const Cls& p) {
                return py::make_tuple(p.get_sketch_size(), p.get_master_seed(),
                                      p.get_amount_bits(), p.get_log_ratio(),
                                      p.get_phase(),
                                      p.is_shifted(), p.get_base(),
                                      p.get_registers());
            },
            [](const py::tuple& t) {
                if (t.size() != 8) throw std::runtime_error("Invalid pickle state!");
                return Cls(t[0].cast<std::size_t>(), t[1].cast<std::uint64_t>(),
                           t[2].cast<std::uint8_t>(),
                           t[3].cast<double>(),
                           t[4].cast<double>(),
                           t[5].cast<bool>(), t[6].cast<std::int32_t>(),
                           t[7].cast<std::vector<int>>());
            }
        ));
    }
}
