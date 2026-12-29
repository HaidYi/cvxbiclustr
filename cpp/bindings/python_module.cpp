// pybind11 bindings exposing the cvxbiclustr C++ core as `cvxbiclustr._core`.
//
// The user-facing API lives in the Python package (cvxbiclustr.api); this module only
// converts NumPy arrays to the core types and back.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "cvxbiclustr/cvxbiclustr.hpp"

namespace py = pybind11;
using namespace cvxbiclustr;

#ifndef CVXBICLUSTR_VERSION_INFO
#define CVXBICLUSTR_VERSION_INFO "dev"
#endif

namespace {

using DataArray = py::array_t<double, py::array::f_style | py::array::forcecast>;
using EdgeArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using WeightArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

WeightedGraph make_graph(index_t num_vertices, const EdgeArray& edges, const WeightArray& weights,
                         const std::string& name) {
    if (edges.ndim() != 2 || edges.shape(1) != 2) {
        throw py::value_error(name + "_edges must have shape (n_edges, 2)");
    }
    if (weights.ndim() != 1 || weights.shape(0) != edges.shape(0)) {
        throw py::value_error(name + "_weights must have shape (n_edges,)");
    }
    const auto e = edges.unchecked<2>();
    const auto w = weights.unchecked<1>();
    const auto n_edges = static_cast<std::size_t>(edges.shape(0));
    std::vector<Edge> list(n_edges);
    std::vector<double> values(n_edges);
    for (std::size_t k = 0; k < n_edges; ++k) {
        const auto i = static_cast<py::ssize_t>(k);
        list[k] = Edge{e(i, 0), e(i, 1)};
        values[k] = w(i);
    }
    return WeightedGraph(num_vertices, std::move(list), std::move(values));
}

/// Read-only NumPy view of `values`, which is owned by (and keeps alive) `owner`.
template <typename T>
py::array_t<T> readonly_view(const std::vector<T>& values, std::vector<py::ssize_t> shape,
                             std::vector<py::ssize_t> strides, py::handle owner) {
    py::array_t<T> array(std::move(shape), std::move(strides), values.data(), owner);
    py::detail::array_proxy(array.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    return array;
}

template <typename T>
py::array_t<T> readonly_vector(const std::vector<T>& values, py::handle owner) {
    return readonly_view(values, {static_cast<py::ssize_t>(values.size())}, {static_cast<py::ssize_t>(sizeof(T))},
                         owner);
}

std::vector<LevelResult> solve_path(const DataArray& data, const EdgeArray& row_edges, const WeightArray& row_weights,
                                    const EdgeArray& col_edges, const WeightArray& col_weights,
                                    const std::vector<double>& gammas, std::shared_ptr<DualSolver> solver,
                                    int num_threads, const py::object& logger) {
    if (data.ndim() != 2) {
        throw py::value_error("data must be a 2-D array");
    }
    const index_t n_rows = data.shape(0);
    const index_t n_cols = data.shape(1);
    // `data` is Fortran-ordered: column-major, exactly the layout of the core.
    std::vector<double> values(data.data(), data.data() + n_rows * n_cols);
    BiclusterProblem problem(n_rows, n_cols, std::move(values), make_graph(n_rows, row_edges, row_weights, "row"),
                             make_graph(n_cols, col_edges, col_weights, "col"));

    RuntimeContext::Logger log;
    if (!logger.is_none()) {
        log = [logger](const std::string& message) {
            py::gil_scoped_acquire gil;
            logger(message);
        };
    }
    // Lets Ctrl-C interrupt long runs: the Python exception propagates as a C++ exception.
    auto check_signals = [] {
        py::gil_scoped_acquire gil;
        if (PyErr_CheckSignals() != 0) {
            throw py::error_already_set();
        }
    };
    const RuntimeContext ctx(num_threads, std::move(log), check_signals);
    const PathSolver path(std::move(solver));

    py::gil_scoped_release release;
    return path.solve(std::move(problem), gammas, ctx);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of cvxbiclustr (convex biclustering with problem compression).";
    m.attr("__version__") = CVXBICLUSTR_VERSION_INFO;

    py::class_<FastaOptions>(m, "FastaOptions", "Options of the FASTA solver.")
        .def(py::init([](int max_iter, double tol, bool adaptive, bool backtrack, double stepsize_shrink, int window,
                         int max_backtracks, double eps_r, double eps_n, std::uint32_t seed) {
                 FastaOptions o;
                 o.max_iter = max_iter;
                 o.tol = tol;
                 o.adaptive = adaptive;
                 o.backtrack = backtrack;
                 o.stepsize_shrink = stepsize_shrink;
                 o.window = window;
                 o.max_backtracks = max_backtracks;
                 o.eps_r = eps_r;
                 o.eps_n = eps_n;
                 o.seed = seed;
                 o.validate();
                 return o;
             }),
             py::kw_only(), py::arg("max_iter") = FastaOptions{}.max_iter, py::arg("tol") = FastaOptions{}.tol,
             py::arg("adaptive") = FastaOptions{}.adaptive, py::arg("backtrack") = FastaOptions{}.backtrack,
             py::arg("stepsize_shrink") = FastaOptions{}.stepsize_shrink, py::arg("window") = FastaOptions{}.window,
             py::arg("max_backtracks") = FastaOptions{}.max_backtracks, py::arg("eps_r") = FastaOptions{}.eps_r,
             py::arg("eps_n") = FastaOptions{}.eps_n, py::arg("seed") = FastaOptions{}.seed)
        .def_readwrite("max_iter", &FastaOptions::max_iter)
        .def_readwrite("tol", &FastaOptions::tol)
        .def_readwrite("adaptive", &FastaOptions::adaptive)
        .def_readwrite("backtrack", &FastaOptions::backtrack)
        .def_readwrite("stepsize_shrink", &FastaOptions::stepsize_shrink)
        .def_readwrite("window", &FastaOptions::window)
        .def_readwrite("max_backtracks", &FastaOptions::max_backtracks)
        .def_readwrite("eps_r", &FastaOptions::eps_r)
        .def_readwrite("eps_n", &FastaOptions::eps_n)
        .def_readwrite("seed", &FastaOptions::seed)
        .def("__repr__", [](const FastaOptions& o) {
            std::ostringstream s;
            s << "FastaOptions(max_iter=" << o.max_iter << ", tol=" << o.tol << ", adaptive=" << o.adaptive
              << ", backtrack=" << o.backtrack << ", stepsize_shrink=" << o.stepsize_shrink << ", window=" << o.window
              << ", max_backtracks=" << o.max_backtracks << ", eps_r=" << o.eps_r << ", eps_n=" << o.eps_n
              << ", seed=" << o.seed << ")";
            return s.str();
        });

    py::class_<PgdOptions>(m, "PgdOptions", "Options of the projected gradient solver.")
        .def(py::init([](int max_iter, double tol, double step_size) {
                 PgdOptions o;
                 o.max_iter = max_iter;
                 o.tol = tol;
                 o.step_size = step_size;
                 o.validate();
                 return o;
             }),
             py::kw_only(), py::arg("max_iter") = PgdOptions{}.max_iter, py::arg("tol") = PgdOptions{}.tol,
             py::arg("step_size") = PgdOptions{}.step_size)
        .def_readwrite("max_iter", &PgdOptions::max_iter)
        .def_readwrite("tol", &PgdOptions::tol)
        .def_readwrite("step_size", &PgdOptions::step_size)
        .def("__repr__", [](const PgdOptions& o) {
            std::ostringstream s;
            s << "PgdOptions(max_iter=" << o.max_iter << ", tol=" << o.tol << ", step_size=" << o.step_size << ")";
            return s.str();
        });

    py::class_<DualSolver, std::shared_ptr<DualSolver>>(m, "DualSolver", "Base class of the dual solvers.")
        .def_property_readonly("name", &DualSolver::name);

    py::class_<FastaSolver, DualSolver, std::shared_ptr<FastaSolver>>(m, "FastaSolver")
        .def(py::init<FastaOptions>(), py::arg("options") = FastaOptions{})
        .def_property_readonly("options", [](const FastaSolver& s) { return s.options(); });

    py::class_<PgdSolver, DualSolver, std::shared_ptr<PgdSolver>>(m, "PgdSolver")
        .def(py::init<PgdOptions>(), py::arg("options") = PgdOptions{})
        .def_property_readonly("options", [](const PgdSolver& s) { return s.options(); });

    py::class_<LevelResult>(m, "LevelResult", "Raw solution of one level of the path (compressed problem).")
        .def_readonly("gamma", &LevelResult::gamma)
        .def_readonly("n_rows", &LevelResult::n_rows)
        .def_readonly("n_cols", &LevelResult::n_cols)
        .def_readonly("iterations", &LevelResult::iterations)
        .def_readonly("step_size", &LevelResult::step_size)
        .def_readonly("seconds", &LevelResult::seconds)
        .def_property_readonly("u",
                               [](const py::object& self) {
                                   const auto& r = self.cast<const LevelResult&>();
                                   constexpr auto item = static_cast<py::ssize_t>(sizeof(double));
                                   return readonly_view(r.u, {r.n_rows, r.n_cols}, {item, item * r.n_rows}, self);
                               })
        .def_property_readonly("row_membership",
                               [](const py::object& self) {
                                   return readonly_vector(self.cast<const LevelResult&>().row_clusters.labels, self);
                               })
        .def_property_readonly("col_membership",
                               [](const py::object& self) {
                                   return readonly_vector(self.cast<const LevelResult&>().col_clusters.labels, self);
                               })
        .def_property_readonly("n_row_clusters", [](const LevelResult& r) { return r.row_clusters.count; })
        .def_property_readonly("n_col_clusters", [](const LevelResult& r) { return r.col_clusters.count; })
        .def_property_readonly("objective",
                               [](const py::object& self) {
                                   return readonly_vector(self.cast<const LevelResult&>().objective, self);
                               })
        .def("__repr__", [](const LevelResult& r) {
            std::ostringstream s;
            s << "LevelResult(gamma=" << r.gamma << ", shape=(" << r.n_rows << ", " << r.n_cols
              << "), clusters=(" << r.row_clusters.count << ", " << r.col_clusters.count
              << "), iterations=" << r.iterations << ")";
            return s.str();
        });

    m.def("solve_path", &solve_path, py::arg("data"), py::arg("row_edges"), py::arg("row_weights"),
          py::arg("col_edges"), py::arg("col_weights"), py::arg("gammas"), py::arg("solver"), py::kw_only(),
          py::arg("num_threads") = 1, py::arg("logger") = py::none(),
          R"doc(Solve the convex biclustering path with problem compression.

Parameters
----------
data : (n_rows, n_cols) float64 array
row_edges, col_edges : (n_edges, 2) int64 arrays of vertex pairs
row_weights, col_weights : (n_edges,) float64 arrays of non-negative weights
gammas : non-decreasing sequence of non-negative penalty parameters
solver : FastaSolver or PgdSolver
num_threads : OpenMP threads
logger : optional callable receiving one progress message per level

Returns
-------
list of LevelResult, one per gamma.)doc");

    m.def("build_info", [] {
        const BuildInfo info = build_info();
        py::dict d;
        d["version"] = info.version;
        d["blas"] = info.blas_backend;
        d["openmp"] = info.openmp;
        d["max_threads"] = info.max_threads;
        d["legacy_rng"] = info.legacy_rng;
        d["compiler"] = info.compiler;
        return d;
    }, "Compile-time configuration of the C++ core.");
}
