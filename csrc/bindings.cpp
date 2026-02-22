#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gpt2.hpp"
#include "weights_io.hpp"

namespace py = pybind11;

// ─────────────────────────────────────────────────────────────────────────────
// BitSmithEngine — the Python-facing class
// ─────────────────────────────────────────────────────────────────────────────

class BitSmithEngine {
public:
    BitSmithEngine() = default;

    void load(const std::string& path)
    {
        WeightsFile wf = load_weights(path);
        model_.load(wf);
        loaded_ = true;
        path_   = path;
    }

    std::vector<float> forward(const std::vector<int>& token_ids)
    {
        if (!loaded_) throw std::runtime_error("BitSmithEngine: call load() first");
        return model_.forward(token_ids);
    }

    std::string device_info() const
    {
#ifdef BITSMITH_NEON
        return "NEON";
#else
        return "scalar";
#endif
    }

    std::string model_path()  const { return path_; }
    bool        is_loaded()   const { return loaded_; }

    // Config accessors (convenient for Python introspection)
    int n_layers()    const { return loaded_ ? model_.config.n_layers    : 0; }
    int n_heads()     const { return loaded_ ? model_.config.n_heads     : 0; }
    int d_model()     const { return loaded_ ? model_.config.d_model     : 0; }
    int vocab_size()  const { return loaded_ ? model_.config.vocab_size  : 0; }
    int bits()        const { return loaded_ ? model_.config.bits        : 0; }
    int group_size()  const { return loaded_ ? model_.config.group_size  : 0; }

private:
    GPT2Model   model_;
    bool        loaded_ = false;
    std::string path_;
};

// ─────────────────────────────────────────────────────────────────────────────
// Module definition
// ─────────────────────────────────────────────────────────────────────────────

PYBIND11_MODULE(bitsmith_cpp, m)
{
    m.doc() = "BitSmith C++ inference engine — INT4 GPT-2 with NEON SIMD";

    py::class_<BitSmithEngine>(m, "BitSmithEngine")
        .def(py::init<>())
        .def("load",        &BitSmithEngine::load,
             py::arg("path"),
             "Load a .weights file exported by python/export_weights.py")
        .def("forward",     &BitSmithEngine::forward,
             py::arg("token_ids"),
             "Run a forward pass. Returns logits[vocab_size] at the last token position.")
        .def("device_info", &BitSmithEngine::device_info,
             "Returns 'NEON' on Apple Silicon / ARM64, 'scalar' otherwise.")
        .def("is_loaded",   &BitSmithEngine::is_loaded)
        .def("model_path",  &BitSmithEngine::model_path)
        .def("n_layers",    &BitSmithEngine::n_layers)
        .def("n_heads",     &BitSmithEngine::n_heads)
        .def("d_model",     &BitSmithEngine::d_model)
        .def("vocab_size",  &BitSmithEngine::vocab_size)
        .def("bits",        &BitSmithEngine::bits)
        .def("group_size",  &BitSmithEngine::group_size)
        .def("__repr__",    [](const BitSmithEngine& e) {
            if (!e.is_loaded()) return std::string("BitSmithEngine(not loaded)");
            return "BitSmithEngine(path='" + e.model_path() +
                   "', bits=" + std::to_string(e.bits()) +
                   ", device=" + e.device_info() + ")";
        });
}
