#include "weights_io.hpp"

#include <fstream>
#include <stdexcept>
#include <cstring>

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static void read_bytes(std::ifstream& f, void* buf, size_t n, const char* ctx)
{
    f.read(reinterpret_cast<char*>(buf), static_cast<std::streamsize>(n));
    if (!f) {
        throw std::runtime_error(std::string("weights_io: read failed at ") + ctx);
    }
}

static void write_bytes(std::ofstream& f, const void* buf, size_t n)
{
    f.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(n));
}

template<typename T>
static T read_scalar(std::ifstream& f, const char* ctx)
{
    T v;
    read_bytes(f, &v, sizeof(T), ctx);
    return v;
}

template<typename T>
static void write_scalar(std::ofstream& f, T v)
{
    write_bytes(f, &v, sizeof(T));
}

// ─────────────────────────────────────────────────────────────────────────────
// Load
// ─────────────────────────────────────────────────────────────────────────────

WeightsFile load_weights(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("weights_io: cannot open file: " + path);
    }

    WeightsFile wf;

    // Header
    read_bytes(f, &wf.header, sizeof(WeightsHeader), "header");
    if (wf.header.magic != BTSM_MAGIC) {
        throw std::runtime_error("weights_io: invalid magic — not a .weights file");
    }
    if (wf.header.version != BTSM_VERSION) {
        throw std::runtime_error("weights_io: unsupported version: " +
                                 std::to_string(wf.header.version));
    }

    // Tensors
    while (f.peek() != EOF) {
        RawTensor t;

        uint32_t name_len = read_scalar<uint32_t>(f, "name_len");
        if (name_len == 0 || name_len > 4096) break; // EOF or corrupt
        t.name.resize(name_len);
        read_bytes(f, t.name.data(), name_len, "name");

        t.dtype = read_scalar<uint8_t>(f, "dtype");

        uint32_t ndim = read_scalar<uint32_t>(f, "ndim");
        t.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; d++) {
            t.shape[d] = static_cast<int>(read_scalar<uint32_t>(f, "shape_dim"));
        }

        uint64_t nbytes = read_scalar<uint64_t>(f, "nbytes");
        t.data.resize(nbytes);
        read_bytes(f, t.data.data(), nbytes, "data");

        wf.tensors.emplace(t.name, std::move(t));
    }

    return wf;
}

// ─────────────────────────────────────────────────────────────────────────────
// Save
// ─────────────────────────────────────────────────────────────────────────────

void save_weights(const std::string& path, const WeightsFile& wf)
{
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        throw std::runtime_error("weights_io: cannot create file: " + path);
    }

    write_bytes(f, &wf.header, sizeof(WeightsHeader));

    for (const auto& [name, t] : wf.tensors) {
        auto name_len = static_cast<uint32_t>(name.size());
        write_scalar(f, name_len);
        write_bytes(f, name.data(), name_len);

        write_scalar(f, t.dtype);

        auto ndim = static_cast<uint32_t>(t.shape.size());
        write_scalar(f, ndim);
        for (int d : t.shape) write_scalar(f, static_cast<uint32_t>(d));

        auto nbytes = static_cast<uint64_t>(t.data.size());
        write_scalar(f, nbytes);
        write_bytes(f, t.data.data(), t.data.size());
    }
}
