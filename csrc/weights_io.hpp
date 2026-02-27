#pragma once
/*
 * BitSmith .weights binary format
 *
 * Header (52 bytes, little-endian):
 *   magic[4]       "BTSM"
 *   version[4]     uint32 = 1
 *   arch[16]       "gpt2\0..." (null-padded)
 *   n_layers[4]    uint32
 *   n_heads[4]     uint32
 *   d_model[4]     uint32
 *   vocab_size[4]  uint32
 *   max_seq_len[4] uint32
 *   bits[4]        uint32  (e.g. 4)
 *   group_size[4]  uint32  (e.g. 128)
 *
 * Tensors (repeated until EOF):
 *   name_len[4]    uint32
 *   name[name_len] char (no null terminator)
 *   dtype[1]       uint8   0=float32  1=packed_int4
 *   ndim[4]        uint32
 *   shape[ndim*4]  uint32 each
 *   nbytes[8]      uint64
 *   data[nbytes]   raw bytes
 */

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Format constants
// ─────────────────────────────────────────────────────────────────────────────

constexpr uint32_t BTSM_MAGIC = 0x4D535442u; // "BTSM" little-endian
constexpr uint32_t BTSM_VERSION = 1u;
constexpr uint8_t DTYPE_F32 = 0;
constexpr uint8_t DTYPE_INT4 = 1;

// ─────────────────────────────────────────────────────────────────────────────
// Header struct (maps exactly to on-disk layout)
// ─────────────────────────────────────────────────────────────────────────────

#pragma pack(push, 1)
struct WeightsHeader {
  uint32_t magic;   // BTSM_MAGIC
  uint32_t version; // BTSM_VERSION
  char arch[16];    // null-padded model arch string
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t d_model;
  uint32_t vocab_size;
  uint32_t max_seq_len;
  uint32_t bits;
  uint32_t group_size;
};
#pragma pack(pop)
static_assert(sizeof(WeightsHeader) == 52, "WeightsHeader must be 52 bytes");

// ─────────────────────────────────────────────────────────────────────────────
// In-memory tensor descriptor
// ─────────────────────────────────────────────────────────────────────────────

struct RawTensor {
  std::string name;
  uint8_t dtype;          // DTYPE_F32 or DTYPE_INT4
  std::vector<int> shape; // dimensions
  const uint8_t *data;    // pointer into mapped memory
  size_t nbytes;          // length of data

  // Convenience accessors
  const float *f32() const { return reinterpret_cast<const float *>(data); }
  const uint8_t *u8() const { return data; }
  int64_t numel() const {
    int64_t n = 1;
    for (int d : shape)
      n *= d;
    return n;
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// API
// ─────────────────────────────────────────────────────────────────────────────

struct WeightsFile {
  WeightsHeader header;
  std::unordered_map<std::string, RawTensor> tensors;

  int fd = -1;
  void *mapped_ptr = nullptr;
  size_t file_size = 0;

  WeightsFile() = default;
  ~WeightsFile();

  // Disable copy
  WeightsFile(const WeightsFile &) = delete;
  WeightsFile &operator=(const WeightsFile &) = delete;

  // Enable move
  WeightsFile(WeightsFile &&other) noexcept;
  WeightsFile &operator=(WeightsFile &&other) noexcept;
};

#include <memory>

// Load a .weights file from disk via mmap. Throws std::runtime_error on
// failure.
std::shared_ptr<WeightsFile> load_weights(const std::string &path);

// Save a .weights file to disk. Throws std::runtime_error on failure.
void save_weights(const std::string &path, const WeightsFile &wf);
