#include "weights_io.hpp"

#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ─────────────────────────────────────────────────────────────────────────────
// WeightsFile Lifecycle
// ─────────────────────────────────────────────────────────────────────────────

WeightsFile::~WeightsFile() {
  if (mapped_ptr && mapped_ptr != MAP_FAILED) {
    munmap(mapped_ptr, file_size);
  }
  if (fd >= 0) {
    close(fd);
  }
}

WeightsFile::WeightsFile(WeightsFile &&other) noexcept
    : header(other.header), tensors(std::move(other.tensors)), fd(other.fd),
      mapped_ptr(other.mapped_ptr), file_size(other.file_size) {
  other.fd = -1;
  other.mapped_ptr = nullptr;
  other.file_size = 0;
}

WeightsFile &WeightsFile::operator=(WeightsFile &&other) noexcept {
  if (this != &other) {
    if (mapped_ptr && mapped_ptr != MAP_FAILED) {
      munmap(mapped_ptr, file_size);
    }
    if (fd >= 0) {
      close(fd);
    }

    header = other.header;
    tensors = std::move(other.tensors);
    fd = other.fd;
    mapped_ptr = other.mapped_ptr;
    file_size = other.file_size;

    other.fd = -1;
    other.mapped_ptr = nullptr;
    other.file_size = 0;
  }
  return *this;
}

// ─────────────────────────────────────────────────────────────────────────────
// Load
// ─────────────────────────────────────────────────────────────────────────────

std::shared_ptr<WeightsFile> load_weights(const std::string &path) {
  auto wf = std::make_shared<WeightsFile>();

  wf->fd = open(path.c_str(), O_RDONLY);
  if (wf->fd < 0) {
    throw std::runtime_error("weights_io: cannot open file: " + path);
  }

  struct stat sb;
  if (fstat(wf->fd, &sb) < 0) {
    throw std::runtime_error("weights_io: cannot stat file: " + path);
  }
  wf->file_size = sb.st_size;

  if (wf->file_size == 0) {
    throw std::runtime_error("weights_io: file is empty: " + path);
  }

  wf->mapped_ptr =
      mmap(nullptr, wf->file_size, PROT_READ, MAP_SHARED, wf->fd, 0);
  if (wf->mapped_ptr == MAP_FAILED) {
    throw std::runtime_error("weights_io: mmap failed for: " + path);
  }

  const uint8_t *ptr = static_cast<const uint8_t *>(wf->mapped_ptr);
  const uint8_t *end = ptr + wf->file_size;

  auto read_struct = [&](auto &s, const char *name) {
    if (ptr + sizeof(s) > end)
      throw std::runtime_error(std::string("weights_io: unexpected EOF at ") +
                               name);
    std::memcpy(&s, ptr, sizeof(s));
    ptr += sizeof(s);
  };

  auto read_u8 = [&]() -> uint8_t {
    uint8_t v;
    read_struct(v, "u8");
    return v;
  };
  auto read_u32 = [&]() -> uint32_t {
    uint32_t v;
    read_struct(v, "u32");
    return v;
  };
  auto read_u64 = [&]() -> uint64_t {
    uint64_t v;
    read_struct(v, "u64");
    return v;
  };

  // Header
  read_struct(wf->header, "header");
  if (wf->header.magic != BTSM_MAGIC) {
    throw std::runtime_error("weights_io: invalid magic — not a .weights file");
  }
  if (wf->header.version != BTSM_VERSION) {
    throw std::runtime_error("weights_io: unsupported version: " +
                             std::to_string(wf->header.version));
  }

  // Tensors
  while (ptr < end) {
    RawTensor t;

    uint32_t name_len = read_u32();
    if (name_len == 0 || name_len > 4096)
      break; // EOF or corrupt

    if (ptr + name_len > end)
      throw std::runtime_error("weights_io: unexpected EOF at name");
    t.name.assign(reinterpret_cast<const char *>(ptr), name_len);
    ptr += name_len;

    t.dtype = read_u8();

    uint32_t ndim = read_u32();
    t.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; d++) {
      t.shape[d] = static_cast<int>(read_u32());
    }

    uint64_t nbytes = read_u64();
    if (ptr + nbytes > end)
      throw std::runtime_error("weights_io: unexpected EOF at data");

    t.data = ptr;
    t.nbytes = nbytes;
    ptr += nbytes;

    wf->tensors.emplace(t.name, std::move(t));
  }

  return wf;
}

// ─────────────────────────────────────────────────────────────────────────────
// Save
// ─────────────────────────────────────────────────────────────────────────────

static void write_bytes(std::ofstream &f, const void *buf, size_t n) {
  f.write(reinterpret_cast<const char *>(buf), static_cast<std::streamsize>(n));
}

template <typename T> static void write_scalar(std::ofstream &f, T v) {
  write_bytes(f, &v, sizeof(T));
}

void save_weights(const std::string &path, const WeightsFile &wf) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f.is_open()) {
    throw std::runtime_error("weights_io: cannot create file: " + path);
  }

  write_bytes(f, &wf.header, sizeof(WeightsHeader));

  for (const auto &[name, t] : wf.tensors) {
    auto name_len = static_cast<uint32_t>(name.size());
    write_scalar(f, name_len);
    write_bytes(f, name.data(), name_len);

    write_scalar(f, t.dtype);

    auto ndim = static_cast<uint32_t>(t.shape.size());
    write_scalar(f, ndim);
    for (int d : t.shape)
      write_scalar(f, static_cast<uint32_t>(d));

    auto nbytes = static_cast<uint64_t>(t.nbytes);
    write_scalar(f, nbytes);
    write_bytes(f, t.data, t.nbytes);
  }
}
