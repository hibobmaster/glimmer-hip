#pragma once

#include "json_min.hpp"
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace glimmer {

// Lightweight mmap-backed .safetensors reader for golden oracle verification
class SafetensorsFile {
public:
    struct TensorInfo {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t offset = 0; // relative to data_start
        size_t nbytes = 0;
    };

    explicit SafetensorsFile(const std::string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Failed to open safetensors: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw std::runtime_error("fstat failed: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 8) {
            ::close(fd_);
            throw std::runtime_error("Safetensors too small: " + path);
        }
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("mmap failed: " + path);
        }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base_, 8);
        if (8 + hdr_len > file_size_) {
            close();
            throw std::runtime_error("Safetensors header out of range: " + path);
        }
        data_offset_ = 8 + static_cast<size_t>(hdr_len);
        std::string_view hdr_sv(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(hdr_len));
        JsonValue hdr = JsonParser::parse(hdr_sv, false);
        for (const auto& [name, val] : hdr.as_object()) {
            if (name == "__metadata__") continue;
            TensorInfo ti;
            ti.dtype = val.at("dtype").as_string();
            for (const auto& d : val.at("shape").as_array()) ti.shape.push_back(d.as_int());
            const auto& offs = val.at("data_offsets").as_array();
            size_t b0 = static_cast<size_t>(offs[0].as_int());
            size_t b1 = static_cast<size_t>(offs[1].as_int());
            ti.offset = b0;
            ti.nbytes = b1 - b0;
            tensors_.emplace(name, std::move(ti));
        }
    }

    ~SafetensorsFile() { close(); }
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    void close() {
        if (base_ && base_ != MAP_FAILED) {
            ::munmap(const_cast<uint8_t*>(base_), file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool has(const std::string& name) const { return tensors_.count(name) > 0; }
    const TensorInfo& info(const std::string& name) const { return tensors_.at(name); }

    const uint8_t* raw_ptr(const std::string& name) const {
        const auto& ti = info(name);
        return base_ + data_offset_ + ti.offset;
    }

    template <typename T>
    std::vector<T> read_vec(const std::string& name) const {
        const auto& ti = info(name);
        if (ti.nbytes % sizeof(T) != 0) throw std::runtime_error("Safetensors size mismatch for " + name);
        std::vector<T> out(ti.nbytes / sizeof(T));
        std::memcpy(out.data(), raw_ptr(name), ti.nbytes);
        return out;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::map<std::string, TensorInfo> tensors_;
};

} // namespace glimmer
