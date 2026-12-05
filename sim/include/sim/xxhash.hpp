#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace slop {

/// XXH64 (xxHash, 64-bit), one-shot. Reference algorithm by Yann Collet; output matches
/// the official implementation for any input and seed (see tests/test_replay.cpp).
/// Reads input little-endian, so results are identical on every supported platform.
class XXH64 {
public:
    /// Raw bytes. (Named differently from hash(string_view, seed) on purpose: an overload
    /// would let hash("abc", 12345) silently pick (const void*, size_t len).)
    [[nodiscard]] static uint64_t hash_bytes(const void* data, size_t len, uint64_t seed = 0) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        const uint8_t* const end = p + len;
        uint64_t h;

        if (len >= 32) {
            const uint8_t* const limit = end - 32;
            uint64_t v1 = seed + P1 + P2;
            uint64_t v2 = seed + P2;
            uint64_t v3 = seed;
            uint64_t v4 = seed - P1;
            do {
                v1 = round(v1, read64(p));      p += 8;
                v2 = round(v2, read64(p));      p += 8;
                v3 = round(v3, read64(p));      p += 8;
                v4 = round(v4, read64(p));      p += 8;
            } while (p <= limit);
            h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
            h = merge(h, v1);
            h = merge(h, v2);
            h = merge(h, v3);
            h = merge(h, v4);
        } else {
            h = seed + P5;
        }

        h += static_cast<uint64_t>(len);

        while (p + 8 <= end) {
            h ^= round(0, read64(p));
            h = rotl(h, 27) * P1 + P4;
            p += 8;
        }
        if (p + 4 <= end) {
            h ^= static_cast<uint64_t>(read32(p)) * P1;
            h = rotl(h, 23) * P2 + P3;
            p += 4;
        }
        while (p < end) {
            h ^= static_cast<uint64_t>(*p) * P5;
            h = rotl(h, 11) * P1;
            ++p;
        }

        h ^= h >> 33;
        h *= P2;
        h ^= h >> 29;
        h *= P3;
        h ^= h >> 32;
        return h;
    }

    [[nodiscard]] static uint64_t hash(std::string_view s, uint64_t seed = 0) noexcept {
        return hash_bytes(s.data(), s.size(), seed);
    }

private:
    static constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t P3 = 0x165667B19E3779F9ULL;
    static constexpr uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t P5 = 0x27D4EB2F165667C5ULL;

    static constexpr uint64_t rotl(uint64_t x, int r) noexcept { return (x << r) | (x >> (64 - r)); }
    static constexpr uint64_t round(uint64_t acc, uint64_t input) noexcept {
        acc += input * P2;
        acc = rotl(acc, 31);
        return acc * P1;
    }
    static constexpr uint64_t merge(uint64_t acc, uint64_t val) noexcept {
        acc ^= round(0, val);
        return acc * P1 + P4;
    }
    static uint64_t read64(const uint8_t* p) noexcept {
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
        return v;
    }
    static uint32_t read32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
};

/// Append-only little-endian byte writer used to build canonical binary state images.
class ByteWriter {
public:
    void clear() noexcept { buf_.clear(); }
    void u8(uint8_t v) { buf_.push_back(v); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf_.push_back(static_cast<uint8_t>(v >> (8 * i))); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf_.push_back(static_cast<uint8_t>(v >> (8 * i))); }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }

    [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    [[nodiscard]] uint64_t xxh64(uint64_t seed = 0) const noexcept { return XXH64::hash_bytes(buf_.data(), buf_.size(), seed); }

private:
    std::vector<uint8_t> buf_;
};

} // namespace slop
