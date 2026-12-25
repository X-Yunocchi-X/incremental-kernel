#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ik_async {

constexpr uint32_t IKEV_VERSION = 1;
constexpr size_t IKEV_HEADER_BYTES = 32;
constexpr size_t IKEV_RECORD_BYTES = 48;

constexpr uint8_t EVENT_TRADE = 0;
constexpr uint8_t EVENT_QUOTE = 1;

struct Event {
    uint64_t ts_ns;
    uint32_t key_id;
    uint8_t kind;
    int8_t trade_side;
    uint16_t flags;
    double f0;
    double f1;
    double f2;
    double f3;
};

struct EventStream {
    uint64_t num_events = 0;
    uint32_t num_keys = 0;
    uint32_t seed = 0;
    std::vector<Event> events;
};

inline uint16_t read_u16_le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t *p) {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

inline double read_f64_le(const uint8_t *p) {
    uint64_t bits = read_u64_le(p);
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(double));
    return v;
}

inline void write_f64_le(std::ostream &os, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    uint8_t buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
    }
    os.write(reinterpret_cast<const char *>(buf), 8);
}

inline EventStream load_event_stream(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open event file: " + path);
    }
    uint8_t hdr[IKEV_HEADER_BYTES];
    ifs.read(reinterpret_cast<char *>(hdr), IKEV_HEADER_BYTES);
    if (!ifs) {
        throw std::runtime_error("Truncated IKEV header: " + path);
    }
    if (hdr[0] != 'I' || hdr[1] != 'K' || hdr[2] != 'E' || hdr[3] != 'V') {
        throw std::runtime_error("Invalid IKEV magic: " + path);
    }
    uint32_t ver = read_u32_le(hdr + 4);
    if (ver != IKEV_VERSION) {
        throw std::runtime_error("Unsupported IKEV version");
    }

    EventStream es;
    es.num_events = read_u64_le(hdr + 8);
    es.num_keys = read_u32_le(hdr + 16);
    es.seed = read_u32_le(hdr + 20);
    es.events.resize(static_cast<size_t>(es.num_events));

    std::vector<uint8_t> raw(static_cast<size_t>(es.num_events) * IKEV_RECORD_BYTES);
    ifs.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!ifs) {
        throw std::runtime_error("Truncated IKEV event payload: " + path);
    }

    for (size_t i = 0; i < es.events.size(); ++i) {
        const uint8_t *r = raw.data() + i * IKEV_RECORD_BYTES;
        Event &e = es.events[i];
        e.ts_ns = read_u64_le(r + 0);
        e.key_id = read_u32_le(r + 8);
        e.kind = r[12];
        e.trade_side = static_cast<int8_t>(r[13]);
        e.flags = read_u16_le(r + 14);
        e.f0 = read_f64_le(r + 16);
        e.f1 = read_f64_le(r + 24);
        e.f2 = read_f64_le(r + 32);
        e.f3 = read_f64_le(r + 40);
    }
    return es;
}

} // namespace ik_async
