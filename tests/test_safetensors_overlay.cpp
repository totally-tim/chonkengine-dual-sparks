// CPU unit test for SafetensorsModel::apply_overlay: verifies overriding existing tensors,
// inserting new EAGLE-3 fusion tensors, preserving untouched base tensors, overlay provenance
// tracking, and clean exception handling on missing/empty/directory/corrupt overlays.

#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using namespace chonkengine;

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::cerr << "FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";     \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::uint8_t> bytes;
};

template <class T>
std::vector<std::uint8_t> to_bytes(const std::vector<T>& v) {
    std::vector<std::uint8_t> out(v.size() * sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
    return out;
}

void write_safetensors(const std::filesystem::path& path, const std::vector<SynthTensor>& tensors) {
    nlohmann::json header = nlohmann::json::object();
    std::uint64_t offset  = 0;
    for (const auto& t : tensors) {
        const std::uint64_t end = offset + static_cast<std::uint64_t>(t.bytes.size());
        header[t.name]          = {
            {"dtype", t.dtype},
            {"shape", t.shape},
            {"data_offsets", {offset, end}},
        };
        offset = end;
    }
    const std::string hdr_str = header.dump();
    const std::uint64_t hlen  = static_cast<std::uint64_t>(hdr_str.size());
    std::uint8_t len_le[8];
    for (int i = 0; i < 8; ++i) len_le[i] = static_cast<std::uint8_t>((hlen >> (i * 8)) & 0xFFu);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(static_cast<bool>(out));
    out.write(reinterpret_cast<const char*>(len_le), 8);
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.bytes.data()),
                  static_cast<std::streamsize>(t.bytes.size()));
    }
    out.close();
    REQUIRE(static_cast<bool>(out));
}

template <class T>
std::vector<T> read_typed(const SafetensorsModel& m, std::string_view name) {
    const std::vector<std::byte> raw = m.read(name);
    REQUIRE(raw.size() % sizeof(T) == 0);
    std::vector<T> out(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

}  // namespace

int main() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("chonkengine_test_overlay_" + std::to_string(static_cast<long>(::getpid())));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    TempDirGuard cleanup{tmp_dir};

    const std::vector<std::uint16_t> base_emb(32, 0x3F80u);
    const std::vector<float> base_norm_e{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const std::vector<std::uint16_t> base_mtp_lin(32, 0x4000u);
    const std::vector<float> base_qscale{0.25f, 0.5f, 1.0f, 2.0f};

    const std::filesystem::path base_path = tmp_dir / "base.safetensors";
    write_safetensors(
        base_path,
        {
            {"tok_embeddings.weight", "BF16", {4, 8}, to_bytes(base_emb)},
            {"mtp_norm_e.weight", "F32", {8}, to_bytes(base_norm_e)},
            {"mtp_linear.weight", "BF16", {4, 8}, to_bytes(base_mtp_lin)},
            {"mtp_linear.qscale_weight", "F32", {4, 1}, to_bytes(base_qscale)},
        });

    const std::vector<float> ov_a_norm_e{101.0f, 102.0f, 103.0f, 104.0f,
                                         105.0f, 106.0f, 107.0f, 108.0f};
    const std::vector<std::uint16_t> ov_a_mtp_lin(32, 0x4120u);
    const std::filesystem::path ov_stock_path = tmp_dir / "overlay_stock.safetensors";
    write_safetensors(ov_stock_path,
                      {
                          {"mtp_norm_e.weight", "F32", {8}, to_bytes(ov_a_norm_e)},
                          {"mtp_linear.weight", "BF16", {4, 8}, to_bytes(ov_a_mtp_lin)},
                      });

    const std::vector<float> ov_b_norm_e{201.0f, 202.0f, 203.0f, 204.0f,
                                         205.0f, 206.0f, 207.0f, 208.0f};
    const std::vector<float> tap0{0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f};
    const std::vector<float> tap1{1.25f, 2.25f, 3.25f, 4.25f, 5.25f, 6.25f, 7.25f, 8.25f};
    const std::vector<float> tap2{-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f, -8.0f};
    const std::vector<std::uint16_t> fc_fuse(96, 0x3C00u);
    const std::filesystem::path ov_eagle3_path = tmp_dir / "overlay_eagle3.safetensors";
    write_safetensors(ov_eagle3_path,
                      {
                          {"mtp_norm_e.weight", "F32", {8}, to_bytes(ov_b_norm_e)},
                          {"eagle3_tap_norms.0.weight", "F32", {8}, to_bytes(tap0)},
                          {"eagle3_tap_norms.1.weight", "F32", {8}, to_bytes(tap1)},
                          {"eagle3_tap_norms.2.weight", "F32", {8}, to_bytes(tap2)},
                          {"eagle3_fc_fuse.weight", "BF16", {4, 24}, to_bytes(fc_fuse)},
                      });

    // 1. Stock-only overlay (override existing tensors, preserve untouched base tensors).
    {
        SafetensorsModel m(base_path);
        REQUIRE(!m.has_overlay());
        REQUIRE(m.size() == 4);
        REQUIRE(!m.is_overlaid("mtp_norm_e.weight"));
        REQUIRE(read_typed<float>(m, "mtp_norm_e.weight") == base_norm_e);

        m.apply_overlay(ov_stock_path);
        REQUIRE(m.has_overlay());
        REQUIRE(m.size() == 4);
        REQUIRE(m.files().size() == 2);
        REQUIRE(m.is_overlaid("mtp_norm_e.weight"));
        REQUIRE(m.is_overlaid("mtp_linear.weight"));
        REQUIRE(!m.is_overlaid("tok_embeddings.weight"));
        REQUIRE(!m.is_overlaid("mtp_linear.qscale_weight"));
        REQUIRE(read_typed<float>(m, "mtp_norm_e.weight") == ov_a_norm_e);
        REQUIRE(read_typed<std::uint16_t>(m, "mtp_linear.weight") == ov_a_mtp_lin);
        REQUIRE(read_typed<std::uint16_t>(m, "tok_embeddings.weight") == base_emb);
        REQUIRE(read_typed<float>(m, "mtp_linear.qscale_weight") == base_qscale);
    }

    // 2. EAGLE-3 overlay (override + insert 4 new tensors, keep other base tensors intact).
    {
        SafetensorsModel m(base_path);
        m.apply_overlay(ov_eagle3_path);
        REQUIRE(m.has_overlay());
        REQUIRE(m.size() == 8);
        REQUIRE(m.contains("eagle3_fc_fuse.weight"));
        REQUIRE(m.contains("eagle3_tap_norms.0.weight"));
        REQUIRE(m.contains("eagle3_tap_norms.1.weight"));
        REQUIRE(m.contains("eagle3_tap_norms.2.weight"));
        REQUIRE(m.is_overlaid("mtp_norm_e.weight"));
        REQUIRE(m.is_overlaid("eagle3_fc_fuse.weight"));
        REQUIRE(!m.is_overlaid("mtp_linear.weight"));
        REQUIRE(!m.is_overlaid("tok_embeddings.weight"));

        const SafetensorsRef fc = m.at("eagle3_fc_fuse.weight");
        REQUIRE(fc->dtype == "BF16");
        REQUIRE(fc->shape.size() == 2 && fc->shape[0] == 4 && fc->shape[1] == 24);
        REQUIRE(read_typed<std::uint16_t>(m, "eagle3_fc_fuse.weight") == fc_fuse);
        REQUIRE(read_typed<float>(m, "eagle3_tap_norms.0.weight") == tap0);
        REQUIRE(read_typed<float>(m, "eagle3_tap_norms.1.weight") == tap1);
        REQUIRE(read_typed<float>(m, "eagle3_tap_norms.2.weight") == tap2);
        REQUIRE(read_typed<float>(m, "mtp_norm_e.weight") == ov_b_norm_e);
        REQUIRE(read_typed<std::uint16_t>(m, "mtp_linear.weight") == base_mtp_lin);
        REQUIRE(read_typed<std::uint16_t>(m, "tok_embeddings.weight") == base_emb);
    }

    // 3. Error handling: missing file, empty path, directory, corrupt file all throw cleanly
    //    without mutating the base model.
    {
        SafetensorsModel m(base_path);

        auto expect_throw = [&](const std::filesystem::path& p) {
            bool threw = false;
            try {
                m.apply_overlay(p);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            REQUIRE(threw);
            REQUIRE(!m.has_overlay());
            REQUIRE(m.size() == 4);
            REQUIRE(m.files().size() == 1);
            REQUIRE(read_typed<float>(m, "mtp_norm_e.weight") == base_norm_e);
        };

        expect_throw(tmp_dir / "does_not_exist.safetensors");
        expect_throw(std::filesystem::path{});
        expect_throw(tmp_dir);

        const std::filesystem::path corrupt_path = tmp_dir / "corrupt.safetensors";
        {
            std::ofstream bad(corrupt_path, std::ios::binary | std::ios::trunc);
            const char junk[] = "\x10\x00\x00\x00\x00\x00\x00\x00not valid json!!";
            bad.write(junk, sizeof(junk) - 1);
        }
        expect_throw(corrupt_path);
    }

    // 4. Prefix guard rejects trunk keys (e.g. layers.*, lm_head.weight) without mutating state,
    //    and overlay_digest() tracks exact file content.
    {
        const std::filesystem::path trunk_ov_path = tmp_dir / "bad_trunk_overlay.safetensors";
        write_safetensors(trunk_ov_path, {
            {"mtp_norm_e.weight", "F32", {8}, to_bytes(ov_a_norm_e)},
            {"lm_head.weight", "BF16", {4, 8}, to_bytes(ov_a_mtp_lin)},
        });
        static constexpr std::array<std::string_view, 2> kMtpPrefixes{"mtp_", "eagle3_"};

        SafetensorsModel m_bad(base_path);
        bool threw = false;
        try {
            m_bad.apply_overlay(trunk_ov_path, kMtpPrefixes);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
        REQUIRE(!m_bad.has_overlay());
        REQUIRE(m_bad.overlay_digest() == 0);
        REQUIRE(m_bad.size() == 4);

        SafetensorsModel m_a(base_path);
        m_a.apply_overlay(ov_stock_path, kMtpPrefixes);
        SafetensorsModel m_b(base_path);
        m_b.apply_overlay(ov_eagle3_path, kMtpPrefixes);
        REQUIRE(m_a.overlay_digest() != 0);
        REQUIRE(m_b.overlay_digest() != 0);
        REQUIRE(m_a.overlay_digest() != m_b.overlay_digest());
    }

    std::cout << "PASS: SafetensorsModel::apply_overlay (override, insert, preserve, prefix guard, digest, error paths)\n";
    return 0;
}
