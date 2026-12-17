#include "text/image_processor.h"

#include <cstdlib>
#include <cstddef>

namespace {
constexpr std::size_t kMaxDecoderAllocation = 256ULL << 20;
constexpr std::size_t kMaxDecoderBytes      = 512ULL << 20;
thread_local std::size_t decoder_bytes      = 0;

struct alignas(std::max_align_t) ImageAllocation {
    std::size_t bytes;
};

void* image_realloc(void* ptr, std::size_t bytes) {
    if (bytes > kMaxDecoderAllocation || bytes > kMaxDecoderBytes - decoder_bytes) return nullptr;
    auto* old           = ptr ? static_cast<ImageAllocation*>(ptr) - 1 : nullptr;
    const auto previous = old ? old->bytes : 0;
    auto* next          = static_cast<ImageAllocation*>(std::realloc(old, sizeof(ImageAllocation) + bytes));
    if (!next) return nullptr;
    next->bytes   = bytes;
    decoder_bytes = decoder_bytes - previous + bytes;
    return next + 1;
}
void* image_malloc(std::size_t bytes) { return image_realloc(nullptr, bytes); }
void image_free(void* ptr) {
    if (!ptr) return;
    auto* allocation = static_cast<ImageAllocation*>(ptr) - 1;
    decoder_bytes -= allocation->bytes;
    std::free(allocation);
}
}  // namespace

#define STBI_MALLOC(n) image_malloc(n)
#define STBI_REALLOC(p, n) image_realloc(p, n)
#define STBI_FREE(p) image_free(p)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace chonkengine::text {
namespace {

inline uint16_t float_to_bf16_rn(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb           = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

uint64_t hash_bytes_fnv1a(const uint8_t* data, std::size_t size) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(size);
    h *= 1099511628211ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

int32_t python_round(double v) noexcept {
    return static_cast<int32_t>(std::rint(v));
}

std::vector<uint8_t> base64_decode(std::string_view input, std::size_t max_bytes) {
    static constexpr std::array<int8_t, 256> kTable = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = static_cast<int8_t>(26 + c - 'a');
        for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = static_cast<int8_t>(52 + c - '0');
        t[static_cast<std::size_t>('+')] = 62;
        t[static_cast<std::size_t>('/')] = 63;
        t[static_cast<std::size_t>('-')] = 62;
        t[static_cast<std::size_t>('_')] = 63;
        return t;
    }();

    std::vector<uint8_t> out;
    out.reserve(std::min(max_bytes, (input.size() / 4) * 3 + 3));
    uint32_t buf = 0;
    int bits     = 0;
    int padding  = 0;
    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        if (ch == '=') {
            if (++padding > 2) throw std::invalid_argument("invalid base64 padding");
            continue;
        }
        if (padding) throw std::invalid_argument("unexpected data after base64 padding");
        const int8_t val = kTable[ch];
        if (val < 0) throw std::invalid_argument("invalid base64 character in image data URI");
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_bytes) {
                throw std::invalid_argument("decoded image exceeds maximum size limit");
            }
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    if (bits == 6 || (padding && !((bits == 2 && padding == 1) || (bits == 4 && padding == 2)))) {
        throw std::invalid_argument("incomplete base64 image data");
    }
    if (out.empty()) throw std::invalid_argument("empty image data URI payload");
    return out;
}

bool is_webp_header(const uint8_t* data, std::size_t size) noexcept {
    return size >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0;
}

bool decode_webp_rgba(const uint8_t* data, std::size_t size, std::vector<uint8_t>& rgba_out,
                      int32_t& w_out, int32_t& h_out) {
    using DecodeFn = uint8_t* (*)(const uint8_t*, std::size_t, int*, int*);
    using FreeFn   = void (*)(void*);
    struct WebpApi {
        DecodeFn decode = nullptr;
        FreeFn free_fn  = nullptr;
        WebpApi() {
            for (const char* lib : {"libwebp.so.7", "libwebp.so", "libwebp.dylib"}) {
                void* h = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
                if (!h) continue;
                decode  = reinterpret_cast<DecodeFn>(dlsym(h, "WebPDecodeRGBA"));
                free_fn = reinterpret_cast<FreeFn>(dlsym(h, "WebPFree"));
                if (decode) break;
            }
        }
    };
    static const WebpApi api;
    if (!api.decode) return false;
    int w = 0, h = 0;
    uint8_t* px = api.decode(data, size, &w, &h);
    if (!px || w <= 0 || h <= 0) {
        if (px && api.free_fn) api.free_fn(px);
        else if (px) std::free(px);
        return false;
    }
    const std::size_t nbytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u;
    rgba_out.assign(px, px + nbytes);
    if (api.free_fn) api.free_fn(px);
    else std::free(px);
    w_out = w;
    h_out = h;
    return true;
}

// Composite RGBA onto white background (matching mistral-common _convert_to_rgb).
std::vector<uint8_t> rgba_to_rgb_white(const uint8_t* rgba, int32_t w, int32_t h) {
    const std::size_t npix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<uint8_t> rgb(npix * 3u);
    for (std::size_t i = 0; i < npix; ++i) {
        const uint32_t a = rgba[i * 4u + 3u];
        if (a == 255u) {
            rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
            rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
            rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
        } else {
            const uint32_t inv = 255u - a;
            for (int c = 0; c < 3; ++c) {
                rgb[i * 3u + static_cast<std::size_t>(c)] =
                    static_cast<uint8_t>((rgba[i * 4u + static_cast<std::size_t>(c)] * a + 255u * inv + 127u) / 255u);
            }
        }
    }
    return rgb;
}

// Exact OpenCV INTER_AREA resampling in float32 (separable 1D box/area integration for downscaling
// and OpenCV's area-upscale bilinear weights when dst > src).
void resize_area_1d(const float* src, int32_t src_len, int32_t src_stride,
                    float* dst, int32_t dst_len, int32_t dst_stride, int32_t channels) {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    if (src_len == dst_len) {
        for (int32_t i = 0; i < dst_len; ++i) {
            for (int32_t c = 0; c < channels; ++c) {
                dst[i * dst_stride + c] = src[i * src_stride + c];
            }
        }
        return;
    }
    if (scale >= 1.0) {
        // Downscale: exact box integration over [fx0, fx1).
        const double inv_scale = 1.0 / scale;
        for (int32_t dx = 0; dx < dst_len; ++dx) {
            const double fx0 = static_cast<double>(dx) * scale;
            const double fx1 = static_cast<double>(dx + 1) * scale;
            int32_t sx0      = static_cast<int32_t>(std::floor(fx0));
            int32_t sx1      = static_cast<int32_t>(std::ceil(fx1));
            sx0              = std::clamp(sx0, 0, src_len - 1);
            sx1              = std::clamp(sx1, sx0 + 1, src_len);

            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int32_t sx = sx0; sx < sx1; ++sx) {
                const double lo = std::max(fx0, static_cast<double>(sx));
                const double hi = std::min(fx1, static_cast<double>(sx + 1));
                const float w   = static_cast<float>((hi - lo) * inv_scale);
                for (int32_t c = 0; c < channels; ++c) {
                    acc[c] += src[sx * src_stride + c] * w;
                }
            }
            for (int32_t c = 0; c < channels; ++c) {
                dst[dx * dst_stride + c] = acc[c];
            }
        }
    } else {
        // Upscale: OpenCV INTER_AREA upscale weights.
        const double inv_scale = static_cast<double>(dst_len) / static_cast<double>(src_len);
        for (int32_t dx = 0; dx < dst_len; ++dx) {
            int32_t sx = static_cast<int32_t>(std::floor(static_cast<double>(dx) * scale));
            double fx  = static_cast<double>(dx + 1) - static_cast<double>(sx + 1) * inv_scale;
            fx         = fx <= 0.0 ? 0.0 : fx - std::floor(fx);
            if (sx < 0) {
                sx = 0;
                fx = 0.0;
            }
            int32_t sx1 = sx + 1;
            if (sx1 >= src_len) {
                sx  = src_len - 1;
                sx1 = src_len - 1;
                fx  = 0.0;
            }
            const float w1 = static_cast<float>(fx);
            const float w0 = 1.0f - w1;
            for (int32_t c = 0; c < channels; ++c) {
                dst[dx * dst_stride + c] =
                    src[sx * src_stride + c] * w0 + src[sx1 * src_stride + c] * w1;
            }
        }
    }
}

std::vector<float> resize_rgb_area_f32(const uint8_t* rgb, int32_t src_h, int32_t src_w,
                                       int32_t dst_h, int32_t dst_w) {
    std::vector<float> src_f(static_cast<std::size_t>(src_h) * static_cast<std::size_t>(src_w) * 3u);
    for (std::size_t i = 0; i < src_f.size(); ++i) src_f[i] = static_cast<float>(rgb[i]);

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3].
    std::vector<float> tmp(static_cast<std::size_t>(src_h) * static_cast<std::size_t>(dst_w) * 3u);
    for (int32_t y = 0; y < src_h; ++y) {
        resize_area_1d(src_f.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(src_w) * 3u,
                       src_w, 3,
                       tmp.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) * 3u,
                       dst_w, 3, 3);
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3].
    std::vector<float> dst(static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u);
    const int32_t row_stride = dst_w * 3;
    for (int32_t x = 0; x < dst_w; ++x) {
        resize_area_1d(tmp.data() + x * 3, src_h, row_stride, dst.data() + x * 3, dst_h, row_stride, 3);
    }
    return dst;
}

// Pack resized float32 RGB [dst_h, dst_w, 3] (values in [0, 255]) into Pixtral patch_conv input
// layout: [grid_h * grid_w, 3 * 14 * 14 = 588] BF16, matching pack_image_patches in pixtral.py:
//   patch (r, c), element (ch, py, px) -> norm = (px_f32 / 255.0 - mean[ch]) / std[ch]
std::vector<uint16_t> pack_pixtral_patches_bf16(const float* rgb_f32, int32_t dst_h, int32_t dst_w) {
    constexpr int32_t kP = vision_dims::kVisionPatchSize;  // 14
    const int32_t grid_h = dst_h / kP;
    const int32_t grid_w = dst_w / kP;
    std::vector<uint16_t> out(static_cast<std::size_t>(grid_h) * static_cast<std::size_t>(grid_w) *
                              static_cast<std::size_t>(vision_dims::kVisionPatchDim));

    for (int32_t pr = 0; pr < grid_h; ++pr) {
        for (int32_t pc = 0; pc < grid_w; ++pc) {
            uint16_t* dst_row = out.data() +
                                (static_cast<std::size_t>(pr) * static_cast<std::size_t>(grid_w) +
                                 static_cast<std::size_t>(pc)) *
                                    static_cast<std::size_t>(vision_dims::kVisionPatchDim);
            for (int32_t ch = 0; ch < 3; ++ch) {
                const float inv_255_std = 1.0f / (255.0f * vision_dims::kClipStd[ch]);
                const float bias        = -vision_dims::kClipMean[ch] / vision_dims::kClipStd[ch];
                for (int32_t py = 0; py < kP; ++py) {
                    const int32_t sy = pr * kP + py;
                    for (int32_t px = 0; px < kP; ++px) {
                        const int32_t sx = pc * kP + px;
                        const float v =
                            rgb_f32[(static_cast<std::size_t>(sy) * static_cast<std::size_t>(dst_w) +
                                     static_cast<std::size_t>(sx)) *
                                        3u +
                                    static_cast<std::size_t>(ch)];
                        const float norm = v * inv_255_std + bias;
                        const std::size_t idx =
                            (static_cast<std::size_t>(ch) * static_cast<std::size_t>(kP) +
                             static_cast<std::size_t>(py)) *
                                static_cast<std::size_t>(kP) +
                            static_cast<std::size_t>(px);
                        dst_row[idx] = float_to_bf16_rn(norm);
                    }
                }
            }
        }
    }
    return out;
}

}  // namespace

PixtralGrid pixtral_image_grid(int32_t height, int32_t width, int32_t max_image_size,
                               int32_t patch_size, int32_t merge_size) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("image dimensions must be positive");
    }
    int32_t w          = width;
    int32_t h          = height;
    const double ratio = std::max(static_cast<double>(h) / static_cast<double>(max_image_size),
                                  static_cast<double>(w) / static_cast<double>(max_image_size));
    if (ratio > 1.0) {
        w = std::max<int32_t>(python_round(static_cast<double>(w) / ratio), 1);
        h = std::max<int32_t>(python_round(static_cast<double>(h) / ratio), 1);
    }
    const int32_t stride = patch_size * merge_size;
    const int32_t w_tok  = (w - 1) / stride + 1;
    const int32_t h_tok  = (h - 1) / stride + 1;
    return PixtralGrid{
        .width_tokens  = w_tok,
        .height_tokens = h_tok,
        .resized_w     = w_tok * stride,
        .resized_h     = h_tok * stride,
    };
}

std::vector<uint16_t> replay_image_patches(const ProcessedImage& image) {
    const int32_t dst_h = image.grid_h * vision_dims::kVisionPatchSize;
    const int32_t dst_w = image.grid_w * vision_dims::kVisionPatchSize;
    if (image.resized_rgb.size() !=
        static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w) * 3u) {
        throw std::invalid_argument("replay_image_patches: missing resized_rgb buffer");
    }
    std::vector<float> f32(image.resized_rgb.size());
    for (std::size_t i = 0; i < image.resized_rgb.size(); ++i) {
        f32[i] = static_cast<float>(image.resized_rgb[i]);
    }
    return pack_pixtral_patches_bf16(f32.data(), dst_h, dst_w);
}

ProcessedImage process_image_bytes(const uint8_t* data, std::size_t size,
                                   const ImageProcessOptions& options) {
    if (!data || size == 0) throw std::invalid_argument("empty image data");
    if (size > options.max_encoded_bytes) {
        throw std::invalid_argument("encoded image exceeds maximum allowed size");
    }

    int32_t src_w = 0, src_h = 0;
    std::vector<uint8_t> rgb;

    if (is_webp_header(data, size)) {
        std::vector<uint8_t> rgba;
        if (!decode_webp_rgba(data, size, rgba, src_w, src_h)) {
            throw std::invalid_argument("WebP decoding failed (libwebp unavailable or corrupt)");
        }
        rgb = rgba_to_rgb_white(rgba.data(), src_w, src_h);
    } else {
        int w = 0, h = 0, comp = 0;
        if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp) || w <= 0 || h <= 0) {
            throw std::invalid_argument("unsupported or corrupt image format");
        }
        if (static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > 64ULL * 1024ULL * 1024ULL) {
            throw std::invalid_argument("image exceeds 64 megapixel safety limit");
        }
        uint8_t* rgba_raw = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 4);
        if (!rgba_raw) {
            throw std::invalid_argument(std::string("failed to decode image: ") +
                                        (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
        }
        struct StbiGuard {
            uint8_t* p;
            ~StbiGuard() { stbi_image_free(p); }
        } guard{rgba_raw};
        src_w = w;
        src_h = h;
        rgb   = rgba_to_rgb_white(rgba_raw, src_w, src_h);
    }

    const PixtralGrid grid =
        pixtral_image_grid(src_h, src_w, options.max_image_size, options.patch_size, options.merge_size);
    const std::vector<float> resized_f32 =
        resize_rgb_area_f32(rgb.data(), src_h, src_w, grid.resized_h, grid.resized_w);

    ProcessedImage out;
    out.grid_h       = grid.height_tokens * options.merge_size;
    out.grid_w       = grid.width_tokens * options.merge_size;
    out.patches_bf16 = pack_pixtral_patches_bf16(resized_f32.data(), grid.resized_h, grid.resized_w);
    out.resized_rgb.resize(resized_f32.size());
    for (std::size_t i = 0; i < resized_f32.size(); ++i) {
        const float clamped = std::clamp(resized_f32[i], 0.0f, 255.0f);
        out.resized_rgb[i]  = static_cast<uint8_t>(std::lround(clamped));
    }
    out.content_hash = hash_bytes_fnv1a(data, size);
    return out;
}

ProcessedImage process_image_url(std::string_view url, const ImageProcessOptions& options) {
    if (!url.starts_with("data:")) {
        throw std::invalid_argument("only data:image/...;base64,... image URIs are supported");
    }
    const std::size_t comma = url.find(',');
    if (comma == std::string_view::npos) {
        throw std::invalid_argument("malformed image data URI (missing comma)");
    }
    const std::string_view meta = url.substr(0, comma);
    if (meta.find(";base64") == std::string_view::npos) {
        throw std::invalid_argument("image data URI must be base64-encoded");
    }
    const std::vector<uint8_t> bytes = base64_decode(url.substr(comma + 1), options.max_encoded_bytes);
    return process_image_bytes(bytes.data(), bytes.size(), options);
}

}  // namespace chonkengine::text
