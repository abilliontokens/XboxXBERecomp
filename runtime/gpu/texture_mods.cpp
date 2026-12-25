#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <bcrypt.h>
#include <wrl/client.h>
#else
#include "app/image_decode.h"
#include "app/app.h"
#include "core/sha256.h"
#endif
#include "gpu/texture_mods.h"
#include "core/log.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace gpu::mods {
#if defined(_WIN32)
using Microsoft::WRL::ComPtr;
#endif
namespace {
std::unordered_map<std::string, std::vector<std::string>> names;
std::unordered_map<std::string, std::filesystem::path> files;
std::unordered_set<std::string> reported, failed;
bool initialized = false;

std::string Lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return s;
}
bool SafeName(const std::string& s) {
    return !s.empty() && s != "." && s != ".." &&
        s.find_first_of("/\\:*?\"<>|\t\r\n") == std::string::npos;
}
void ReadMap(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t tab = line.find('\t');
        if (tab != 64) continue;
        auto hash = line.substr(0, tab), name = line.substr(tab + 1);
        if (!SafeName(name) || hash.find_first_not_of("0123456789abcdef") != std::string::npos) continue;
        name = Lower(name);
        if (!files.count(name)) continue;
        auto& aliases = names[hash];
        if (std::find(aliases.begin(), aliases.end(), name) == aliases.end()) aliases.push_back(name);
    }
}
void Init() {
    if (initialized) return;
    initialized = true;
    #if defined(_WIN32)
    wchar_t exe[32768];
    DWORD n = GetModuleFileNameW(nullptr, exe, DWORD(std::size(exe)));
    if (!n || n >= std::size(exe)) return;
    const auto base = std::filesystem::path(exe).parent_path();
    #else
    const auto base = app::ExeDir();
    #endif
    std::vector<std::filesystem::path> maps;
    size_t packs = 0, duplicates = 0;
    // Preferred layout: textures/<any pack name>/*.png. Legacy mods packs also work.
    // Root order then case-folded pack name defines priority; first file wins.
    for (const auto& parent : {base / "textures", base / "mods"}) {
        std::error_code ec;
        if (std::filesystem::exists(parent / "disabled.txt", ec)) continue;
        maps.push_back(parent / "texture-map.tsv");
        std::vector<std::filesystem::path> folders;
        std::filesystem::directory_iterator it(parent, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code fileEc;
            if (it->is_directory(fileEc)) folders.push_back(it->path());
        }
        std::sort(folders.begin(), folders.end(), [](const auto& a, const auto& b) {
            auto al = a.filename().native(), bl = b.filename().native();
            for (auto& c : al) if (c >= L'A' && c <= L'Z') c += L'a' - L'A';
            for (auto& c : bl) if (c >= L'A' && c <= L'Z') c += L'a' - L'A';
            return al == bl ? a.native() < b.native() : al < bl;
        });
        for (const auto& pack : folders) {
            if (std::filesystem::exists(pack / "disabled.txt", ec)) continue;
            ++packs;
            maps.push_back(pack / "texture-map.tsv");
            for (const auto& dir : {pack, pack / "textures"}) {
                std::vector<std::filesystem::path> images;
                std::filesystem::directory_iterator imagesIt(dir, ec);
                for (; !ec && imagesIt != end; imagesIt.increment(ec)) {
                    std::error_code fileEc;
                    if (!imagesIt->is_regular_file(fileEc)) continue;
                    auto extension = imagesIt->path().extension().native();
                    for (auto& c : extension) if (c >= L'A' && c <= L'Z') c += L'a' - L'A';
                    if (Lower(imagesIt->path().extension().string()) == ".png") images.push_back(imagesIt->path());
                }
                std::sort(images.begin(), images.end());
                for (const auto& path : images) {
                    try {
                        auto name = path.stem().string();
                        if (SafeName(name) && !files.emplace(Lower(name), path).second) ++duplicates;
                    } catch (const std::filesystem::filesystem_error&) {
                        LOGW("texture-mods: skipped a PNG with a non-asset filename");
                    }
                }
            }
        }
    }
    if (files.empty()) {
        LOGI("texture-mods: no PNG replacements in textures/<pack> or mods/<pack>");
        return;
    }
    for (const auto& map : maps) ReadMap(map);
    LOGI("texture-mods: flexible packs v2: %zu enabled pack folders, %zu PNG files, %zu mapped fingerprints", packs, files.size(), names.size());
    if (duplicates) LOGW("texture-mods: %zu duplicate filenames; textures root then alphabetical pack order wins", duplicates);
    if (names.empty()) LOGW("texture-mods: missing/empty texture-map.tsv or no matching PNG filenames");
}

std::string Fingerprint(const TextureDesc& d, const FormatInfo& fi, const std::vector<uint8_t>& base) {
    // Version 1 canonical input: LE uint32 Host, width, height; decoded base bytes.
    std::array<uint32_t,3> header{uint32_t(fi.host), d.width, d.height};
    #if defined(_WIN32)
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    std::array<unsigned char,32> digest{};
    NTSTATUS status = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
    if (status >= 0) status = BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0);
    if (status >= 0) status = BCryptHashData(hash, reinterpret_cast<PUCHAR>(header.data()), sizeof(header), 0);
    if (status >= 0) status = BCryptHashData(hash, const_cast<PUCHAR>(base.data()), ULONG(base.size()), 0);
    if (status >= 0) status = BCryptFinishHash(hash, digest.data(), ULONG(digest.size()), 0);
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    if (status < 0) return {};
    #else
    core::Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(header.data()), sizeof(header));
    hash.Update(base.data(), base.size());
    const auto digest = hash.Finish();
    #endif
    std::ostringstream out;
    for (auto b : digest) out << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    return out.str();
}

std::shared_ptr<Image> ReadPng(const std::filesystem::path& path, const TextureDesc& d) {
    #if defined(_WIN32)
    // Balance only successful COM initialization; a pre-existing apartment is fine.
    HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    struct ComScope { HRESULT hr; ~ComScope() { if (SUCCEEDED(hr)) CoUninitialize(); } } scope{init};
    ComPtr<IWICImagingFactory> wic;
    ComPtr<IWICBitmapDecoder> decoder;
    ComPtr<IWICBitmapFrameDecode> frame;
    ComPtr<IWICFormatConverter> converter;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic));
    if (SUCCEEDED(hr)) hr = wic->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &decoder);
    GUID container{};
    if (SUCCEEDED(hr)) hr = decoder->GetContainerFormat(&container);
    if (SUCCEEDED(hr) && container != GUID_ContainerFormatPng) return {};
    if (SUCCEEDED(hr)) hr = decoder->GetFrame(0, &frame);
    UINT w = 0, h = 0;
    if (SUCCEEDED(hr)) hr = frame->GetSize(&w, &h);
    if (FAILED(hr) || !w || !h || w > 4096 || h > 4096 ||
        uint64_t(w)*d.height != uint64_t(h)*d.width) return {};
    if (SUCCEEDED(hr)) hr = wic->CreateFormatConverter(&converter);
    if (SUCCEEDED(hr)) hr = converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA,
        WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom);
    auto result = std::make_shared<Image>();
    result->width = w; result->height = h;
    result->levels.emplace_back(size_t(w)*h*4);
    if (SUCCEEDED(hr)) hr = converter->CopyPixels(nullptr, w*4, UINT(result->levels[0].size()), result->levels[0].data());
    if (FAILED(hr)) return {};
    #else
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> rgba;
    if (!app::DecodePng(path, rgba, w, h, 4096) || !w || !h || w > 4096 || h > 4096 ||
        uint64_t(w)*d.height != uint64_t(h)*d.width) return {};
    auto result = std::make_shared<Image>();
    result->width = w; result->height = h;
    // The Vulkan uploader and Windows WIC path share straight BGRA8 rows.
    for (size_t i=0; i<rgba.size(); i+=4) std::swap(rgba[i], rgba[i+2]);
    result->levels.push_back(std::move(rgba));
    #endif
    // Extracted/editor PNGs are flipped relative to the guest's texture rows.
    auto& base = result->levels[0];
    for (uint32_t y=0; y<h/2; ++y)
        for (uint32_t x=0; x<w*4; ++x) std::swap(base[size_t(y)*w*4+x], base[size_t(h-1-y)*w*4+x]);
    // Preserve no-mipmap textures. Otherwise extend the chain at the replacement size.
    while (d.levels > 1 && (w > 1 || h > 1)) {
        uint32_t nw=std::max(1u,w/2), nh=std::max(1u,h/2);
        std::vector<uint8_t> next(size_t(nw)*nh*4);
        const auto& prev=result->levels.back();
        for (uint32_t y=0;y<nh;++y) for (uint32_t x=0;x<nw;++x) for (uint32_t c=0;c<4;++c) {
            unsigned sum=0, count=0;
            // Area box includes odd-size edges; channels stay straight (alpha may be specular).
            for (uint32_t sy=y*h/nh;sy<(y+1)*h/nh;++sy)
                for (uint32_t sx=x*w/nw;sx<(x+1)*w/nw;++sx) { sum+=prev[(size_t(sy)*w+sx)*4+c]; ++count; }
            next[(size_t(y)*nw+x)*4+c]=uint8_t((sum+count/2)/count);
        }
        result->levels.push_back(std::move(next)); w=nw; h=nh;
    }
    return result;
}
}
bool Enabled() { Init(); return !names.empty(); }
std::shared_ptr<Image> Find(const TextureDesc& d, const FormatInfo& fi, const std::vector<uint8_t>& base) {
    Init();
    if (names.empty() || d.cube || d.depth != 1 || fi.depth ||
        (fi.host != Host::BGRA8 && fi.host != Host::BC1 && fi.host != Host::BC2)) return {};
    auto key=Fingerprint(d,fi,base);
    auto it=names.find(key);
    static const bool diagnostic = std::getenv("XBE_TEXTURE_MOD_DIAGNOSTICS") != nullptr;
    if (diagnostic && reported.size() < 100 && it == names.end() && reported.insert(key).second)
        LOGI("texture-mods: unmatched host=%u %ux%u key=%s",unsigned(fi.host),d.width,d.height,key.c_str());
    if (it==names.end() || failed.count(key)) return {};
    if (it->second.size()!=1) {
        if (reported.insert(key).second) LOGW("texture-mods: ambiguous identical originals (%zu replacement files); using original", it->second.size());
        return {};
    }
    const auto& name=it->second.front();
    auto image=ReadPng(files.at(name),d);
    if (!image) {
        failed.insert(key);
        LOGW("texture-mods: invalid PNG, dimensions, or aspect ratio for %s; using original",name.c_str());
    } else if (reported.insert(key).second) {
        LOGI("texture-mods: replaced %s (%ux%u -> %ux%u, %zu levels)",name.c_str(),d.width,d.height,image->width,image->height,image->levels.size());
    }
    return image;
}
}
