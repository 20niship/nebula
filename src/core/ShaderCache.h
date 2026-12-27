#pragma once
// 実行時に shaderc でコンパイルした SPIR-V のディスクキャッシュ。
// MPM の P2G/G2P/グリッド更新は機能フラグの define ごとに実行時コンパイルするので、起動のたびに数百 ms かかる。
// キー = ソース + define + SHADER_SRC_DIR の全 .glsl の内容 + shaderc の版。どれかが変われば別のキーになる (古い結果は使われない)。
// 置き場: $NEBULA_SHADER_CACHE_DIR、無ければ $XDG_CACHE_HOME/nebula/spv、無ければ ~/.cache/nebula/spv。NEBULA_SHADER_CACHE=0 で無効
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <shaderc/shaderc.hpp>
#include <string>
#include <utility>
#include <vector>

namespace nebula::detail {

// shaderc 本体の版は実行時に取れないので、CMake がライブラリ内容のハッシュを渡す
#ifndef NEBULA_SHADERC_ID
#define NEBULA_SHADERC_ID "unknown"
#endif


inline void shaderCacheFnv(uint64_t& h, const std::string& s, uint64_t prime = 1099511628211ull) {
  for(unsigned char c : s) {
    h ^= c;
    h *= prime;
  }
  h ^= 0xFFu; // 区切り
  h *= prime;
}

// SHADER_SRC_DIR 以下の *.glsl の内容 (include される共通部分)。プロセス内で 1 回だけ読む
inline const std::string& shaderCacheIncludesDigest(const std::string& dir) {
  static std::string digest;
  static bool done = false;
  if(done) return digest;
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for(const auto& e : std::filesystem::recursive_directory_iterator(dir, ec))
    if(e.path().extension() == ".glsl") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  uint64_t a = 1469598103934665603ull, b = 0x9E3779B97F4A7C15ull;
  for(const auto& f : files) {
    std::ifstream in(f);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    shaderCacheFnv(a, f.lexically_relative(dir).generic_string());
    shaderCacheFnv(a, text);
    shaderCacheFnv(b, text, 1099511628211ull ^ 0x5bd1e995ull);
  }
  char buf[40];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", (unsigned long long)a, (unsigned long long)b);
  digest = buf;
  done   = true;
  return digest;
}

inline unsigned long shaderCacheProcessId() {
#ifdef _WIN32
  return static_cast<unsigned long>(_getpid());
#else
  return static_cast<unsigned long>(::getpid());
#endif
}

inline bool shaderCacheEnabled() {
  const char* e = std::getenv("NEBULA_SHADER_CACHE");
  return !(e && e[0] == '0');
}

inline std::filesystem::path shaderCacheDir() {
  if(const char* d = std::getenv("NEBULA_SHADER_CACHE_DIR")) return d;
  if(const char* x = std::getenv("XDG_CACHE_HOME")) return std::filesystem::path(x) / "nebula" / "spv";
  if(const char* h = std::getenv("HOME")) return std::filesystem::path(h) / ".cache" / "nebula" / "spv";
  return {};
}

inline std::string shaderCacheKey(const std::string& srcDir, const std::string& name, const std::string& source, const std::vector<std::pair<std::string, std::string>>& defines, int kind) {
  uint32_t ver = 0, rev = 0;
  shaderc_get_spv_version(&ver, &rev);
  uint64_t a = 1469598103934665603ull, b = 0x9E3779B97F4A7C15ull;
  const std::string& inc = shaderCacheIncludesDigest(srcDir);
  for(uint64_t* h : {&a, &b}) {
    const uint64_t prime = h == &a ? 1099511628211ull : (1099511628211ull ^ 0x5bd1e995ull);
    shaderCacheFnv(*h, name, prime);
    shaderCacheFnv(*h, source, prime);
    shaderCacheFnv(*h, inc, prime);
    shaderCacheFnv(*h, std::to_string(kind) + ":" + std::to_string(ver) + ":" + std::to_string(rev) + ":" NEBULA_SHADERC_ID ":perf:vk1.2", prime);
    for(const auto& [n, v] : defines) {
      shaderCacheFnv(*h, n, prime);
      shaderCacheFnv(*h, v, prime);
    }
  }
  char buf[40];
  std::snprintf(buf, sizeof buf, "%016llx%016llx", (unsigned long long)a, (unsigned long long)b);
  return buf;
}

inline bool shaderCacheLoad(const std::string& k, std::vector<uint32_t>& out) {
  if(!shaderCacheEnabled()) return false;
  const auto d = shaderCacheDir();
  if(d.empty()) return false;
  std::ifstream in(d / (k + ".spv"), std::ios::binary | std::ios::ate);
  if(!in) return false;
  const std::streamsize n = in.tellg();
  if(n < 20 || n % 4 != 0) return false; // SPIR-V のヘッダは 5 語
  out.resize(size_t(n) / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(out.data()), n);
  return bool(in) && out[0] == 0x07230203u; // SPIR-V の magic。壊れたファイルは使わずに作り直す
}

inline void shaderCacheStore(const std::string& k, const std::vector<uint32_t>& spirv) {
  if(!shaderCacheEnabled()) return;
  const auto d = shaderCacheDir();
  if(d.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(d, ec);
  const auto tmp = d / (k + ".tmp" + std::to_string(shaderCacheProcessId()) + "." + std::to_string(reinterpret_cast<uintptr_t>(&spirv)));
  {
    std::ofstream out(tmp, std::ios::binary);
    if(!out) return;
    out.write(reinterpret_cast<const char*>(spirv.data()), std::streamsize(spirv.size() * 4));
  }
  std::filesystem::rename(tmp, d / (k + ".spv"), ec);
  if(ec) std::filesystem::remove(tmp, ec);
}

} // namespace nebula::detail
