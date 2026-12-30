#include "video/shader_compiler.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <SPIRV/GlslangToSpv.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>

#include "core/log.h"

namespace br::shader {

namespace {
std::filesystem::path g_cache_dir;
std::mutex g_compile_mutex;
std::mutex g_mem_mutex;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_mem_cache;
std::atomic<bool> g_initialized{false};
std::atomic<int> g_fg_waiters{0};


struct PrecompileJob {
    std::string hlsl;
    std::string entry;
    Stage stage;
    uint64_t hash;
};
std::mutex g_pre_mutex;
std::condition_variable g_pre_cv;
std::deque<PrecompileJob> g_pre_queue;
std::unordered_set<uint64_t> g_pre_seen;
bool g_pre_started = false;

std::string PatchHlslForGlslang(const std::string& hlsl) {
    std::string out;
    out.reserve(hlsl.size() + 256);
    size_t pos = 0;
    const size_t n = hlsl.size();
    while (pos < n) {
        size_t eol = hlsl.find('\n', pos);
        if (eol == std::string::npos) eol = n;
        size_t line_len = eol - pos;
        // Fast replacement for "    <type> v<M> : ATTR<N>;" without std::regex overhead
        size_t attr_pos = hlsl.find(" : ATTR", pos);
        if (attr_pos != std::string::npos && attr_pos < eol) {
            size_t num_start = attr_pos + 7;
            size_t num_end = num_start;
            while (num_end < eol && hlsl[num_end] >= '0' && hlsl[num_end] <= '9') ++num_end;
            if (num_end > num_start && num_end < eol && hlsl[num_end] == ';') {
                size_t indent_end = pos;
                while (indent_end < attr_pos && (hlsl[indent_end] == ' ' || hlsl[indent_end] == '\t')) ++indent_end;
                out.append(hlsl, pos, indent_end - pos);
                out.append("[[vk::location(");
                out.append(hlsl, num_start, num_end - num_start);
                out.append(")]] ");
                out.append(hlsl, indent_end, line_len - (indent_end - pos));
            } else {
                out.append(hlsl, pos, line_len);
            }
        } else {
            out.append(hlsl, pos, line_len);
        }
        if (eol < n) out.push_back('\n');
        pos = eol + 1;
    }
    for (size_t p = 0; (p = out.find("1.#INF", p)) != std::string::npos; p += 20) {
        out.replace(p, 6, "asfloat(0x7F800000u)");
    }
    return out;
}

std::filesystem::path CacheFile(uint64_t hash) {
    char name[48];
    std::snprintf(name, sizeof(name), "br_%016llx_v%u.spv", (unsigned long long)hash, kCacheRevision);
    return g_cache_dir / name;
}

bool LoadCached(uint64_t hash, std::vector<uint32_t>& spirv) {
    {
        std::lock_guard<std::mutex> lk(g_mem_mutex);
        auto it = g_mem_cache.find(hash);
        if (it != g_mem_cache.end()) {
            spirv = it->second;
            return true;
        }
    }
    if (g_cache_dir.empty()) return false;
    std::ifstream in(CacheFile(hash), std::ios::binary | std::ios::ate);
    if (!in) return false;
    std::streamsize bytes = in.tellg();
    if (bytes < 20 || bytes > (16 << 20) || (bytes % 4) != 0) return false;
    spirv.resize(static_cast<size_t>(bytes) / 4);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(spirv.data()), bytes) || spirv[0] != 0x07230203u) return false;
    {
        std::lock_guard<std::mutex> lk(g_mem_mutex);
        g_mem_cache.emplace(hash, spirv);
    }
    return true;
}

void SaveCached(uint64_t hash, const std::vector<uint32_t>& spirv) {
    if (spirv.empty()) return;
    {
        std::lock_guard<std::mutex> lk(g_mem_mutex);
        g_mem_cache[hash] = spirv;
    }
    if (g_cache_dir.empty()) return;
    std::filesystem::path target = CacheFile(hash);
    std::vector<uint32_t> copy = spirv;
    // Write SPIR-V disk cache asynchronously so new shaders never stall the render thread on Android flash I/O
    std::thread([target = std::move(target), copy = std::move(copy)]() {
        std::filesystem::path tmp = target;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) return;
            out.write(reinterpret_cast<const char*>(copy.data()), static_cast<std::streamsize>(copy.size() * 4));
        }
        std::error_code ec;
        std::filesystem::rename(tmp, target, ec);
    }).detach();
}

bool CompileLocked(const std::string& hlsl, const char* entry, Stage stage, uint64_t hash,
                   std::vector<uint32_t>& spirv) {
    // Re-check RAM cache after acquiring compile lock in case another thread just finished it
    {
        std::lock_guard<std::mutex> mlk(g_mem_mutex);
        auto it = g_mem_cache.find(hash);
        if (it != g_mem_cache.end()) {
            spirv = it->second;
            return true;
        }
    }
    EShLanguage lang = (stage == Stage::Vertex)    ? EShLangVertex
                       : (stage == Stage::Compute) ? EShLangCompute
                                                   : EShLangFragment;
    std::string patched = (stage == Stage::Compute) ? hlsl : PatchHlslForGlslang(hlsl);
    const char* src = patched.c_str();

    glslang::TShader shader(lang);
    shader.setStrings(&src, 1);
    shader.setEntryPoint("main");
    shader.setSourceEntryPoint(entry);
    shader.setEnvInput(glslang::EShSourceHlsl, lang, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_1);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);
    shader.setHlslIoMapping(true);
    shader.setAutoMapBindings(true);
    shader.setAutoMapLocations(true);
    if (stage != Stage::Compute) {
        shader.setShiftBinding(glslang::EResUbo, kBindingConstants);
        shader.setShiftBinding(glslang::EResTexture, kBindingTextures);
        shader.setShiftBinding(glslang::EResSampler, kBindingSamplers);
    }

    auto flags = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl | EShMsgHlslOffsets);
    if (!shader.parse(GetDefaultResources(), 100, false, flags)) {
        LOGE("shader: parse failed (%s): %s", entry, shader.getInfoLog());
        return false;
    }
    glslang::TProgram prog;
    prog.addShader(&shader);
    if (!prog.link(flags) || !prog.mapIO()) {
        LOGE("shader: link failed (%s): %s", entry, prog.getInfoLog());
        return false;
    }

    glslang::SpvOptions opts;
    opts.disableOptimizer = true;
    opts.validate = false;
    spirv.clear();
    glslang::GlslangToSpv(*prog.getIntermediate(lang), spirv, &opts);
    if (spirv.empty()) return false;
    SaveCached(hash, spirv);
    return true;
}

void PrecompileWorker() {
    std::vector<uint32_t> spirv;
    for (;;) {
        PrecompileJob job;
        {
            std::unique_lock<std::mutex> lk(g_pre_mutex);
            g_pre_cv.wait(lk, [] { return !g_pre_queue.empty(); });
            job = std::move(g_pre_queue.front());
            g_pre_queue.pop_front();
        }
        if (!g_initialized.load(std::memory_order_acquire)) continue;
        // Back off immediately whenever the render thread needs glslang so background pre-warming
        // never blocks foreground shader compilation or steals mobile CPU cycles during heavy frames.
        while (g_fg_waiters.load(std::memory_order_acquire) > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!LoadCached(job.hash, spirv)) {
            std::lock_guard<std::mutex> lk(g_compile_mutex);
            CompileLocked(job.hlsl, job.entry.c_str(), job.stage, job.hash, spirv);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
}
}  // namespace

void Init(const std::filesystem::path& cache_dir) {
    std::lock_guard<std::mutex> lk(g_compile_mutex);
    glslang::InitializeProcess();
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    g_cache_dir = ec ? std::filesystem::path() : cache_dir;
    g_initialized.store(true, std::memory_order_release);
    LOGI("shader: SPIR-V disk cache at %s", g_cache_dir.string().c_str());
}

bool ReadCached(uint64_t hash, std::vector<uint32_t>& spirv) {
    return LoadCached(hash, spirv);
}

void PrecompileAsync(std::string hlsl, const char* entry, Stage stage, uint64_t hash) {
    if (!g_initialized.load(std::memory_order_acquire) || hlsl.empty()) return;
    {
        std::lock_guard<std::mutex> lk(g_mem_mutex);
        if (g_mem_cache.find(hash) != g_mem_cache.end()) return;
    }
    std::lock_guard<std::mutex> lk(g_pre_mutex);
    if (!g_pre_seen.insert(hash).second) return;
    if (g_pre_queue.size() >= 128) return;
    g_pre_queue.push_back({std::move(hlsl), entry ? entry : "main", stage, hash});
    if (!g_pre_started) {
        g_pre_started = true;
        std::thread(PrecompileWorker).detach();
    }
    g_pre_cv.notify_one();
}

bool Compile(const std::string& hlsl, const char* entry, Stage stage, uint64_t hash, std::vector<uint32_t>& spirv) {
    if (LoadCached(hash, spirv)) return true;

    g_fg_waiters.fetch_add(1, std::memory_order_acq_rel);
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(g_compile_mutex);
        ok = CompileLocked(hlsl, entry, stage, hash, spirv);
    }
    g_fg_waiters.fetch_sub(1, std::memory_order_acq_rel);
    return ok;
}

}  // namespace br::shader
