// gpuperf_preload.cpp — LD_PRELOAD tracer for GPU timeline sampling with CPU callchains.
//
// On every kernel-launch / memcpy / memset API call (runtime or driver), captures the
// CPU backtrace and records correlationId -> stack. CUPTI activity records give the
// GPU-side execution intervals (start/end in ns) with the same correlationId.
// At exit everything is dumped to $GPUPERF_OUT (default ./gperf.data/) as JSONL,
// which the `gpuperf` CLI turns into perf-style sampled reports and flamegraphs.
//
// Build example: g++ -O2 -g -fPIC -shared -std=c++17 ... -o libgpuperf.so

#include <cupti.h>

#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpuperf_coz {  // online causal profiling, gpuperf_coz.cpp
void init();
void dump(const std::string& prefix);
void onCallback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                const CUpti_CallbackData* cb);
void onActivity(const char* name, uint32_t streamId, uint64_t start, uint64_t end);
bool isInjecting();
bool isEnabled();
}  // namespace gpuperf_coz

namespace {

constexpr int kMaxFrames = 64;
constexpr int kMaxPythonFrames = 64;

// Deliberately opaque: libgpuperf is also preloaded into non-Python programs,
// so it must not link against (or require headers from) a particular CPython.
struct _object;
struct _frame;
struct _code;
using PyObject = _object;
using PyFrameObject = _frame;
using PyCodeObject = _code;

struct PythonFrame {
  std::string function;
  std::string filename;
  int line;
};

struct Stack {
  std::vector<void*> native;
  std::vector<PythonFrame> python;  // innermost first, like native
};

struct GpuRecord {
  uint32_t corr;
  uint8_t kind;      // 0=kernel 1=memcpy 2=memset
  uint32_t nameId;
  uint32_t device;
  uint32_t stream;
  uint64_t start;
  uint64_t end;
  uint64_t bytes;    // memcpy/memset only
};

struct LaunchSite {
  uint32_t corr;
  uint32_t stackId;
  uint32_t apiNameId;
  uint64_t ts;  // CUPTI clock at API entry — same domain as activity start/end
};

// All mutable state lives on the heap and is intentionally leaked: dump() runs
// from an exit handler, and C++ static-destruction order would otherwise free
// these containers before (or while) we read them.
struct State {
  std::mutex mu;
  std::vector<Stack> stacks;                        // stackId -> frames
  std::unordered_map<uint64_t, uint32_t> stackIds;  // frame-hash -> stackId
  std::vector<LaunchSite> corr2stack;
  std::vector<std::string> names;                   // nameId -> demangled name
  std::unordered_map<std::string, uint32_t> nameIds;
  std::vector<GpuRecord> records;
  uint64_t dropped = 0;
  uint64_t cbSeen = 0;   // launch-ish API callbacks handled
  bool dumped = false;
};
State* g_state = nullptr;  // set once in gpuperfInit before callbacks can fire
CUpti_SubscriberHandle g_subscriber = nullptr;
uint64_t g_clk0_cupti = 0, g_clk0_raw = 0;  // clock-sync pair captured at init

// Paired (CUPTI clock, CLOCK_MONOTONIC_RAW) reading so external samplers
// (perf record -k CLOCK_MONOTONIC_RAW) can be mapped onto the CUPTI timeline.
// The CUPTI read is taken on both sides of the raw read to halve the skew.
void clockPair(uint64_t* cupti, uint64_t* raw) {
  uint64_t c0 = 0, c1 = 0;
  struct timespec ts = {};
  cuptiGetTimestamp(&c0);
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  cuptiGetTimestamp(&c1);
  *cupti = c0 / 2 + c1 / 2;
  *raw = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

uint64_t hashFrames(void* const* f, int n) {
  uint64_t h = 1469598103934665603ULL;
  for (int i = 0; i < n; i++) {
    h ^= reinterpret_cast<uint64_t>(f[i]);
    h *= 1099511628211ULL;
  }
  return h ^ static_cast<uint64_t>(n);
}

uint64_t hashBytes(uint64_t h, const void* data, size_t size) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < size; i++) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

// Capture the interpreted callchain while the CUDA API callback is executing
// synchronously on a Python thread.  All symbols are optional so ordinary C++
// and CUDA applications keep working without libpython.
std::vector<PythonFrame> capturePythonFrames() {
  static const bool enabled = [] {
    const char* value = getenv("GPUPERF_PYTHON");
    return value == nullptr || strcmp(value, "0") != 0;
  }();
  if (!enabled) return {};
  using GILCheck = int (*)();
  using GILEnsure = int (*)();
  using GILRelease = void (*)(int);
  using GetFrame = PyFrameObject* (*)();
  using FrameGetBack = PyFrameObject* (*)(PyFrameObject*);
  using FrameGetCode = PyCodeObject* (*)(PyFrameObject*);
  using FrameGetLine = int (*)(PyFrameObject*);
  using GetAttr = PyObject* (*)(PyObject*, const char*);
  using AsUtf8 = const char* (*)(PyObject*);
  using DecRef = void (*)(PyObject*);
  static GILCheck gilCheck = reinterpret_cast<GILCheck>(dlsym(RTLD_DEFAULT, "PyGILState_Check"));
  static GILEnsure gilEnsure = reinterpret_cast<GILEnsure>(dlsym(RTLD_DEFAULT, "PyGILState_Ensure"));
  static GILRelease gilRelease = reinterpret_cast<GILRelease>(dlsym(RTLD_DEFAULT, "PyGILState_Release"));
  static GetFrame getFrame = reinterpret_cast<GetFrame>(dlsym(RTLD_DEFAULT, "PyEval_GetFrame"));
  static FrameGetBack getBack = reinterpret_cast<FrameGetBack>(dlsym(RTLD_DEFAULT, "PyFrame_GetBack"));
  static FrameGetCode getCode = reinterpret_cast<FrameGetCode>(dlsym(RTLD_DEFAULT, "PyFrame_GetCode"));
  static FrameGetLine getLine = reinterpret_cast<FrameGetLine>(dlsym(RTLD_DEFAULT, "PyFrame_GetLineNumber"));
  static GetAttr getAttr = reinterpret_cast<GetAttr>(dlsym(RTLD_DEFAULT, "PyObject_GetAttrString"));
  static AsUtf8 asUtf8 = reinterpret_cast<AsUtf8>(dlsym(RTLD_DEFAULT, "PyUnicode_AsUTF8"));
  static DecRef decRef = reinterpret_cast<DecRef>(dlsym(RTLD_DEFAULT, "Py_DecRef"));
  if (!gilCheck || !gilEnsure || !gilRelease || !getFrame || !getBack || !getCode ||
      !getLine || !getAttr || !asUtf8 || !decRef)
    return {};

  const bool alreadyHeld = gilCheck();
  const int gilState = alreadyHeld ? 0 : gilEnsure();

  std::vector<PythonFrame> out;
  PyFrameObject* frame = getFrame();  // borrowed reference
  bool ownedFrame = false;
  for (int depth = 0; frame && depth < kMaxPythonFrames; depth++) {
    PyCodeObject* code = getCode(frame);  // new reference
    if (code) {
      PyObject* name = getAttr(reinterpret_cast<PyObject*>(code), "co_name");
      PyObject* file = getAttr(reinterpret_cast<PyObject*>(code), "co_filename");
      const char* nameStr = name ? asUtf8(name) : nullptr;
      const char* fileStr = file ? asUtf8(file) : nullptr;
      out.push_back({nameStr ? nameStr : "<python>", fileStr ? fileStr : "<unknown>",
                     getLine(frame)});
      if (name) decRef(name);
      if (file) decRef(file);
      decRef(reinterpret_cast<PyObject*>(code));
    }
    PyFrameObject* back = getBack(frame);  // new reference
    if (ownedFrame) decRef(reinterpret_cast<PyObject*>(frame));
    frame = back;
    ownedFrame = frame != nullptr;
  }
  if (ownedFrame) decRef(reinterpret_cast<PyObject*>(frame));
  if (!alreadyHeld) gilRelease(gilState);
  return out;
}

// caller must hold g_state->mu
uint32_t internName(const char* raw) {
  State& s = *g_state;
  int status = 0;
  char* dem = abi::__cxa_demangle(raw, nullptr, nullptr, &status);
  std::string name = (status == 0 && dem) ? dem : raw;
  free(dem);
  auto it = s.nameIds.find(name);
  if (it != s.nameIds.end()) return it->second;
  uint32_t id = static_cast<uint32_t>(s.names.size());
  s.names.push_back(name);
  s.nameIds.emplace(std::move(name), id);
  return id;
}

const char* memcpyKindStr(uint8_t k) {
  switch (k) {
    case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "Memcpy HtoD";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "Memcpy DtoH";
    case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "Memcpy DtoD";
    case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: return "Memcpy HtoH";
    case CUPTI_ACTIVITY_MEMCPY_KIND_ATOA: return "Memcpy AtoA";
    case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "Memcpy PtoP";
    default: return "Memcpy";
  }
}

void CUPTIAPI apiCallback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                          const CUpti_CallbackData* cb) {
  if (g_state == nullptr || cb == nullptr) return;
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API && domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
  gpuperf_coz::onCallback(domain, cbid, cb);
  if (cb->callbackSite != CUPTI_API_ENTER || gpuperf_coz::isInjecting()) return;
  // COZ experiments don't use callchains — skip the backtrace so the tracer
  // perturbs the measured program as little as possible
  if (gpuperf_coz::isEnabled()) return;
  const char* fn = cb->functionName;
  if (fn == nullptr) return;
  if (strstr(fn, "Launch") == nullptr && strstr(fn, "Memcpy") == nullptr &&
      strstr(fn, "Memset") == nullptr)
    return;

  uint64_t ts = 0;
  cuptiGetTimestamp(&ts);
  void* frames[kMaxFrames];
  int n = backtrace(frames, kMaxFrames);
  if (n <= 0) return;
  std::vector<PythonFrame> pythonFrames = capturePythonFrames();
  uint64_t h = hashFrames(frames, n);
  for (const auto& fr : pythonFrames) {
    h = hashBytes(h, fr.function.data(), fr.function.size());
    h = hashBytes(h, fr.filename.data(), fr.filename.size());
    h = hashBytes(h, &fr.line, sizeof(fr.line));
  }

  State& s = *g_state;
  std::lock_guard<std::mutex> lk(s.mu);
  s.cbSeen++;
  uint32_t id;
  auto it = s.stackIds.find(h);
  if (it != s.stackIds.end()) {
    id = it->second;
  } else {
    id = static_cast<uint32_t>(s.stacks.size());
    s.stacks.push_back({std::vector<void*>(frames, frames + n), std::move(pythonFrames)});
    s.stackIds.emplace(h, id);
  }
  s.corr2stack.push_back({cb->correlationId, id, internName(fn), ts});
}

void handleActivity(CUpti_Activity* rec) {
  // COZ mode keeps no trace — records only feed the experiment's busy tracking,
  // so skip the mutex/interning/storage entirely
  if (gpuperf_coz::isEnabled()) {
    switch (rec->kind) {
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
      case CUPTI_ACTIVITY_KIND_KERNEL: {
        auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(rec);
        const char* name = k->name ? k->name : "?";
        if (strcmp(name, "gpuperf_delay") != 0)
          gpuperf_coz::onActivity(name, k->streamId, k->start, k->end);
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(rec);
        gpuperf_coz::onActivity(nullptr, m->streamId, m->start, m->end);
        break;
      }
      default: break;
    }
    return;
  }
  State& s = *g_state;
  std::lock_guard<std::mutex> lk(s.mu);
  switch (rec->kind) {
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
    case CUPTI_ACTIVITY_KIND_KERNEL: {
      auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(rec);
      const char* name = k->name ? k->name : "?";
      if (strcmp(name, "gpuperf_delay") == 0) break;  // our own spin kernels
      gpuperf_coz::onActivity(name, k->streamId, k->start, k->end);
      s.records.push_back({k->correlationId, 0, internName(name),
                           k->deviceId, k->streamId, k->start, k->end, 0});
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
      auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(rec);
      gpuperf_coz::onActivity(nullptr, m->streamId, m->start, m->end);
      s.records.push_back({m->correlationId, 1, internName(memcpyKindStr(m->copyKind)),
                           m->deviceId, m->streamId, m->start, m->end, m->bytes});
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
      auto* m = reinterpret_cast<CUpti_ActivityMemset4*>(rec);
      s.records.push_back({m->correlationId, 2, internName("Memset"),
                           m->deviceId, m->streamId, m->start, m->end, m->bytes});
      break;
    }
    default: break;
  }
}

void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
  *size = 8 * 1024 * 1024;
  *buffer = static_cast<uint8_t*>(malloc(*size));
  *maxNumRecords = 0;
}

void CUPTIAPI bufferCompleted(CUcontext, uint32_t, uint8_t* buffer, size_t,
                              size_t validSize) {
  if (g_state == nullptr) { free(buffer); return; }
  CUpti_Activity* rec = nullptr;
  while (cuptiActivityGetNextRecord(buffer, validSize, &rec) == CUPTI_SUCCESS)
    handleActivity(rec);
  size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS && dropped) {
    std::lock_guard<std::mutex> lk(g_state->mu);
    g_state->dropped += dropped;
  }
  free(buffer);
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

void dump() {
  if (g_state == nullptr) return;
  State& s = *g_state;
  std::lock_guard<std::mutex> lk(s.mu);
  if (s.dumped) return;
  s.dumped = true;

  const char* outEnv = getenv("GPUPERF_OUT");
  std::string dir = outEnv && *outEnv ? outEnv : "gperf.data";
  mkdir(dir.c_str(), 0755);
  // pid-prefixed so multi-process apps (vLLM MP, DDP) don't clobber each other
  std::string prefix = dir + "/" + std::to_string(getpid()) + ".";

  gpuperf_coz::dump(prefix);

  // meta.json
  {
    FILE* f = fopen((prefix + "meta.json").c_str(), "w");
    if (f) {
      char exe[4096] = {0};
      ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
      if (n < 0) exe[0] = 0;
      uint64_t c1 = 0, r1 = 0;
      clockPair(&c1, &r1);
      fprintf(f,
              "{\"pid\":%d,\"exe\":\"%s\",\"records\":%zu,\"stacks\":%zu,\"dropped\":%" PRIu64
              ",\"clk\":[[%" PRIu64 ",%" PRIu64 "],[%" PRIu64 ",%" PRIu64 "]]}\n",
              getpid(), jsonEscape(exe).c_str(), s.records.size(), s.stacks.size(), s.dropped,
              g_clk0_cupti, g_clk0_raw, c1, r1);
      fclose(f);
    }
  }

  // stacks.jsonl — frames innermost-first; sym resolved via dladdr on ip-1 (return addrs)
  {
    FILE* f = fopen((prefix + "stacks.jsonl").c_str(), "w");
    if (f) {
      for (size_t i = 0; i < s.stacks.size(); i++) {
        fprintf(f, "{\"id\":%zu,\"frames\":[", i);
        bool first = true;
        for (void* ip : s.stacks[i].native) {
          Dl_info info;
          const char* sym = nullptr;
          const char* mod = nullptr;
          uint64_t off = 0;
          uint64_t addr = reinterpret_cast<uint64_t>(ip);
          if (dladdr(reinterpret_cast<void*>(addr - 1), &info) && info.dli_fname) {
            mod = info.dli_fname;
            off = addr - reinterpret_cast<uint64_t>(info.dli_fbase);
            sym = info.dli_sname;
          }
          std::string symStr;
          if (sym) {
            int status = 0;
            char* dem = abi::__cxa_demangle(sym, nullptr, nullptr, &status);
            symStr = (status == 0 && dem) ? dem : sym;
            free(dem);
          }
          fprintf(f, "%s{\"ip\":\"0x%" PRIx64 "\",\"mod\":\"%s\",\"off\":\"0x%" PRIx64 "\",\"sym\":%s}",
                  first ? "" : ",", addr, mod ? jsonEscape(mod).c_str() : "",
                  off,
                  sym ? ("\"" + jsonEscape(symStr) + "\"").c_str() : "null");
          first = false;
        }
        for (const auto& py : s.stacks[i].python) {
          fprintf(f,
                  "%s{\"ip\":\"0x0\",\"mod\":\"[python]\",\"off\":\"0x0\","
                  "\"sym\":\"%s\",\"loc\":\"%s:%d\",\"python\":true}",
                  first ? "" : ",", jsonEscape(py.function).c_str(),
                  jsonEscape(py.filename).c_str(), py.line);
          first = false;
        }
        fprintf(f, "]}\n");
      }
      fclose(f);
    }
  }

  // names.jsonl
  {
    FILE* f = fopen((prefix + "names.jsonl").c_str(), "w");
    if (f) {
      for (size_t i = 0; i < s.names.size(); i++)
        fprintf(f, "{\"id\":%zu,\"name\":\"%s\"}\n", i, jsonEscape(s.names[i]).c_str());
      fclose(f);
    }
  }

  // corr2stack.txt — "corr stackId apiNameId launchTs" per line
  {
    FILE* f = fopen((prefix + "corr2stack.txt").c_str(), "w");
    if (f) {
      for (auto& p : s.corr2stack)
        fprintf(f, "%u %u %u %" PRIu64 "\n", p.corr, p.stackId, p.apiNameId, p.ts);
      fclose(f);
    }
  }

  // records.jsonl
  {
    FILE* f = fopen((prefix + "records.jsonl").c_str(), "w");
    if (f) {
      for (auto& r : s.records)
        fprintf(f,
                "{\"c\":%u,\"k\":%u,\"n\":%u,\"d\":%u,\"s\":%u,\"b\":%" PRIu64
                ",\"e\":%" PRIu64 ",\"z\":%" PRIu64 "}\n",
                r.corr, r.kind, r.nameId, r.device, r.stream, r.start, r.end, r.bytes);
      fclose(f);
    }
  }

  fprintf(stderr,
          "[gpuperf] wrote %s: %zu GPU records, %zu unique stacks, %zu launches "
          "(%" PRIu64 " API callbacks)",
          dir.c_str(), s.records.size(), s.stacks.size(), s.corr2stack.size(), s.cbSeen);
  if (s.dropped) fprintf(stderr, " (%" PRIu64 " activity records DROPPED)", s.dropped);
  fprintf(stderr, "\n");
}

void atExitHandler() {
  cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  dump();
}

void check(CUptiResult r, const char* what) {
  if (r != CUPTI_SUCCESS) {
    const char* es = nullptr;
    cuptiGetResultString(r, &es);
    fprintf(stderr, "[gpuperf] %s failed: %s\n", what, es ? es : "?");
  }
}

__attribute__((constructor)) void gpuperfInit() {
  // backtrace() lazily dlopens libgcc on first use; prime it here so the first
  // traced launch doesn't pay that cost inside the CUPTI callback.
  void* warm[4];
  backtrace(warm, 4);
  g_state = new State();  // leaked on purpose; see State comment

  CUptiResult r = cuptiSubscribe(&g_subscriber, (CUpti_CallbackFunc)apiCallback, nullptr);
  if (r != CUPTI_SUCCESS) {
    const char* es = nullptr;
    cuptiGetResultString(r, &es);
    fprintf(stderr, "[gpuperf] cuptiSubscribe failed: %s (another profiler active?)\n",
            es ? es : "?");
    return;
  }
  clockPair(&g_clk0_cupti, &g_clk0_raw);
  gpuperf_coz::init();
  if (gpuperf_coz::isEnabled()) {
    // COZ mode: subscribe only the hooks the experiment needs (launch sites for
    // injection, sync APIs for the blocked-delay rule) — every extra callback
    // inflates the baseline the experiment is measured against
    static const CUpti_CallbackId kDriver[] = {
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel,
        CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize,
        CUPTI_DRIVER_TRACE_CBID_cuStreamSynchronize_ptsz,
        CUPTI_DRIVER_TRACE_CBID_cuCtxSynchronize,
        CUPTI_DRIVER_TRACE_CBID_cuEventSynchronize,
    };
    for (CUpti_CallbackId id : kDriver)
      check(cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id),
            "enable driver cbid");
    static const CUpti_CallbackId kRuntime[] = {
        CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020,
    };
    for (CUpti_CallbackId id : kRuntime)
      check(cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, id),
            "enable runtime cbid");
  } else {
    check(cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API), "enable runtime domain");
    check(cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API), "enable driver domain");
  }
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable kernel activity");
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "enable memcpy activity");
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET), "enable memset activity");
  check(cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted), "register buffers");
  atexit(atExitHandler);
  fprintf(stderr, "[gpuperf] tracing enabled (pid %d)\n", getpid());
}

}  // namespace
