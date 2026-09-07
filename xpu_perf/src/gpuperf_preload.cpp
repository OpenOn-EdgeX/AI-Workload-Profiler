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

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gpuperf_coz {  // online causal profiling, gpuperf_coz.cpp
void init();
void dump(const std::string& prefix, bool final);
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
  std::unordered_map<std::string, uint32_t> rawNameIds;  // mangled -> id (skips demangle)
  std::vector<GpuRecord> records;
  std::vector<std::pair<uint64_t, std::string>> marks;  // (CUPTI ts, name) from gpuperf_mark()
  uint64_t dropped = 0;
  uint64_t cbSeen = 0;   // launch-ish API callbacks handled
  // How much of each (append-only) vector has already been written. A server
  // runs for hours: rewriting the whole dump every flush costs O(trace size)
  // and, at a few hundred MB, steals enough CPU to visibly slow the workload
  // being measured. Only the new tail is appended.
  size_t dRecords = 0, dStacks = 0, dNames = 0, dCorr = 0, dMarks = 0;
  bool dumpedOnce = false;
};
State* g_state = nullptr;  // set once in gpuperfInit before callbacks can fire
CUpti_SubscriberHandle g_subscriber = nullptr;
uint64_t g_clk0_cupti = 0, g_clk0_raw = 0;  // clock-sync pair captured at init

// ---- overhead governor -----------------------------------------------------
// Capturing a callchain per launch costs a backtrace() plus, on CPython, a GIL
// acquisition. A vLLM decode issues ~20k launches per request, so paying that
// every time can dominate the workload we are supposed to be observing. The
// governor measures the time spent inside our own callback and samples launch
// sites 1-in-N, adjusting N to keep that under GPUPERF_MAX_OVERHEAD percent.
// GPU-side records are never dropped, so kernel/GPU-time totals stay exact;
// only the callchain becomes a sample (which is what a sampling profiler is).
std::atomic<uint64_t> g_cbNs{0};        // ns spent inside our callback body
std::atomic<uint64_t> g_launchSeq{0};   // launch-ish callbacks seen
std::atomic<uint64_t> g_sampled{0};     // of those, ones we captured
std::atomic<uint32_t> g_sampleN{1};     // capture 1 in N
double g_overheadPct = 0.0;             // last measured, for meta.json

uint64_t monoNs() {
  struct timespec ts = {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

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
  // Demangling a CUDA kernel signature allocates and parses; at a few hundred
  // thousand activity records per second that alone is a large slice of the
  // tracer's cost. Unique raw names are few, so memoize on the mangled string
  // and demangle each one once.
  auto raws = s.rawNameIds.find(raw);
  if (raws != s.rawNameIds.end()) return raws->second;
  int status = 0;
  char* dem = abi::__cxa_demangle(raw, nullptr, nullptr, &status);
  std::string name = (status == 0 && dem) ? dem : raw;
  free(dem);
  auto it = s.nameIds.find(name);
  if (it != s.nameIds.end()) {
    s.rawNameIds.emplace(raw, it->second);
    return it->second;
  }
  uint32_t id = static_cast<uint32_t>(s.names.size());
  s.names.push_back(name);
  s.nameIds.emplace(std::move(name), id);
  s.rawNameIds.emplace(raw, id);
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

  // sample 1-in-N launch sites; N is steered by the overhead governor
  const uint64_t seq = g_launchSeq.fetch_add(1, std::memory_order_relaxed);
  const uint32_t nth = g_sampleN.load(std::memory_order_relaxed);
  if (nth > 1 && seq % nth != 0) return;
  const uint64_t cb_t0 = monoNs();
  g_sampled.fetch_add(1, std::memory_order_relaxed);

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
  g_cbNs.fetch_add(monoNs() - cb_t0, std::memory_order_relaxed);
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

// Dump files are written to <name>.tmp then rename()d so concurrent readers
// (gpuperf CLI while the live flusher is rewriting) never see a torn file.
FILE* dumpOpen(const std::string& path) { return fopen((path + ".tmp").c_str(), "w"); }
void dumpCommit(FILE* f, const std::string& path) {
  fclose(f);
  rename((path + ".tmp").c_str(), path.c_str());
}

// Rewrites the full dump every call, so it is safe to call repeatedly from the
// live-flush thread (long-running servers) and again from the exit handler —
// state only grows, and the last rewrite wins.
void dump(bool quiet = false) {
  if (g_state == nullptr) return;
  State& s = *g_state;
  std::lock_guard<std::mutex> lk(s.mu);

  const char* outEnv = getenv("GPUPERF_OUT");
  std::string dir = outEnv && *outEnv ? outEnv : "gperf.data";
  mkdir(dir.c_str(), 0755);
  // pid-prefixed so multi-process apps (vLLM MP, DDP) don't clobber each other
  std::string prefix = dir + "/" + std::to_string(getpid()) + ".";

  gpuperf_coz::dump(prefix, /*final=*/!quiet);  // live flush snapshots, exit finalizes

  // meta.json
  {
    const std::string path = prefix + "meta.json";
    FILE* f = dumpOpen(path);
    if (f) {
      char exe[4096] = {0};
      ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
      if (n < 0) exe[0] = 0;
      uint64_t c1 = 0, r1 = 0;
      clockPair(&c1, &r1);
      fprintf(f,
              "{\"pid\":%d,\"exe\":\"%s\",\"records\":%zu,\"stacks\":%zu,\"dropped\":%" PRIu64
              ",\"sample_n\":%u,\"launches\":%" PRIu64 ",\"sampled\":%" PRIu64
              ",\"overhead_pct\":%.2f"
              ",\"clk\":[[%" PRIu64 ",%" PRIu64 "],[%" PRIu64 ",%" PRIu64 "]]}\n",
              getpid(), jsonEscape(exe).c_str(), s.records.size(), s.stacks.size(), s.dropped,
              g_sampleN.load(), g_launchSeq.load(), g_sampled.load(), g_overheadPct,
              g_clk0_cupti, g_clk0_raw, c1, r1);
      dumpCommit(f, path);
    }
  }

  // stacks.jsonl — frames innermost-first; sym resolved via dladdr on ip-1 (return addrs)
  {
    const std::string path = prefix + "stacks.jsonl";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dStacks; i < s.stacks.size(); i++) {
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
      s.dStacks = s.stacks.size();
      fclose(f);
    }
  }

  // names.jsonl
  {
    const std::string path = prefix + "names.jsonl";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dNames; i < s.names.size(); i++)
        fprintf(f, "{\"id\":%zu,\"name\":\"%s\"}\n", i, jsonEscape(s.names[i]).c_str());
      s.dNames = s.names.size();
      fclose(f);
    }
  }

  // corr2stack.txt — "corr stackId apiNameId launchTs" per line
  {
    const std::string path = prefix + "corr2stack.txt";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dCorr; i < s.corr2stack.size(); i++) {
        const auto& p = s.corr2stack[i];
        fprintf(f, "%u %u %u %" PRIu64 "\n", p.corr, p.stackId, p.apiNameId, p.ts);
      }
      s.dCorr = s.corr2stack.size();
      fclose(f);
    }
  }

  // records.jsonl
  {
    const std::string path = prefix + "records.jsonl";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dRecords; i < s.records.size(); i++) {
        const auto& r = s.records[i];
        fprintf(f,
                "{\"c\":%u,\"k\":%u,\"n\":%u,\"d\":%u,\"s\":%u,\"b\":%" PRIu64
                ",\"e\":%" PRIu64 ",\"z\":%" PRIu64 "}\n",
                r.corr, r.kind, r.nameId, r.device, r.stream, r.start, r.end, r.bytes);
      }
      s.dRecords = s.records.size();
      fclose(f);
    }
  }

  // marks.jsonl — gpuperf_mark() events (request boundaries etc.), CUPTI clock
  {
    const std::string path = prefix + "marks.jsonl";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dMarks; i < s.marks.size(); i++)
        fprintf(f, "{\"t\":%" PRIu64 ",\"m\":\"%s\"}\n", s.marks[i].first,
                jsonEscape(s.marks[i].second).c_str());
      s.dMarks = s.marks.size();
      fclose(f);
    }
  }

  s.dumpedOnce = true;
  if (quiet) return;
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

// ---- live mode: periodic dump for servers that never exit -------------------
// GPUPERF_FLUSH_SEC=N spawns a thread that flushes (non-forced — forced flush
// emits in-flight kernels with timestamp 0, see README) and rewrites the dump
// every N seconds. SIGUSR2 forces an immediate dump between intervals.
std::atomic<bool> g_flushReq{false};
void sigusr2Handler(int) { g_flushReq.store(true); }

void startLiveFlusher() {
  const char* fenv = getenv("GPUPERF_FLUSH_SEC");
  double sec = fenv && *fenv ? atof(fenv) : 0.0;
  if (sec > 0 && sec < 0.2) sec = 0.2;
  const char* oenv = getenv("GPUPERF_MAX_OVERHEAD");
  const double budget = (oenv && *oenv ? atof(oenv) : 20.0) / 100.0;
  if (sec > 0) signal(SIGUSR2, sigusr2Handler);

  std::thread([sec, budget] {
    auto last = std::chrono::steady_clock::now();
    uint64_t lastCb = 0, lastT = monoNs();
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));

      // governor: our callback time as a fraction of one thread's wall time.
      // Multi-threaded launchers make this an over-estimate, which is the safe
      // direction — it samples harder than strictly necessary.
      const uint64_t cbNs = g_cbNs.load(std::memory_order_relaxed), t = monoNs();
      const uint64_t dWall = t - lastT;
      if (budget > 0 && dWall > 0) {
        const double ratio = double(cbNs - lastCb) / double(dWall);
        g_overheadPct = ratio * 100.0;
        uint32_t n = g_sampleN.load(std::memory_order_relaxed);
        if (ratio > budget && n < 8192)
          g_sampleN.store(n * 2, std::memory_order_relaxed);
        else if (ratio < budget / 4 && n > 1)
          g_sampleN.store(n / 2, std::memory_order_relaxed);
      }
      lastCb = cbNs;
      lastT = t;

      if (sec <= 0) continue;
      const bool due = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - last).count() >= sec;
      if (!due && !g_flushReq.load()) continue;
      g_flushReq.store(false);
      last = std::chrono::steady_clock::now();
      cuptiActivityFlushAll(0);  // non-forced
      dump(/*quiet=*/true);
    }
  }).detach();

  if (sec > 0)
    fprintf(stderr, "[gpuperf] live mode: dump every %.1fs (SIGUSR2 to force)\n", sec);
  fprintf(stderr, "[gpuperf] overhead budget %.0f%% (callchain sampling adapts)\n",
          budget * 100.0);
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
  startLiveFlusher();
  fprintf(stderr, "[gpuperf] tracing enabled (pid %d)\n", getpid());
}

}  // namespace

// Marker API: timestamped named event on the CUPTI clock, dumped to
// <pid>.marks.jsonl. Request attribution uses "req:<id>:B[:label]" /
// "req:<id>:E" pairs (see python/gpuperf_asgi.py and `gpuperf requests`).
// Callable from any language via dlsym/ctypes; cheap enough for per-request use.
extern "C" void gpuperf_mark(const char* name) {
  if (g_state == nullptr || name == nullptr) return;
  uint64_t ts = 0;
  cuptiGetTimestamp(&ts);
  std::lock_guard<std::mutex> lk(g_state->mu);
  g_state->marks.emplace_back(ts, name);
}
