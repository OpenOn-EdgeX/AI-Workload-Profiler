// xpuperf_preload.cpp — LD_PRELOAD tracer for GPU timeline sampling with CPU callchains.
//
// On every kernel-launch / memcpy / memset API call (runtime or driver), captures the
// CPU backtrace and records correlationId -> stack. CUPTI activity records give the
// GPU-side execution intervals (start/end in ns) with the same correlationId.
// At exit everything is dumped to $XPUPERF_OUT (default ./xpuperf.data/) as JSONL,
// which the `xpuperf` CLI turns into perf-style sampled reports and flamegraphs.
//
// Build example: g++ -O2 -g -fPIC -shared -std=c++17 ... -o libxpuperf.so

#include <cupti.h>
#include <cupti_pcsampling.h>

#include <cxxabi.h>
#include <dirent.h>
#include <sys/prctl.h>
#include <dlfcn.h>
#include <link.h>
#include <fcntl.h>
#include <execinfo.h>
#include <time.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <atomic>
#include <sys/syscall.h>
#include <unistd.h>
#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xpuperf_coz {  // online causal profiling, xpuperf_coz.cpp
void init();
void dump(const std::string& prefix, bool final);
void onCallback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                const CUpti_CallbackData* cb);
void onActivity(const char* name, uint32_t streamId, uint64_t start, uint64_t end);
bool isInjecting();
bool isEnabled();
}  // namespace xpuperf_coz

namespace {

constexpr int kMaxFrames = 64;
constexpr int kMaxPythonFrames = 64;

// Deliberately opaque: libxpuperf is also preloaded into non-Python programs,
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

// A Python call into the FuriosaAI RNGD runtime (see the NPU section below).
// Stamped with CLOCK_REALTIME, the clock the Furiosa profiler uses for both its
// host spans and the device events it converts from cycles.
struct NpuCall {
  uint64_t b, e;
  uint32_t tid, nameId, stackId;
  uint32_t graph;  // compiled graph the submission ran (sitecustomize's number), 0 = unknown
};

// One change of a PE group's hardware counters (see the NPU counter poller).
// t0 is the last poll that still saw the old value, t the poll that saw the
// new one, both CLOCK_REALTIME -- the change happened in between.
struct NpuCounter {
  uint64_t t0, t;
  uint32_t chip, pe, peEnd;
  uint64_t cyc, task, hz;
  bool base;  // the first read of a group: a starting value, not a change
};

// All mutable state lives on the heap and is intentionally leaked: dump() runs
// from an exit handler, and C++ static-destruction order would otherwise free
// these containers before (or while) we read them.
struct State {
  std::mutex mu;
  std::vector<Stack> stacks;                        // stackId -> frames
  std::unordered_map<uint64_t, uint32_t> stackIds;  // frame-hash -> stackId
  std::vector<LaunchSite> corr2stack;
  // every launch's (correlation id, CPU-side CUPTI timestamp), sampled or not:
  // corr2stack only holds the 1-in-N launches the governor lets through, and a
  // timeline replay needs to know when *each* op was issued
  std::vector<std::pair<uint32_t, uint64_t>> launches;
  std::vector<std::string> names;                   // nameId -> demangled name
  std::unordered_map<std::string, uint32_t> nameIds;
  std::unordered_map<std::string, uint32_t> rawNameIds;  // mangled -> id (skips demangle)
  std::vector<GpuRecord> records;
  std::vector<std::pair<uint64_t, std::string>> marks;  // (CUPTI ts, name) from xpuperf_mark()
  std::vector<NpuCall> npuCalls;
  std::vector<NpuCounter> npuCounters;
  uint64_t dropped = 0;
  uint64_t cbSeen = 0;   // launch-ish API callbacks handled
  // How much of each (append-only) vector has already been written. A server
  // runs for hours: rewriting the whole dump every flush costs O(trace size)
  // and, at a few hundred MB, steals enough CPU to visibly slow the workload
  // being measured. Only the new tail is appended.
  size_t dRecords = 0, dStacks = 0, dNames = 0, dCorr = 0, dMarks = 0, dLaunches = 0;
  size_t dNpuCalls = 0, dNpuCounters = 0;
  // launch-site key -> stack id; see apiCallback
  std::unordered_map<uint64_t, uint32_t> siteIds;
  bool dumpedOnce = false;
};
State* g_state = nullptr;  // set once in xpuperfInit before callbacks can fire
CUpti_SubscriberHandle g_subscriber = nullptr;
uint64_t g_clk0_cupti = 0, g_clk0_raw = 0;  // clock-sync pair captured at init

// ---- overhead governor -----------------------------------------------------
// Capturing a callchain per launch costs a backtrace() plus, on CPython, a GIL
// acquisition. A vLLM decode issues ~20k launches per request, so paying that
// every time can dominate the workload we are supposed to be observing. The
// governor measures the time spent inside our own callback and samples launch
// sites 1-in-N, adjusting N to keep that under XPUPERF_MAX_OVERHEAD percent.
// GPU-side records are never dropped, so kernel/GPU-time totals stay exact;
// only the callchain becomes a sample (which is what a sampling profiler is).
std::atomic<uint64_t> g_cbNs{0};        // ns spent inside our callback body
std::atomic<uint64_t> g_launchSeq{0};   // launch-ish callbacks seen
std::atomic<uint64_t> g_sampled{0};     // of those, ones we captured
std::atomic<uint32_t> g_sampleN{1};     // capture 1 in N
double g_overheadPct = 0.0;             // last measured, for meta.json
uint64_t g_cbTickUs = 0;                // XPUPERF_CB_TICK_US, see startCallbackTicker
std::atomic<bool> g_tickCaught{false};  // a launch was caught since the tick opened

// duty-cycle GPU sampling (see startDutyCycler): gate is false outside the
// collecting window, and the two figures go into meta.json so the analyser can
// tell a sampled trace from an exhaustive one.

// PC sampling state — declared here because dump() writes it and atExitHandler
// stops it, both of which come before the implementation below.
extern CUpti_PCSamplingData g_pcData;
std::mutex g_pcMu;
std::map<std::pair<std::string, uint64_t>, uint64_t> g_pcAgg;
uint64_t g_pcTotal = 0, g_pcDropped = 0;
int g_pcFull = 0;
std::atomic<bool> g_pcOn{false};
uint32_t g_pcPeriod = 0;
// A CUDA context is per-thread: cuCtxGetCurrent on our own flusher thread
// returns null. Capture the app's context in the launch callback, which runs
// on the app's thread, and hand it to the PC sampling calls explicitly.
std::atomic<CUcontext> g_appCtx{nullptr};
void pcDrain();
void pcStart();
void pcStop();

std::atomic<bool> g_sampleGate{true};
std::atomic<bool> g_dutyStop{false};
// cb-mode duty cycling: the timer thread only publishes the wanted state, and
// the CUDA thread applies it inside the next API callback. cuptiActivityDisable
// from a foreign thread races the driver (SIGSEGV in libcuda, seen at toggle
// #26 of one run); from the launching thread there is no concurrent CUDA work
// to race against.
std::atomic<bool> g_dutyCbMode{false};
std::atomic<int>  g_dutyWant{1};      // 1 = collect, 0 = off
std::atomic<int>  g_dutyApplied{1};
double g_dutyOn = 0.0, g_dutyPeriod = 0.0;
void activitySet(bool on);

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
    const char* value = getenv("XPUPERF_PYTHON");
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

// ---- NPU (FuriosaAI RNGD) host side ----------------------------------------
// The RNGD runtime gives a profiler nothing to hook at launch time: work goes
// to the device through an io_uring SQPOLL ring (no syscall per submission),
// and the Rust entry points are not exported. What is observable is the Python
// boundary -- furiosa-torch reaches the runtime through built-in methods of its
// pyo3 classes (Runnable.execute, TpModule.run, ...). A C-level profile hook
// (PyEval_SetProfile) sees those as C_CALL / C_RETURN, so for each call it
// records the span and the callchain at the call. `xpuperf npu-import` later
// joins these with the device timeline the Furiosa SDK profiler writes.
//
// Installed per thread by python/npu_site/sitecustomize.py (xpuperf record
// --npu) through xpuperf_npu_install(), which must run with the GIL held.
namespace npu {

constexpr int kCCall = 4, kCException = 5, kCReturn = 6;  // PyTrace_C_*

// PyCFunctionObject prefix, stable across CPython 3.8-3.12 release builds:
// PyObject_HEAD, then PyMethodDef* m_ml (whose first field is ml_name), m_self.
struct CFunc {
  intptr_t refcnt;
  void* type;
  const char* const* ml;
  PyObject* self;
};

struct Pending {
  const void* fn;
  uint64_t b;
  uint32_t nameId, stackId, graph;
};
thread_local std::vector<Pending> t_pending;

std::mutex g_decideMu;
std::unordered_map<const void*, int64_t> g_decide;  // PyMethodDef* -> nameId, -1 = not NPU

uint64_t realtimeNs() {
  struct timespec ts = {};
  clock_gettime(CLOCK_REALTIME, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

std::string pyStr(PyObject* o) {
  using AsUtf8 = const char* (*)(PyObject*);
  static AsUtf8 asUtf8 = reinterpret_cast<AsUtf8>(dlsym(RTLD_DEFAULT, "PyUnicode_AsUTF8"));
  const char* c = (o && asUtf8) ? asUtf8(o) : nullptr;
  return c ? c : "";
}

// Is this built-in method part of the NPU runtime? Decided once per method
// definition: the module of the bound object's type (or of the module itself
// for module-level functions) must start with one of XPUPERF_NPU_MODULES
// (default "furiosa"). The profiler's own RecordFunction calls are left out.
int64_t decide(const CFunc* f) {
  {
    std::lock_guard<std::mutex> lk(g_decideMu);
    auto it = g_decide.find(f->ml);
    if (it != g_decide.end()) return it->second;
  }
  using GetAttr = PyObject* (*)(PyObject*, const char*);
  using DecRef = void (*)(PyObject*);
  using ErrClear = void (*)();
  static GetAttr getAttr = reinterpret_cast<GetAttr>(dlsym(RTLD_DEFAULT, "PyObject_GetAttrString"));
  static DecRef decRef = reinterpret_cast<DecRef>(dlsym(RTLD_DEFAULT, "Py_DecRef"));
  static ErrClear errClear = reinterpret_cast<ErrClear>(dlsym(RTLD_DEFAULT, "PyErr_Clear"));
  static std::vector<std::string> prefixes = [] {
    std::vector<std::string> v;
    const char* e = getenv("XPUPERF_NPU_MODULES");
    std::string list = e && *e ? e : "furiosa";
    size_t i = 0;
    while (i <= list.size()) {
      size_t j = list.find(',', i);
      if (j == std::string::npos) j = list.size();
      if (j > i) v.push_back(list.substr(i, j - i));
      i = j + 1;
    }
    return v;
  }();
  int64_t verdict = -1;
  std::string method = f->ml && f->ml[0] ? f->ml[0] : "?";
  if (getAttr && decRef && f->self) {
    PyObject* type = reinterpret_cast<PyObject*>(*reinterpret_cast<void* const*>(
        reinterpret_cast<const char*>(f->self) + sizeof(intptr_t)));
    std::string owner, module;
    if (PyObject* n = getAttr(type, "__name__")) { owner = pyStr(n); decRef(n); }
    if (owner == "module") {  // module-level function: m_self is the module
      if (PyObject* n = getAttr(f->self, "__name__")) { module = pyStr(n); decRef(n); }
    } else if (PyObject* m = getAttr(type, "__module__")) {
      module = pyStr(m);
      decRef(m);
    }
    if (errClear) errClear();
    bool match = false;
    for (const std::string& p : prefixes)
      if (module.compare(0, p.size(), p) == 0) match = true;
    if (module.find("profiler") != std::string::npos) match = false;
    if (match) {
      std::string label = (owner == "module" ? module : owner) + "." + method;
      std::lock_guard<std::mutex> lk(g_state->mu);
      verdict = internName(label.c_str());
    }
  }
  std::lock_guard<std::mutex> lk(g_decideMu);
  g_decide.emplace(f->ml, verdict);
  return verdict;
}

// caller must hold g_state->mu
uint32_t internStack(void** frames, int n, std::vector<PythonFrame>&& py) {
  State& s = *g_state;
  uint64_t h = hashFrames(frames, n);
  for (const auto& fr : py) {
    h = hashBytes(h, fr.function.data(), fr.function.size());
    h = hashBytes(h, fr.filename.data(), fr.filename.size());
    h = hashBytes(h, &fr.line, sizeof(fr.line));
  }
  auto it = s.stackIds.find(h);
  if (it != s.stackIds.end()) return it->second;
  uint32_t id = static_cast<uint32_t>(s.stacks.size());
  s.stacks.push_back({std::vector<void*>(frames, frames + n), std::move(py)});
  s.stackIds.emplace(h, id);
  return id;
}

// Opens a call: its start and the callchain at it. `skipPy` innermost Python
// frames are dropped (a wrapper's own frame). Needs the GIL.
void callBegin(const void* key, uint32_t nameId, int skipPy, uint32_t graph = 0) {
  const uint64_t b = realtimeNs();
  void* frames[kMaxFrames];
  int n = backtrace(frames, kMaxFrames);
  // Below the evaluator that made the call sit this hook and the glue that
  // reached it (CPython's call_trace, or ctypes); start at the evaluator, so
  // the stack ends where a CUDA launch stack ends -- at the caller.
  int start = 0;
  for (int i = 0; i < n; i++) {
    Dl_info info;
    if (dladdr(reinterpret_cast<char*>(frames[i]) - 1, &info) && info.dli_sname &&
        strcmp(info.dli_sname, "_PyEval_EvalFrameDefault") == 0) {
      start = i;
      break;
    }
  }
  std::vector<PythonFrame> py = capturePythonFrames();  // innermost first
  if (skipPy > 0) py.erase(py.begin(), py.begin() + std::min<size_t>(py.size(), skipPy));
  uint32_t stackId;
  {
    std::lock_guard<std::mutex> lk(g_state->mu);
    stackId = internStack(frames + start, n > start ? n - start : 0, std::move(py));
  }
  t_pending.push_back({key, b, nameId, stackId, graph});
}

// Closes the innermost open call if it is `key`'s.
void callEnd(const void* key) {
  if (t_pending.empty() || t_pending.back().fn != key) return;
  Pending p = t_pending.back();
  t_pending.pop_back();
  const uint64_t e = realtimeNs();
  const uint32_t tid = static_cast<uint32_t>(syscall(SYS_gettid));
  std::lock_guard<std::mutex> lk(g_state->mu);
  g_state->npuCalls.push_back({p.b, e, tid, p.nameId, p.stackId, p.graph});
}

int profileHook(PyObject*, PyFrameObject*, int what, PyObject* arg) {
  static void* cfuncType = dlsym(RTLD_DEFAULT, "PyCFunction_Type");
  static void* cmethodType = dlsym(RTLD_DEFAULT, "PyCMethod_Type");
  if (g_state == nullptr || arg == nullptr) return 0;
  if (what == kCCall) {
    const auto* f = reinterpret_cast<const CFunc*>(arg);
    if (f->type != cfuncType && f->type != cmethodType) return 0;
    const int64_t nameId = decide(f);
    if (nameId < 0) return 0;
    callBegin(arg, static_cast<uint32_t>(nameId), 0);  // GIL is held in a profile hook
  } else if (what == kCReturn || what == kCException) {
    callEnd(arg);
  }
  return 0;
}

// ---- NPU hardware counters ------------------------------------------------
// Each RNGD PE keeps two counters in sysfs, rngd_mgmt/rngd!npu<c>pe<p>/metrics:
// CycleCount (device clock, 2 GHz) and TaskCycleCount (cycles spent executing
// tasks). Both are refreshed when a task finishes, not on a timer, so watching
// them for changes yields every task's execution time and its end on the
// device clock -- the per-task timeline without the SDK profiler's tracing.
// A read is one pread of a sysfs file (~1 us); the poller runs on its own
// thread and never touches the application's threads or the GIL.
//
// Which PEs to watch: the ones this process opened. The runtime holds
// /dev/rngd/npu<c>pe<a>[-<b>] open for each device it uses, so /proc/self/fd
// says exactly which PE groups are ours; a fused group's PEs report identical
// counters, so the first PE stands for the group.
//
// XPUPERF_NPU=1 turns it on (record --npu); XPUPERF_NPU_PERIOD_US sets the
// poll period (default 20). Two tasks that finish within one period merge
// into one change, so the period has to stay under the shortest task: an LLM
// decode step's attention runs ~70 us. The thread's timer slack is cut to 1 us
// (the default 50 us would stretch a 20 us sleep to ~70 us), and after 20 ms
// without a change it backs off to 1 ms polls until the device works again.
struct PeGroup {
  uint32_t chip, pe, peEnd;
  int fd;
  uint64_t hz;
  uint64_t cyc = 0, task = 0, lastPoll = 0;
  bool primed = false;
};

// rngd!npu<c>mgmt/npu_clocks: one frequency (Hz) per PE
uint64_t peClockHz(uint32_t chip, uint32_t pe) {
  char path[128];
  snprintf(path, sizeof path, "/sys/class/rngd_mgmt/rngd!npu%umgmt/npu_clocks", chip);
  FILE* f = fopen(path, "r");
  uint64_t hz = 0, v;
  for (uint32_t i = 0; f && fscanf(f, "%" SCNu64, &v) == 1; i++)
    if (i == pe) hz = v;
  if (f) fclose(f);
  return hz ? hz : 2000000000ULL;
}

// "CycleCount: 0x14ef1d00a\nTaskCycleCount: 0x148215c8f\n"
bool readMetrics(int fd, uint64_t* cyc, uint64_t* task) {
  char buf[256];
  ssize_t n = pread(fd, buf, sizeof buf - 1, 0);
  if (n <= 0) return false;
  buf[n] = 0;
  bool gotCyc = false, gotTask = false;
  for (char* line = buf; line && *line;) {
    char* nl = strchr(line, '\n');
    if (nl) *nl = 0;
    if (char* colon = strchr(line, ':')) {
      *colon = 0;
      const uint64_t v = strtoull(colon + 1, nullptr, 16);
      if (strcmp(line, "CycleCount") == 0) { *cyc = v; gotCyc = true; }
      else if (strcmp(line, "TaskCycleCount") == 0) { *task = v; gotTask = true; }
    }
    line = nl ? nl + 1 : nullptr;
  }
  return gotCyc && gotTask;
}

// PE groups whose device files this process holds, e.g. npu0pe0-3 -> {0,0,3}
void scanPeGroups(std::vector<PeGroup>& groups) {
  DIR* d = opendir("/proc/self/fd");
  if (d == nullptr) return;
  while (struct dirent* e = readdir(d)) {
    char link[300], target[256];
    snprintf(link, sizeof link, "/proc/self/fd/%s", e->d_name);
    ssize_t n = readlink(link, target, sizeof target - 1);
    if (n <= 0) continue;
    target[n] = 0;
    unsigned chip, a, b;
    int used = 0;
    if (sscanf(target, "/dev/rngd/npu%upe%u%n", &chip, &a, &used) != 2) continue;
    b = a;
    if (target[used] == '-') {
      if (sscanf(target + used, "-%u", &b) != 1) continue;
    } else if (target[used] != 0) {
      continue;  // npu0pe0_something: not a PE device
    }
    bool known = false;
    for (const PeGroup& g : groups)
      if (g.chip == chip && g.pe == a && g.peEnd == b) known = true;
    if (known) continue;
    char path[128];
    snprintf(path, sizeof path, "/sys/class/rngd_mgmt/rngd!npu%upe%u/metrics", chip, a);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) continue;
    groups.push_back({chip, a, b, fd, peClockHz(chip, a)});
  }
  closedir(d);
}

void startNpuPoller() {
  const char* on = getenv("XPUPERF_NPU");
  if (on == nullptr || *on == 0 || *on == '0') return;
  const char* pe = getenv("XPUPERF_NPU_PERIOD_US");
  const long periodUs = pe && *pe ? std::max(10L, atol(pe)) : 20;
  std::thread([periodUs] {
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    std::vector<PeGroup> groups;
    uint64_t nextScan = 0, lastChange = 0;
    for (;;) {
      const uint64_t now = npu::realtimeNs();
      if (now >= nextScan) {  // fast at first: the device opens during startup
        scanPeGroups(groups);
        nextScan = now + (groups.empty() ? 20000000ULL : 500000000ULL);
      }
      for (PeGroup& g : groups) {
        uint64_t cyc, task;
        if (!readMetrics(g.fd, &cyc, &task)) continue;
        const uint64_t t = npu::realtimeNs();
        if (!g.primed) {
          g.cyc = cyc; g.task = task; g.primed = true; g.lastPoll = t;
          std::lock_guard<std::mutex> lk(g_state->mu);
          g_state->npuCounters.push_back({t, t, g.chip, g.pe, g.peEnd, cyc, task, g.hz, true});
          continue;
        }
        if (cyc != g.cyc || task != g.task) {
          // the two counters are not updated atomically: a read can land
          // between them (~1 us apart), so a change in only one is re-read
          for (int i = 0; i < 8 && (cyc == g.cyc || task == g.task); i++) {
            uint64_t c2, t2;
            if (readMetrics(g.fd, &c2, &t2)) { cyc = c2; task = t2; }
          }
          lastChange = t;
          std::lock_guard<std::mutex> lk(g_state->mu);
          g_state->npuCounters.push_back({g.lastPoll, t, g.chip, g.pe, g.peEnd, cyc, task, g.hz,
                                          false});
          g.cyc = cyc;
          g.task = task;
        }
        g.lastPoll = t;
      }
      const bool idle = npu::realtimeNs() - lastChange > 20000000ULL;
      std::this_thread::sleep_for(std::chrono::microseconds(idle ? 1000 : periodUs));
    }
  }).detach();
}

}  // namespace npu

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

// The Python call chain by code object and line, hashed without building a
// single string: the cheap part of a launch site's identity. 0 when this
// thread runs no Python (or XPUPERF_PYTHON=0). Code objects live as long as
// their functions, so a pointer names one function for the run.
uint64_t pythonChainKey() {
  static const bool enabled = [] {
    const char* value = getenv("XPUPERF_PYTHON");
    return value == nullptr || strcmp(value, "0") != 0;
  }();
  if (!enabled) return 0;
  using GILCheck = int (*)();
  using GILEnsure = int (*)();
  using GILRelease = void (*)(int);
  using GetFrame = PyFrameObject* (*)();
  using FrameGetBack = PyFrameObject* (*)(PyFrameObject*);
  using FrameGetCode = PyCodeObject* (*)(PyFrameObject*);
  using FrameGetLine = int (*)(PyFrameObject*);
  using DecRef = void (*)(PyObject*);
  static GILCheck gilCheck = reinterpret_cast<GILCheck>(dlsym(RTLD_DEFAULT, "PyGILState_Check"));
  static GILEnsure gilEnsure = reinterpret_cast<GILEnsure>(dlsym(RTLD_DEFAULT, "PyGILState_Ensure"));
  static GILRelease gilRelease = reinterpret_cast<GILRelease>(dlsym(RTLD_DEFAULT, "PyGILState_Release"));
  static GetFrame getFrame = reinterpret_cast<GetFrame>(dlsym(RTLD_DEFAULT, "PyEval_GetFrame"));
  static FrameGetBack getBack = reinterpret_cast<FrameGetBack>(dlsym(RTLD_DEFAULT, "PyFrame_GetBack"));
  static FrameGetCode getCode = reinterpret_cast<FrameGetCode>(dlsym(RTLD_DEFAULT, "PyFrame_GetCode"));
  static FrameGetLine getLine = reinterpret_cast<FrameGetLine>(dlsym(RTLD_DEFAULT, "PyFrame_GetLineNumber"));
  static DecRef decRef = reinterpret_cast<DecRef>(dlsym(RTLD_DEFAULT, "Py_DecRef"));
  if (!gilCheck || !gilEnsure || !gilRelease || !getFrame || !getBack || !getCode ||
      !getLine || !decRef)
    return 0;
  const bool alreadyHeld = gilCheck();
  const int gilState = alreadyHeld ? 0 : gilEnsure();
  uint64_t h = 1469598103934665603ULL;
  bool any = false;
  PyFrameObject* frame = getFrame();  // borrowed reference
  bool ownedFrame = false;
  for (int depth = 0; frame && depth < kMaxPythonFrames; depth++) {
    if (PyCodeObject* code = getCode(frame)) {  // new reference
      const uintptr_t ptr = reinterpret_cast<uintptr_t>(code);
      const int line = getLine(frame);
      h = hashBytes(h, &ptr, sizeof ptr);
      h = hashBytes(h, &line, sizeof line);
      any = true;
      decRef(reinterpret_cast<PyObject*>(code));
    }
    PyFrameObject* back = getBack(frame);  // new reference
    if (ownedFrame) decRef(reinterpret_cast<PyObject*>(frame));
    frame = back;
    ownedFrame = frame != nullptr;
  }
  if (ownedFrame) decRef(reinterpret_cast<PyObject*>(frame));
  if (!alreadyHeld) gilRelease(gilState);
  return any ? (h ? h : 1) : 0;
}

// The kernel a launch callback launches (CUfunction or host stub), 0 if none
uintptr_t launchedKernel(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                         const CUpti_CallbackData* cb) {
  const void* p = cb->functionParams;
  if (p == nullptr) return 0;
  if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
    switch (cbid) {
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
        return reinterpret_cast<uintptr_t>(static_cast<const cuLaunchKernel_params*>(p)->f);
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
        return reinterpret_cast<uintptr_t>(static_cast<const cuLaunchKernelEx_params*>(p)->f);
      default: return 0;
    }
  }
  switch (cbid) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
      return reinterpret_cast<uintptr_t>(static_cast<const cudaLaunchKernel_v7000_params*>(p)->func);
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
      return reinterpret_cast<uintptr_t>(
          static_cast<const cudaLaunchKernelExC_v11060_params*>(p)->func);
    default: return 0;
  }
}

// The innermost frames of a launch callback's backtrace are ours: this
// library, CUPTI, and the CUDA driver/runtime entry the app called. The
// analyzer drops those modules, but they still use up the backtrace's
// kMaxFrames, and how many there are depends on where the callback fires --
// a driver-level callback sits a few libcuda frames deeper than a runtime one,
// which cost the root of the stack its outermost frames. A launch callback
// therefore unwinds kInnerFrames further and strips them first.
constexpr int kInnerFrames = 32;
struct CodeRange { uintptr_t lo, hi; };

const std::vector<CodeRange>& innerRanges() {
  // first use is inside a CUDA API callback, when libcuda and libcudart are loaded
  static const std::vector<CodeRange>* ranges = [] {
    auto* v = new std::vector<CodeRange>;
    dl_iterate_phdr([](struct dl_phdr_info* info, size_t, void* out) -> int {
      const char* name = info->dlpi_name ? info->dlpi_name : "";
      const char* base = strrchr(name, '/');
      base = base ? base + 1 : name;
      if (!strstr(base, "libxpuperf") && !strstr(base, "libcupti") &&
          !strstr(base, "libcuda.so") && !strstr(base, "libcudart"))
        return 0;
      for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr)& ph = info->dlpi_phdr[i];
        if (ph.p_type == PT_LOAD && (ph.p_flags & PF_X))
          static_cast<std::vector<CodeRange>*>(out)->push_back(
              {info->dlpi_addr + ph.p_vaddr, info->dlpi_addr + ph.p_vaddr + ph.p_memsz});
      }
      return 0;
    }, v);
    return v;
  }();
  return *ranges;
}

bool innerFrame(void* pc) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(pc);
  for (const CodeRange& r : innerRanges())
    if (a >= r.lo && a < r.hi) return true;
  return false;
}

// ---- per-thread launch log --------------------------------------------------
// Every launch callback leaves one entry: its correlation id, the stack it is
// charged to (kNoStack when the governor let it through unsampled), its API
// and its CUPTI timestamp. Each launching thread appends to a log of its own,
// so the hot path takes no lock; dump() drains the logs into corr2stack and
// launches under the state lock. One writer per log and one reader (dump(),
// serialised by that lock): an entry is published by the release store of its
// chunk's count, and a new chunk by the release store of the full one's next.
constexpr uint32_t kNoStack = UINT32_MAX;
struct LaunchEntry { uint32_t corr, stackId, apiNameId; uint64_t ts; };
struct LaunchChunk {
  static constexpr uint32_t kCap = 4096;
  LaunchEntry e[kCap];
  std::atomic<uint32_t> n{0};
  std::atomic<LaunchChunk*> next{nullptr};
};
struct LaunchLog {
  LaunchChunk* tail;        // the writer's chunk
  LaunchChunk* read;        // dump()'s chunk and position in it
  uint32_t readPos = 0;
};
// every thread's log. On the heap and leaked, like State: dump() runs from an
// exit handler, after static destructors may already have run. Made on first
// use: xpuperfInit, a constructor function, can run before this file's
// dynamic initializers.
std::mutex& logsMu() { static std::mutex* m = new std::mutex; return *m; }
std::vector<LaunchLog*>& allLogs() { static auto* v = new std::vector<LaunchLog*>; return *v; }
thread_local LaunchLog* t_log = nullptr;

void logLaunch(uint32_t corr, uint32_t stackId, uint32_t apiNameId, uint64_t ts) {
  LaunchLog* log = t_log;
  if (log == nullptr) {
    log = new LaunchLog;
    log->tail = log->read = new LaunchChunk;
    std::lock_guard<std::mutex> lk(logsMu());
    allLogs().push_back(log);
    t_log = log;
  }
  LaunchChunk* c = log->tail;
  uint32_t n = c->n.load(std::memory_order_relaxed);
  if (n == LaunchChunk::kCap) {
    LaunchChunk* fresh = new LaunchChunk;
    c->next.store(fresh, std::memory_order_release);
    log->tail = c = fresh;
    n = 0;
  }
  c->e[n] = {corr, stackId, apiNameId, ts};
  c->n.store(n + 1, std::memory_order_release);
}

// Moves what the threads logged since the last call into s.corr2stack and
// s.launches, a thread's entries in the order it made them. Caller holds s.mu.
void drainLaunchLogs(State& s) {
  std::lock_guard<std::mutex> lk(logsMu());
  for (LaunchLog* log : allLogs()) {
    for (;;) {
      LaunchChunk* c = log->read;
      const uint32_t n = c->n.load(std::memory_order_acquire);
      for (; log->readPos < n; log->readPos++) {
        const LaunchEntry& e = c->e[log->readPos];
        s.launches.emplace_back(e.corr, e.ts);
        if (e.stackId != kNoStack) s.corr2stack.push_back({e.corr, e.stackId, e.apiNameId, e.ts});
      }
      LaunchChunk* next = c->next.load(std::memory_order_acquire);
      if (next == nullptr || log->readPos < LaunchChunk::kCap) break;
      log->read = next;
      log->readPos = 0;
    }
  }
}

// An API's interned name, cached per thread by (domain, cbid) so a launch does
// not take the state lock to look it up.
thread_local uint32_t t_apiIds[2][1024];  // name id + 1; 0 = not looked up yet
uint32_t apiNameId(CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const char* fn) {
  const int d = domain == CUPTI_CB_DOMAIN_DRIVER_API;
  if (cbid < 1024 && t_apiIds[d][cbid]) return t_apiIds[d][cbid] - 1;
  std::lock_guard<std::mutex> lk(g_state->mu);
  const uint32_t id = internName(fn);
  if (cbid < 1024) t_apiIds[d][cbid] = id + 1;
  return id;
}

// the stack this thread captured last, and for which correlation id
thread_local uint32_t t_lastCorr = 0, t_lastStack = 0;
thread_local bool t_haveLast = false;
thread_local uint64_t t_lastCaptureNs = 0;  // when this thread last resolved a stack
// launch-site key -> stack id, this thread's copy of State::siteIds. A pointer,
// leaked: a thread_local object would be destroyed at thread exit, and CUDA
// can still call back on the main thread while the process tears down.
thread_local std::unordered_map<uint64_t, uint32_t>* t_siteIds = nullptr;

void CUPTIAPI apiCallback(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                          const CUpti_CallbackData* cb) {
  if (g_state == nullptr || cb == nullptr) return;
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API && domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
  xpuperf_coz::onCallback(domain, cbid, cb);
  if (cb->callbackSite != CUPTI_API_ENTER || xpuperf_coz::isInjecting()) return;
  if (g_dutyCbMode.load(std::memory_order_relaxed)) {
    const int want = g_dutyWant.load(std::memory_order_relaxed);
    if (want != g_dutyApplied.load(std::memory_order_relaxed)) {
      activitySet(want != 0);
      g_dutyApplied.store(want, std::memory_order_relaxed);
    }
  }
  // any launch closes a tick window, also one outside a duty-cycle window
  g_tickCaught.store(true, std::memory_order_relaxed);
  if (!g_sampleGate.load(std::memory_order_relaxed)) return;  // duty-cycle 창 밖
  if (g_appCtx.load(std::memory_order_relaxed) == nullptr) {
    CUcontext c = nullptr;
    if (cuCtxGetCurrent(&c) == CUDA_SUCCESS && c) {
      g_appCtx.store(c, std::memory_order_relaxed);   // 시작은 플러셔 스레드가
    }
  }
  // COZ experiments don't use callchains — skip the backtrace so the tracer
  // perturbs the measured program as little as possible
  if (xpuperf_coz::isEnabled()) return;
  const char* fn = cb->functionName;
  if (fn == nullptr) return;
  if (strstr(fn, "Launch") == nullptr && strstr(fn, "Memcpy") == nullptr &&
      strstr(fn, "Memset") == nullptr)
    return;

  // every launch is logged with its time; only the callchain below is sampled
  uint64_t ts = 0;
  cuptiGetTimestamp(&ts);
  const uint32_t corr = cb->correlationId;
  const uint32_t api = apiNameId(domain, cbid, fn);
  const uint64_t seq = g_launchSeq.fetch_add(1, std::memory_order_relaxed);
  const uint64_t cb_t0 = monoNs();
  auto charge = [&](uint32_t stackId) {
    logLaunch(corr, stackId, api, ts);
    t_lastCorr = corr;
    t_lastStack = stackId;
    t_haveLast = true;
    g_sampled.fetch_add(1, std::memory_order_relaxed);
    g_cbNs.fetch_add(monoNs() - cb_t0, std::memory_order_relaxed);
  };

  // A runtime launch calls into the driver, and CUPTI reports that nested
  // driver call with the same correlation id: same launch, same callchain.
  // (Only with XPUPERF_CB_ALL=1; by default just the driver call is
  // subscribed, see enableLaunchCallbacks.)
  if (t_haveLast && t_lastCorr == corr) { charge(t_lastStack); return; }

  // XPUPERF_STACK_PERIOD_US: resolve a thread's callchain at most once per
  // period, the way perf takes one stack per tick; launches in between are
  // charged to the stack it resolved last. Every kernel record is still kept,
  // so GPU time stays exact -- only which callchain a kernel lands on becomes
  // a sample. HF generate issues ~32k launches per call through ~60 Python
  // frames, and walking them per launch below is its +66% GPU time.
  static const uint64_t stackPeriodNs = [] {
    const char* v = getenv("XPUPERF_STACK_PERIOD_US");
    return v && *v ? uint64_t(atoll(v)) * 1000ULL : 0ULL;
  }();
  // With the ticker the callbacks are already off between ticks, and the few
  // launches a window catches each get their own stack.
  if (stackPeriodNs && !g_cbTickUs && t_haveLast && cb_t0 - t_lastCaptureNs < stackPeriodNs) {
    charge(t_lastStack);
    return;
  }
  t_lastCaptureNs = cb_t0;

  // A launch site seen before -- same Python chain (code object + line), same
  // API, same kernel -- reuses its stack: the native unwind, ~4.5 us of the
  // ~5 us a capture costs, is skipped. Only Python threads are keyed: a native
  // caller has nothing cheap that tells its call sites apart.
  // XPUPERF_SITE_CACHE=0 (record --mode trace) unwinds every launch instead.
  static const bool siteCache = [] {
    const char* v = getenv("XPUPERF_SITE_CACHE");
    return !(v && *v == '0');
  }();
  uint64_t key = siteCache ? pythonChainKey() : 0;
  if (key) {
    const uint32_t c = cbid;
    const uintptr_t kern = launchedKernel(domain, cbid, cb);
    key = hashBytes(key, &domain, sizeof domain);
    key = hashBytes(key, &c, sizeof c);
    key = hashBytes(key, &kern, sizeof kern);
    if (t_siteIds == nullptr) t_siteIds = new std::unordered_map<uint64_t, uint32_t>;
    auto mine = t_siteIds->find(key);
    if (mine != t_siteIds->end()) { charge(mine->second); return; }
    uint32_t shared = kNoStack;
    {
      std::lock_guard<std::mutex> lk(g_state->mu);
      auto it = g_state->siteIds.find(key);
      if (it != g_state->siteIds.end()) shared = it->second;
    }
    if (shared != kNoStack) {
      t_siteIds->emplace(key, shared);
      charge(shared);
      return;
    }
  }

  // a new site: capture it, 1-in-N; N is steered by the overhead governor
  const uint32_t nth = g_sampleN.load(std::memory_order_relaxed);
  if (nth > 1 && seq % nth != 0) {
    logLaunch(corr, kNoStack, api, ts);
    return;
  }

  void* raw[kInnerFrames + kMaxFrames];
  const int got = backtrace(raw, kInnerFrames + kMaxFrames);
  int skip = 0;
  while (skip < got && innerFrame(raw[skip])) skip++;
  void** frames = raw + skip;
  const int n = std::min(got - skip, kMaxFrames);
  if (n <= 0) return;
  std::vector<PythonFrame> pythonFrames = capturePythonFrames();
  uint64_t h = hashFrames(frames, n);
  for (const auto& fr : pythonFrames) {
    h = hashBytes(h, fr.function.data(), fr.function.size());
    h = hashBytes(h, fr.filename.data(), fr.filename.size());
    h = hashBytes(h, &fr.line, sizeof(fr.line));
  }

  uint32_t id;
  {
    State& s = *g_state;
    std::lock_guard<std::mutex> lk(s.mu);
    s.cbSeen++;
    auto it = s.stackIds.find(h);
    if (it != s.stackIds.end()) {
      id = it->second;
    } else {
      id = static_cast<uint32_t>(s.stacks.size());
      s.stacks.push_back({std::vector<void*>(frames, frames + n), std::move(pythonFrames)});
      s.stackIds.emplace(h, id);
    }
    if (key) s.siteIds.emplace(key, id);
  }
  if (key) t_siteIds->emplace(key, id);
  charge(id);
}

void handleActivity(CUpti_Activity* rec) {
  // COZ mode keeps no trace — records only feed the experiment's busy tracking,
  // so skip the mutex/interning/storage entirely
  if (xpuperf_coz::isEnabled()) {
    switch (rec->kind) {
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
      case CUPTI_ACTIVITY_KIND_KERNEL: {
        auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(rec);
        const char* name = k->name ? k->name : "?";
        if (strcmp(name, "xpuperf_delay") != 0)
          xpuperf_coz::onActivity(name, k->streamId, k->start, k->end);
        break;
      }
      case CUPTI_ACTIVITY_KIND_MEMCPY: {
        auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(rec);
        xpuperf_coz::onActivity(nullptr, m->streamId, m->start, m->end);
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
      if (strcmp(name, "xpuperf_delay") == 0) break;  // our own spin kernels
      xpuperf_coz::onActivity(name, k->streamId, k->start, k->end);
      s.records.push_back({k->correlationId, 0, internName(name),
                           k->deviceId, k->streamId, k->start, k->end, 0});
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
      auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(rec);
      xpuperf_coz::onActivity(nullptr, m->streamId, m->start, m->end);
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
// (xpuperf CLI while the live flusher is rewriting) never see a torn file.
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

  const char* outEnv = getenv("XPUPERF_OUT");
  std::string dir = outEnv && *outEnv ? outEnv : "xpuperf.data";
  mkdir(dir.c_str(), 0755);
  // pid-prefixed so multi-process apps (vLLM MP, DDP) don't clobber each other
  std::string prefix = dir + "/" + std::to_string(getpid()) + ".";

  xpuperf_coz::dump(prefix, /*final=*/!quiet);  // live flush snapshots, exit finalizes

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
      // (CUPTI, CLOCK_REALTIME) pair: the Furiosa profiler stamps with realtime,
      // and npu-import maps its events onto the CUPTI timeline with this
      uint64_t crt0 = 0, crt1 = 0;
      cuptiGetTimestamp(&crt0);
      const uint64_t rt = npu::realtimeNs();
      cuptiGetTimestamp(&crt1);
      const uint64_t crt = crt0 / 2 + crt1 / 2;
      fprintf(f,
              "{\"pid\":%d,\"exe\":\"%s\",\"records\":%zu,\"stacks\":%zu,\"dropped\":%" PRIu64
              ",\"sample_n\":%u,\"launches\":%" PRIu64 ",\"sampled\":%" PRIu64
              ",\"overhead_pct\":%.2f,\"duty_on_ms\":%.3f,\"duty_period_ms\":%.3f"
              ",\"pc_period\":%u,\"pc_samples\":%" PRIu64 ",\"pc_dropped\":%" PRIu64
              ",\"pc_buffer_full\":%d"
              ",\"clk\":[[%" PRIu64 ",%" PRIu64 "],[%" PRIu64 ",%" PRIu64 "]]"
              ",\"clk_rt\":[%" PRIu64 ",%" PRIu64 "],\"npu_calls\":%zu%s}\n",
              getpid(), jsonEscape(exe).c_str(), s.records.size(), s.stacks.size(), s.dropped,
              g_sampleN.load(), g_launchSeq.load(), g_sampled.load(), g_overheadPct,
              g_dutyOn, g_dutyPeriod, g_pcPeriod, g_pcTotal, g_pcDropped, g_pcFull,
              g_clk0_cupti, g_clk0_raw, c1, r1, crt, rt, s.npuCalls.size(),
              g_cbTickUs ? (",\"cb_tick_us\":" + std::to_string(g_cbTickUs)).c_str() : "");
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
    // pc_samples.jsonl — aggregated by (mangled function, pc offset). The
    // analyser resolves offsets to source lines with nvdisasm.
    if (g_pcTotal) {
      const std::string pcPath = prefix + "pc_samples.jsonl";
      FILE* pf = fopen(pcPath.c_str(), "w");
      if (pf) {
        std::lock_guard<std::mutex> lk(g_pcMu);
        for (const auto& kv : g_pcAgg)
          fprintf(pf, "{\"fn\":\"%s\",\"pc\":%llu,\"n\":%llu}\n",
                  jsonEscape(kv.first.first).c_str(),
                  (unsigned long long)kv.first.second,
                  (unsigned long long)kv.second);
        fclose(pf);
      }
    }
    const std::string path = prefix + "names.jsonl";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dNames; i < s.names.size(); i++)
        fprintf(f, "{\"id\":%zu,\"name\":\"%s\"}\n", i, jsonEscape(s.names[i]).c_str());
      s.dNames = s.names.size();
      fclose(f);
    }
  }

  drainLaunchLogs(s);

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

  // npu_calls.jsonl — Python calls into the RNGD runtime (realtime ns)
  if (!s.npuCalls.empty() || s.dNpuCalls) {
    const std::string path = prefix + "npu_calls.jsonl";
    FILE* f = fopen(path.c_str(), s.dNpuCalls ? "a" : "w");
    if (f) {
      for (size_t i = s.dNpuCalls; i < s.npuCalls.size(); i++) {
        const auto& c = s.npuCalls[i];
        fprintf(f, "{\"b\":%" PRIu64 ",\"e\":%" PRIu64 ",\"tid\":%u,\"n\":%u,\"st\":%u",
                c.b, c.e, c.tid, c.nameId, c.stackId);
        if (c.graph) fprintf(f, ",\"g\":%u", c.graph);
        fprintf(f, "}\n");
      }
      s.dNpuCalls = s.npuCalls.size();
      fclose(f);
    }
  }

  // npu_counters.jsonl — PE group counter changes (realtime ns, device cycles)
  if (!s.npuCounters.empty() || s.dNpuCounters) {
    const std::string path = prefix + "npu_counters.jsonl";
    FILE* f = fopen(path.c_str(), s.dNpuCounters ? "a" : "w");
    if (f) {
      for (size_t i = s.dNpuCounters; i < s.npuCounters.size(); i++) {
        const auto& c = s.npuCounters[i];
        fprintf(f, "{\"t0\":%" PRIu64 ",\"t\":%" PRIu64 ",\"chip\":%u,\"pe\":%u,"
                   "\"pe_end\":%u,\"cyc\":%" PRIu64 ",\"task\":%" PRIu64 ",\"hz\":%" PRIu64
                   ",\"base\":%d}\n",
                c.t0, c.t, c.chip, c.pe, c.peEnd, c.cyc, c.task, c.hz, c.base ? 1 : 0);
      }
      s.dNpuCounters = s.npuCounters.size();
      fclose(f);
    }
  }

  // launches.txt — "corr launchTs" for every launch (corr2stack has 1-in-N)
  {
    const std::string path = prefix + "launches.txt";
    FILE* f = fopen(path.c_str(), s.dumpedOnce ? "a" : "w");
    if (f) {
      for (size_t i = s.dLaunches; i < s.launches.size(); i++)
        fprintf(f, "%u %" PRIu64 "\n", s.launches[i].first, s.launches[i].second);
      s.dLaunches = s.launches.size();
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

  // marks.jsonl — xpuperf_mark() events (request boundaries etc.), CUPTI clock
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
          "[xpuperf] wrote %s: %zu GPU records, %zu unique stacks, %zu launches "
          "(%" PRIu64 " API callbacks)",
          dir.c_str(), s.records.size(), s.stacks.size(), s.corr2stack.size(), s.cbSeen);
  if (s.dropped) fprintf(stderr, " (%" PRIu64 " activity records DROPPED)", s.dropped);
  fprintf(stderr, "\n");
}

void atExitHandler() {
  if (g_dutyPeriod > 0) {
    g_dutyStop.store(true, std::memory_order_relaxed);
    activitySet(true);   // 창 밖에서 flush 하면 버퍼가 회수되지 않는다
  }
  pcStop();
  cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  dump();
}

// ---- PC sampling ----------------------------------------------------------
// XPUPERF_PC=<period> turns on warp-PC sampling in CONTINUOUS mode, which is
// what makes it usable outside a lab: kernels stay concurrent, so the timing
// the Activity trace records is not distorted (measured: 0% steady-state, plus
// a one-time ~250 ms setup at the first launch after enabling).
//
// Continuous mode pins correlationId to 0 — with several kernels in flight the
// hardware cannot say which launch a sample belongs to. That is not a problem
// here, because the launch callback already maps a *kernel name* to its CPU
// callchain; PC samples join on the name and extend that chain past the kernel
// into source lines. What continuous mode cannot give is per-launch or
// per-request attribution of the inside of a kernel.
//
// Drained once, at exit, and only from the thread that owns the context.
//
// Two other places were tried and both corrupt the heap with
// "malloc_consolidate(): unaligned fastbin chunk detected": a periodic drain
// from the flusher thread, and a drain from inside the CUDA API callback every
// N launches. The callback runs inside the driver's own call frame, so calling
// cuptiPCSamplingGetData there re-enters CUPTI while it is mid-operation; the
// flusher thread races the context's CUDA activity for the same reason. Until
// there is a point on the app thread that is outside every CUDA call, this
// drains at exit only.
//
// The cost of that is real and measured: sampling is per-SM, so production
// scales with occupancy, and past roughly 4e7 samples/s the collected count
// starts falling instead of rising -- 24% of the linear expectation at 188
// blocks, 10% at 376 -- with droppedSamples and hardwareBufferFull both left
// at zero. Raise XPUPERF_PC (a longer period, fewer samples) on a workload
// that fills the GPU.
CUpti_PCSamplingData g_pcData{};

void pcDrain() {
  if (!g_pcOn.load(std::memory_order_relaxed)) return;
  CUcontext ctx = g_appCtx.load(std::memory_order_relaxed);
  if (!ctx) return;
  std::lock_guard<std::mutex> lk(g_pcMu);
  for (int guard = 0; guard < 4096; ++guard) {
    CUpti_PCSamplingGetDataParams gp = {CUpti_PCSamplingGetDataParamsSize};
    gp.ctx = ctx;
    gp.pcSamplingData = &g_pcData;
    if (cuptiPCSamplingGetData(&gp) != CUPTI_SUCCESS) return;
    if (g_pcData.hardwareBufferFull) g_pcFull = 1;
    g_pcDropped += g_pcData.droppedSamples;
    for (size_t i = 0; i < g_pcData.totalNumPcs; ++i) {
      CUpti_PCSamplingPCData* d = &g_pcData.pPcData[i];
      uint64_t n = 0;
      for (size_t k = 0; k < d->stallReasonCount; ++k) n += d->stallReason[k].samples;
      if (!n) continue;
      const uint64_t off = d->pcOffset;           // packed field: copy, do not bind
      const std::string fn = d->functionName ? d->functionName : "?";
      g_pcAgg[{fn, off}] += n;
      g_pcTotal += n;
    }
    if (g_pcData.totalNumPcs == 0 || g_pcData.remainingNumPcs == 0) return;
  }
}

void pcStart() {
  const char* e = getenv("XPUPERF_PC");
  if (!e || !*e) return;
  uint32_t period = (uint32_t)atoi(e);
  if (period < 5 || period > 31) period = 12;   // 2^period cycles; 12 is a sane default
  CUcontext ctx = g_appCtx.load(std::memory_order_relaxed);
  if (!ctx) return;
  CUpti_PCSamplingEnableParams ep = {CUpti_PCSamplingEnableParamsSize};
  ep.ctx = ctx;
  if (CUptiResult r = cuptiPCSamplingEnable(&ep); r != CUPTI_SUCCESS) {
    const char* es = nullptr; cuptiGetResultString(r, &es);
    fprintf(stderr, "[xpuperf] PC sampling: enable failed: %s\n", es ? es : "?");
    return;
  }
  size_t nStall = 0;
  CUpti_PCSamplingGetNumStallReasonsParams np = {CUpti_PCSamplingGetNumStallReasonsParamsSize};
  np.ctx = ctx; np.numStallReasons = &nStall;
  cuptiPCSamplingGetNumStallReasons(&np);

  const size_t kPcs = 100000;
  g_pcData.size = sizeof(CUpti_PCSamplingData);
  g_pcData.collectNumPcs = kPcs;
  g_pcData.pPcData = (CUpti_PCSamplingPCData*)calloc(kPcs, sizeof(CUpti_PCSamplingPCData));
  for (size_t i = 0; i < kPcs; ++i)
    g_pcData.pPcData[i].stallReason =
        (CUpti_PCSamplingStallReason*)calloc(nStall ? nStall : 1,
                                             sizeof(CUpti_PCSamplingStallReason));

  CUpti_PCSamplingConfigurationInfo c[6] = {};
  c[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
  c[0].attributeData.collectionModeData.collectionMode =
      CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS;
  c[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
  c[1].attributeData.samplingPeriodData.samplingPeriod = period;
  c[2].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
  c[2].attributeData.hardwareBufferSizeData.hardwareBufferSize = 1024ull * 1024 * 1024;
  c[3].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
  c[3].attributeData.scratchBufferSizeData.scratchBufferSize = 256 * 1024 * 1024;
  c[4].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN;
  c[4].attributeData.workerThreadPeriodicSleepSpanData.workerThreadPeriodicSleepSpan = 1;
  c[5].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
  c[5].attributeData.samplingDataBufferData.samplingDataBuffer = &g_pcData;
  CUpti_PCSamplingConfigurationInfoParams cp = {CUpti_PCSamplingConfigurationInfoParamsSize};
  cp.ctx = ctx; cp.numAttributes = 6; cp.pPCSamplingConfigurationInfo = c;
  if (CUptiResult r = cuptiPCSamplingSetConfigurationAttribute(&cp); r != CUPTI_SUCCESS) {
    const char* es = nullptr; cuptiGetResultString(r, &es);
    fprintf(stderr, "[xpuperf] PC sampling: configure failed: %s\n", es ? es : "?");
    return;
  }
  g_pcPeriod = period;
  g_pcOn.store(true);
  fprintf(stderr, "[xpuperf] PC sampling on: continuous, 2^%u cycles, %zu stall reasons\n",
          period, nStall);
}

void pcStop() {
  if (!g_pcOn.load()) {
    if (getenv("XPUPERF_PC"))
      fprintf(stderr, "[xpuperf] PC sampling requested but never started "
                      "(no CUDA context appeared in time)\n");
    return;
  }
  pcDrain();
  // A silent truncation is worse than a loud one: CUPTI reports an overrun by
  // handing back zero PCs, so say so rather than letting the numbers look thin.
  if (g_pcFull || g_pcDropped)
    fprintf(stderr, "[xpuperf] PC sampling: %" PRIu64 " samples, %" PRIu64
                    " dropped%s — raise XPUPERF_PC (fewer samples) or drain "
                    "from the app thread\n",
            g_pcTotal, g_pcDropped, g_pcFull ? ", hardware buffer filled" : "");
  else if (g_pcTotal)
    fprintf(stderr, "[xpuperf] PC sampling: %" PRIu64 " samples over %zu PCs\n",
            g_pcTotal, g_pcAgg.size());
  if (CUcontext ctx = g_appCtx.load(std::memory_order_relaxed)) {
    CUpti_PCSamplingDisableParams dp = {CUpti_PCSamplingDisableParamsSize};
    dp.ctx = ctx;
    cuptiPCSamplingDisable(&dp);
  }
  g_pcOn.store(false);
}

// ---- live mode: periodic dump for servers that never exit -------------------
// XPUPERF_FLUSH_SEC=N spawns a thread that flushes (non-forced — forced flush
// emits in-flight kernels with timestamp 0, see README) and rewrites the dump
// every N seconds. SIGUSR2 forces an immediate dump between intervals.
std::atomic<bool> g_flushReq{false};
void sigusr2Handler(int) { g_flushReq.store(true); }

// ---- duty-cycle GPU sampling ----------------------------------------------
// The GPU timeline is normally recorded exhaustively: the hardware timestamps
// every kernel, so there is nothing to sample and the totals carry no sampling
// error. XPUPERF_SAMPLE="<on_ms>:<period_ms>" disables the activity kinds
// outside the window — the closest a GPU can come to perf's periodic sampling,
// because the Activity API has no rate knob: a kind is recorded in full or not
// at all (only the PC Sampling API takes a period, and it samples warp PCs
// inside kernels, a different question).
//
// Measured (torch_example, PRO 6000, CUDA 12.8): once runs are interleaved and
// scored against the adjacent baseline, the duty cycle costs about the same
// as exhaustive recording — within noise of it. An earlier "+75%" reading was
// an artifact of running configurations in blocks while the machine drifted
// ~+1 s/min; it disappeared under interleaving. Sampling therefore buys trace
// size, not time.
//
// What it does cost is safety. cuptiActivityDisable is not documented as
// thread-safe and races the driver when a background thread calls it while the
// CUDA thread is launching: SIGSEGV inside libcuda, reproduced at toggle #26 of
// one run. NVIDIA fixed "a potential deadlock while disabling
// CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL using cuptiActivityDisable" in CUDA
// 13.0 Update 1 — same call, same kind, not in this build. The "cb:" prefix
// moves the toggle onto the CUDA thread (applied inside the next API callback),
// where nothing runs concurrently with it. The documented protocol for a
// disable/re-enable pair also requires cuptiActivityFlushAll(1) in between,
// which this implementation does not do; a correct version would, and the
// forced flush would then be the dominant cost of every window.
//
// The callback is gated by the same window. Leaving it on would keep paying for
// backtraces while collecting no GPU record to attribute them to, and would
// leave orphan stacks in the dump.
void activitySet(bool on) {
  // Once the exit path has re-enabled collection, a late wake-up of the duty
  // thread must not disable it again — that race left the final flush with the
  // kinds disabled and lost the whole trace at low duty.
  if (!on && g_dutyStop.load(std::memory_order_relaxed)) return;
  const CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                      CUPTI_ACTIVITY_KIND_MEMCPY,
                                      CUPTI_ACTIVITY_KIND_MEMSET};
  for (CUpti_ActivityKind k : kinds) {
    CUptiResult r = on ? cuptiActivityEnable(k) : cuptiActivityDisable(k);
    if (r != CUPTI_SUCCESS) {
      const char* es = nullptr; cuptiGetResultString(r, &es);
      fprintf(stderr, "[xpuperf] activity %s kind %d: %s\n",
              on ? "enable" : "disable", (int)k, es ? es : "?");
    }
  }
  g_sampleGate.store(on, std::memory_order_relaxed);
}

void startDutyCycler() {
  const char* e = getenv("XPUPERF_SAMPLE");
  if (!e || !*e) return;
  double on = 0, period = 0;
  bool cbMode = false;
  if (strncmp(e, "cb:", 3) == 0) { cbMode = true; e += 3; }
  if (sscanf(e, "%lf:%lf", &on, &period) != 2 || on <= 0 || period <= on) {
    fprintf(stderr, "[xpuperf] bad XPUPERF_SAMPLE=%s (want <on_ms>:<period_ms>)\n", e);
    return;
  }
  g_dutyOn = on; g_dutyPeriod = period;
  g_dutyCbMode.store(cbMode);
  fprintf(stderr, "[xpuperf] duty-cycle sampling %.1f/%.1f ms (%.0f%% of wall)%s\n",
          on, period, 100.0 * on / period,
          cbMode ? " — toggled from the CUDA thread" : "");
  std::thread([on, period, cbMode] {
    // The phase is jittered each cycle. A fixed phase aliases against periodic
    // workloads — a training step of the same period would be sampled always at
    // the same point, or never.
    unsigned seed = (unsigned)monoNs();
    auto set = [cbMode](bool v) {
      if (cbMode) g_dutyWant.store(v ? 1 : 0, std::memory_order_relaxed);
      else        activitySet(v);
    };
    while (!g_dutyStop.load(std::memory_order_relaxed)) {
      set(false);
      double off = period - on;
      double jitter = off * ((rand_r(&seed) / (double)RAND_MAX) * 0.4 - 0.2);
      std::this_thread::sleep_for(
          std::chrono::duration<double, std::milli>(off + jitter));
      set(true);
      std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(on));
    }
  }).detach();
}

void startLiveFlusher() {
  const char* fenv = getenv("XPUPERF_FLUSH_SEC");
  double sec = fenv && *fenv ? atof(fenv) : 0.0;
  if (sec > 0 && sec < 0.2) sec = 0.2;
  const char* oenv = getenv("XPUPERF_MAX_OVERHEAD");
  const double budget = (oenv && *oenv ? atof(oenv) : 20.0) / 100.0;
  if (sec > 0) signal(SIGUSR2, sigusr2Handler);

  std::thread([sec, budget] {
    auto last = std::chrono::steady_clock::now();
    uint64_t lastCb = 0, lastT = monoNs();
    for (;;) {
      // PC sampling starts here rather than in the constructor, because it
      // needs a CUDA context and there is none until the app makes one. Poll
      // fast until it appears: on a 200 ms cadence a short run finishes before
      // sampling ever begins, and it does so silently.
      if (!g_pcOn.load(std::memory_order_relaxed) && getenv("XPUPERF_PC")) {
        for (int i = 0; i < 40 && !g_appCtx.load(std::memory_order_relaxed); ++i)
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (g_appCtx.load(std::memory_order_relaxed)) {
          static std::once_flag pcOnce;
          std::call_once(pcOnce, pcStart);
        }
      }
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
      // pcDrain is deliberately NOT called here. cuptiPCSamplingGetData from a
      // thread other than the one running CUDA corrupts the heap
      // (malloc_consolidate: unaligned fastbin chunk detected, reproduced), the
      // same family of failure as cuptiActivityDisable off-thread. Draining
      // happens once at exit, on the app's own thread.
      //
      // The cost of that: a long-running process can overrun the hardware
      // buffer, and CUPTI reports an overrun by returning zero PCs rather than
      // an error. g_pcFull records it so the analyser can say the trace was
      // truncated instead of quietly under-reporting. A server-friendly version
      // needs the app to call a drain hook from its own thread.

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
    fprintf(stderr, "[xpuperf] live mode: dump every %.1fs (SIGUSR2 to force)\n", sec);
  fprintf(stderr, "[xpuperf] overhead budget %.0f%% (callchain sampling adapts)\n",
          budget * 100.0);
}

void check(CUptiResult r, const char* what) {
  if (r != CUPTI_SUCCESS) {
    const char* es = nullptr;
    cuptiGetResultString(r, &es);
    fprintf(stderr, "[xpuperf] %s failed: %s\n", what, es ? es : "?");
  }
}

// Calls back only on the APIs apiCallback acts on -- launches, memcpys and
// memsets, by the same name test it applies -- and only at the driver level.
// Enabling the whole runtime and driver domains also called back on every
// cudaGetDevice, cuCtxGetCurrent and stream query PyTorch makes around a
// launch, and CUPTI charges for each of those before the callback's name test
// turns it away. A runtime launch (cudaLaunchKernel) reaches the driver
// (cuLaunchKernel) under the same correlation id, so the driver call alone
// sees every launch once instead of twice; it is also the entry the analyzer
// kept, being the later of the two. Runtime-only frames below it sit in
// libcudart, which the analyzer drops anyway. XPUPERF_CB_ALL=1 subscribes the
// whole domains again.
// driver launch/memcpy/memset ids; on the heap, the ticker uses them until exit,
// and made on first use for the same reason as allLogs()
std::vector<CUpti_CallbackId>& launchCbids() {
  static auto* v = new std::vector<CUpti_CallbackId>;
  return *v;
}

void enableLaunchCallbacks() {
  const char* all = getenv("XPUPERF_CB_ALL");
  if (all && *all == '1') {
    check(cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_RUNTIME_API), "enable runtime domain");
    check(cuptiEnableDomain(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API), "enable driver domain");
    return;
  }
  for (uint32_t id = 1; id < CUPTI_DRIVER_TRACE_CBID_SIZE; id++) {
    const char* name = nullptr;
    if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, id, &name) != CUPTI_SUCCESS ||
        name == nullptr)
      continue;  // an id this CUPTI does not know
    if (strstr(name, "Launch") || strstr(name, "Memcpy") || strstr(name, "Memset"))
      launchCbids().push_back(id);
  }
  for (CUpti_CallbackId id : launchCbids())
    cuptiEnableCallback(1, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id);
}

// XPUPERF_CB_TICK_US=<P> (record --mode sample): the launch callbacks are off
// except once per P, the way perf only looks at a thread when its timer fires.
// A ticker thread switches them on, waits for one launch to be caught (or one
// period to pass), and switches them off again. Kernels launched in between
// still get their activity records -- GPU time stays exact -- but no
// corr2stack entry; meta.json's cb_tick_us tells the analyzer to charge each
// one to the launch sampled last before it. What this saves is CUPTI's own
// dispatch into the callback, paid on every launch while it is enabled.
void setLaunchCallbacks(uint32_t on) {
  for (CUpti_CallbackId id : launchCbids())
    cuptiEnableCallback(on, g_subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id);
}

void startCallbackTicker() {
  const char* v = getenv("XPUPERF_CB_TICK_US");
  const char* all = getenv("XPUPERF_CB_ALL");
  if (!v || !*v || (all && *all == '1') || launchCbids().empty()) return;
  g_cbTickUs = std::max<uint64_t>(1, strtoull(v, nullptr, 10));
  // the callbacks start on: the first window is open until a launch is caught
  std::thread([] {
    prctl(PR_SET_TIMERSLACK, 1000UL);  // 1 us, or a 20 us sleep takes ~70 us
    const auto period = std::chrono::microseconds(g_cbTickUs);
    const auto poll = std::chrono::microseconds(std::max<uint64_t>(1, std::min<uint64_t>(20, g_cbTickUs / 10)));
    auto next = std::chrono::steady_clock::now();
    for (bool first = true;; first = false) {
      std::this_thread::sleep_until(next);
      if (!first) {
        g_tickCaught.store(false, std::memory_order_relaxed);
        setLaunchCallbacks(1);
      }
      const auto open = std::chrono::steady_clock::now();
      while (!g_tickCaught.load(std::memory_order_relaxed) &&
             (first || std::chrono::steady_clock::now() - open < period))
        std::this_thread::sleep_for(poll);
      setLaunchCallbacks(0);
      next += period;
      const auto now = std::chrono::steady_clock::now();
      if (next < now) next = now + period;  // a long window: skip missed ticks
    }
  }).detach();
}

// XPUPERF_HW_TRACE=1: kernel timestamps from the GPU's Hardware Event System
// instead of CUPTI's software instrumentation around every kernel -- which is
// what the kernel activity costs per launch. Blackwell only, and only in a
// CUPTI that has cuptiActivityEnableHWTrace (CUDA 12.9's libcupti 2025.1 or
// 13.x; this file builds against 12.8 headers, so it is looked up at run time).
// The API wants an initialised driver, and this runs before the app's first
// CUDA call, so cuInit is called here.
void enableHwTrace() {
  const char* e = getenv("XPUPERF_HW_TRACE");
  if (!e || *e != '1') return;
  using Fn = CUptiResult (*)(uint8_t);
  Fn fn = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "cuptiActivityEnableHWTrace"));
  if (fn == nullptr) {
    fprintf(stderr, "[xpuperf] XPUPERF_HW_TRACE: this libcupti has no "
                    "cuptiActivityEnableHWTrace (needs CUDA 12.9+ CUPTI)\n");
    return;
  }
  CUresult cr = cuInit(0);
  CUptiResult r = fn(1);
  const char* es = nullptr;
  cuptiGetResultString(r, &es);
  fprintf(stderr, "[xpuperf] hardware-event kernel timestamps: %s (cuInit %d)\n",
          r == CUPTI_SUCCESS ? "on" : (es ? es : "?"), (int)cr);
}

// XPUPERF_CRASH_BT=1: on SIGSEGV/SIGABRT print the native backtrace to stderr,
// then re-raise. A diagnostic only — an async-signal-unsafe backtrace is fine
// when the process is dying anyway, and it does not perturb timing the way a
// debugger does, which matters for a crash that only shows up intermittently.
void crashHandler(int sig) {
  void* frames[64];
  int n = backtrace(frames, 64);
  fprintf(stderr, "\n[xpuperf] *** signal %d (%s) in thread %ld, %d frames:\n",
          sig, sig == SIGSEGV ? "SIGSEGV" : sig == SIGABRT ? "SIGABRT" : "?",
          (long)syscall(SYS_gettid), n);
  backtrace_symbols_fd(frames, n, 2);
  fprintf(stderr, "[xpuperf] gate=%d duty=%.0f/%.0f pc=%" PRIu64 "\n",
          (int)g_sampleGate.load(), g_dutyOn, g_dutyPeriod, g_pcTotal);
  signal(sig, SIG_DFL);
  raise(sig);
}

void dump_atexit() { dump(); }

__attribute__((constructor)) void xpuperfInit() {
  if (const char* c = getenv("XPUPERF_CRASH_BT"); c && *c == '1') {
    signal(SIGSEGV, crashHandler);
    signal(SIGABRT, crashHandler);
  }
  // backtrace() lazily dlopens libgcc on first use; prime it here so the first
  // traced launch doesn't pay that cost inside the CUPTI callback.
  void* warm[4];
  backtrace(warm, 4);
  g_state = new State();  // leaked on purpose; see State comment

  // Diagnostics for what attaching costs: XPUPERF_NO_CUPTI=1 never attaches
  // CUPTI (the library is preloaded and does nothing on the GPU side),
  // XPUPERF_NO_ACTIVITY=1 attaches it but records no kernel activity.
  const char* noCupti = getenv("XPUPERF_NO_CUPTI");
  if (noCupti && *noCupti == '1') {
    fprintf(stderr, "[xpuperf] XPUPERF_NO_CUPTI=1: CUPTI not attached\n");
    npu::startNpuPoller();
    atexit(dump_atexit);
    return;
  }
  CUptiResult r = cuptiSubscribe(&g_subscriber, (CUpti_CallbackFunc)apiCallback, nullptr);
  if (r != CUPTI_SUCCESS) {
    const char* es = nullptr;
    cuptiGetResultString(r, &es);
    fprintf(stderr, "[xpuperf] cuptiSubscribe failed: %s (another profiler active?) — "
                    "GPU tracing off, NPU/marks still recorded\n", es ? es : "?");
    npu::startNpuPoller();
    atexit(dump_atexit);
    return;
  }
  clockPair(&g_clk0_cupti, &g_clk0_raw);
  xpuperf_coz::init();
  if (xpuperf_coz::isEnabled()) {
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
    enableLaunchCallbacks();
    startCallbackTicker();
  }
  enableHwTrace();
  const char* noAct = getenv("XPUPERF_NO_ACTIVITY");
  if (noAct && *noAct == '1') {
    fprintf(stderr, "[xpuperf] XPUPERF_NO_ACTIVITY=1: no kernel/memcpy/memset activity\n");
  } else {
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "enable kernel activity");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "enable memcpy activity");
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET), "enable memset activity");
  }
  check(cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted), "register buffers");
  atexit(atExitHandler);
  startDutyCycler();
  startLiveFlusher();
  npu::startNpuPoller();
  fprintf(stderr, "[xpuperf] tracing enabled (pid %d)\n", getpid());
}

}  // namespace

// Install the NPU host-call hook on the calling Python thread. Must run with the
// GIL held -- from Python use ctypes.PyDLL, not CDLL, which drops the GIL.
extern "C" int xpuperf_npu_install() {
  using Tracefunc = int (*)(PyObject*, PyFrameObject*, int, PyObject*);
  using SetProfile = void (*)(Tracefunc, PyObject*);
  static SetProfile setProfile = reinterpret_cast<SetProfile>(dlsym(RTLD_DEFAULT, "PyEval_SetProfile"));
  if (setProfile == nullptr || g_state == nullptr) return -1;
  setProfile(npu::profileHook, nullptr);
  return 0;
}

// Explicit NPU calls, for wrappers around a framework's submit path (what
// python/npu_site/sitecustomize.py does for furiosa-torch by default): far
// cheaper than the profile hook, which makes CPython take its slow path on
// every call in the process. Calls nest per thread; call with the GIL held
// (ctypes.PyDLL). skip_py drops the caller's own innermost Python frames;
// graph tags the call with the compiled graph it submits (npu_graphs.jsonl).
extern "C" void xpuperf_npu_begin_graph(const char* name, int skip_py, uint32_t graph) {
  if (g_state == nullptr || name == nullptr) return;
  uint32_t id;
  {
    std::lock_guard<std::mutex> lk(g_state->mu);
    id = internName(name);
  }
  npu::callBegin(reinterpret_cast<const void*>(&npu::t_pending), id, skip_py, graph);
}

extern "C" void xpuperf_npu_begin(const char* name, int skip_py) {
  xpuperf_npu_begin_graph(name, skip_py, 0);
}

extern "C" void xpuperf_npu_end() {
  if (g_state == nullptr) return;
  npu::callEnd(reinterpret_cast<const void*>(&npu::t_pending));
}

// Marker API: timestamped named event on the CUPTI clock, dumped to
// <pid>.marks.jsonl. Request attribution uses "req:<id>:B[:label]" /
// "req:<id>:E" pairs (see python/xpuperf_asgi.py and `xpuperf requests`).
// Callable from any language via dlsym/ctypes; cheap enough for per-request use.
extern "C" void xpuperf_mark(const char* name) {
  if (g_state == nullptr || name == nullptr) return;
  uint64_t ts = 0;
  cuptiGetTimestamp(&ts);
  std::lock_guard<std::mutex> lk(g_state->mu);
  g_state->marks.emplace_back(ts, name);
}
