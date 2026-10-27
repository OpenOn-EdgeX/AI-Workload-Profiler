// xpuperf_coz.cpp — online causal profiling (COZ for GPU).
//
// Virtual speedup of a target (kernel-name substring or CUPTI stream id):
// whenever the target executes on the GPU, everything else must fall behind by
// p% of that time. We accumulate that as a global "delay debt" and pay it:
//   * GPU side: before every non-target kernel launch, a spin kernel
//     (%globaltimer-based, so no clock calibration) is enqueued on that stream
//     for the stream's unpaid share of the debt.
//   * CPU side: on exit of every *Synchronize API, the calling thread sleeps
//     its unpaid share.
// A scheduler thread cycles virtual-speedup percentages (baseline p=0 rounds
// interleaved), snapshotting user progress-point counters per round. The
// per-round records go to <out>/<pid>.coz.jsonl; `xpuperf coz` turns them into
// a measured causal-speedup curve.
//
// Enable with XPUPERF_COZ=kernel:<substr> or XPUPERF_COZ=stream:<id>.
// Tunables: XPUPERF_COZ_PS (default "0,10,0,25,0,50,0,75"),
//           XPUPERF_COZ_ROUND_MS (default 300), XPUPERF_COZ_WARMUP_MS (1000).

#include <cuda.h>
#include <cupti.h>  // pulls in generated_cuda_meta.h (launch param structs)

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

namespace xpuperf_coz {

constexpr uint64_t kMinChunkNs = 30'000;      // don't inject/sleep below this
// Cap per-launch spin size: debt arrives in flush-period lumps, and a single
// multi-ms spin between two sync points serializes against the other executors
// instead of overlapping (COZ delays must be spread smoothly)
constexpr uint64_t kMaxGpuChunkNs = 200'000;
constexpr uint64_t kMaxCpuSleepNs = 100'000'000;

const char* kDelayPtx =
    ".version 7.0\n"
    ".target sm_52\n"
    ".address_size 64\n"
    ".visible .entry xpuperf_delay(.param .u64 _ns)\n"
    "{\n"
    "  .reg .pred %p1;\n"
    "  .reg .u64 %ns, %t0, %t1, %d;\n"
    "  ld.param.u64 %ns, [_ns];\n"
    "  mov.u64 %t0, %globaltimer;\n"
    "$L_spin:\n"
    "  mov.u64 %t1, %globaltimer;\n"
    "  sub.u64 %d, %t1, %t0;\n"
    "  setp.lt.u64 %p1, %d, %ns;\n"
    "  @%p1 bra $L_spin;\n"
    "  ret;\n"
    "}\n";

struct Progress {
  char name[64];
  std::atomic<uint64_t> count{0};
};

// Progress points and GPU work often live in different processes — vLLM counts
// requests in the APIServer but runs kernels in EngineCore, and a per-process
// counter leaves the scheduler with progress=0 forever. So the counters live in
// a small mmap'd file under $XPUPERF_OUT that every process in the job shares.
struct SharedProgress {
  std::atomic<int> n;
  Progress slot[8];
};
SharedProgress* g_shared = nullptr;

void openSharedProgress() {
  const char* outEnv = getenv("XPUPERF_OUT");
  std::string dir = outEnv && *outEnv ? outEnv : "xpuperf.data";
  mkdir(dir.c_str(), 0777);
  std::string path = dir + "/progress.shm";
  int fd = open(path.c_str(), O_RDWR | O_CREAT, 0666);
  if (fd < 0) return;
  if (ftruncate(fd, sizeof(SharedProgress)) == 0) {
    void* p = mmap(nullptr, sizeof(SharedProgress), PROT_READ | PROT_WRITE,
                   MAP_SHARED, fd, 0);
    if (p != MAP_FAILED) g_shared = static_cast<SharedProgress*>(p);
  }
  close(fd);
}

struct Round {
  double p;
  uint64_t startTs, endTs;
  uint64_t tbusy;          // target busy ns observed during round
  uint64_t injGpu, injCpu; // delay actually injected
  uint64_t prog[8];        // progress counter snapshot deltas
};

struct State {
  bool enabled = false;
  bool targetIsStream = false;
  std::string targetSubstr;
  uint32_t targetStream = 0;

  std::vector<double> ps{0, 10, 0, 25, 0, 50, 0, 75};
  uint64_t roundNs = 300'000'000;
  uint64_t warmupNs = 1'000'000'000;

  std::atomic<double> curP{0.0};
  std::atomic<uint64_t> actSeen{0}, actTarget{0};  // activity records (debug)
  std::atomic<uint64_t> actTargetInP{0}, lagSum{0}, lagMax{0};
  // Slow-target mode (XPUPERF_COZ_SLOW=1): instead of delaying every other
  // executor, make the target itself p% slower by queueing a spin right before
  // it on its own stream. Delay-everyone-else has nowhere to land when the
  // workload is one serial stream with few sync points (vLLM decode): the GPU
  // path is barred by the COZ invariant and the CPU path is forgiven at every
  // sync. Slowing the target is a real, measurable perturbation, and the
  // throughput slope it produces is the same sensitivity, read from the other
  // side (locally linear, so speedup ≈ −slowdown for small p).
  bool slowTarget = false;
  std::atomic<uint64_t> targetDurEma{0};

  std::atomic<uint64_t> targetBusy{0};   // cumulative ns target executed (p>0 rounds)
  std::atomic<uint64_t> debt{0};         // cumulative delay everyone owes, ns
  std::atomic<uint64_t> injGpu{0}, injCpu{0};

  std::mutex mu;                          // guards maps below
  std::map<CUcontext, CUfunction> delayFn;
  std::map<CUstream, uint64_t> paidStream;
  std::map<CUstream, uint32_t> sidCache;  // cuptiGetStreamIdEx is slow; call once
  // streams the target executes on: the target's executor must NEVER be
  // delayed (COZ invariant) — a spin queued before a same-stream non-target
  // kernel would push the target itself back
  std::set<uint32_t> targetSids;

  // Delay pacing, two constraints learned the hard way:
  //  * debt arrives in flush-period lumps and app launches come in bursts —
  //    paying raw "due" at launch time concentrates multi-ms spins between two
  //    sync points, which serializes against the target instead of overlapping
  //    -> payments are throttled by a token bucket refilled at the EMA debt rate
  //  * a spin dripped while a stream is idle extends nothing (absorbed free)
  //    -> payments trigger only at launch sites, so a spin always has real work
  //       queued right behind it
  std::map<CUstream, CUcontext> streamCtx;   // non-target streams seen (mu)
  std::map<CUstream, double> allowance;      // token bucket per stream (mu)
  struct Shot { CUcontext ctx; CUstream stream; uint64_t ns; };
  std::deque<Shot> injQ;                     // (mu) drained by pacer thread
  pthread_t injThread;

  std::vector<Round> rounds;
  std::mutex roundsMu;
  pthread_t thread;
  std::atomic<bool> stop{false};
};
State* g = nullptr;
thread_local bool tl_injecting = false;
thread_local uint64_t tl_paidCpu = 0;
thread_local bool tl_paidInit = false;
std::atomic<uint64_t> g_lastSyncFlush{0};

uint64_t nowTs() {
  uint64_t t = 0;
  cuptiGetTimestamp(&t);
  return t;
}

// ---- progress points (exported; header binds weakly) ----
extern "C" void xpuperf_progress(const char* name) {
  // The counting process may be a sibling that never touches the GPU (no COZ
  // state of its own), so this must work off the shared region alone.
  if (g_shared == nullptr) {
    static std::once_flag once;
    std::call_once(once, openSharedProgress);
    if (g_shared == nullptr) return;
  }
  SharedProgress& s = *g_shared;
  for (int pass = 0; pass < 2; pass++) {
    int n = s.n.load(std::memory_order_acquire);
    for (int i = 0; i < n && i < 8; i++)
      if (strncmp(s.slot[i].name, name, sizeof(s.slot[i].name)) == 0) {
        s.slot[i].count.fetch_add(1, std::memory_order_relaxed);
        return;
      }
    if (pass || n >= 8) return;
    int idx = s.n.fetch_add(1, std::memory_order_acq_rel);  // claim a slot
    if (idx >= 8) return;
    strncpy(s.slot[idx].name, name, sizeof(s.slot[idx].name) - 1);
    s.slot[idx].count.fetch_add(1, std::memory_order_relaxed);
    return;
  }
}

// ---- delay pacer ----
CUfunction delayFnLocked(CUcontext ctx) {
  auto it = g->delayFn.find(ctx);
  if (it != g->delayFn.end()) return it->second;
  CUmodule mod = nullptr;
  CUfunction fn = nullptr;
  cuCtxPushCurrent(ctx);
  if (cuModuleLoadData(&mod, kDelayPtx) == CUDA_SUCCESS)
    cuModuleGetFunction(&fn, mod, "xpuperf_delay");
  cuCtxPopCurrent(nullptr);
  g->delayFn[ctx] = fn;  // cache nullptr on failure too
  return fn;
}

void* injectorMain(void*) {
  tl_injecting = true;  // suppress our own callbacks on this thread
  constexpr uint64_t kTickUs = 250;
  uint64_t lastDebt = 0, lastT = nowTs();
  double rate = 0.0;  // EMA of debt accrual, ns of debt per ns of wall
  while (!g->stop.load()) {
    usleep(kTickUs);
    uint64_t now = nowTs();
    uint64_t debt = g->debt.load(std::memory_order_relaxed);
    double dt = (double)(now - lastT);
    if (dt <= 0) continue;
    double inst = debt > lastDebt ? (double)(debt - lastDebt) / dt : 0.0;
    // ~10ms time constant: smooths the flush-period lumps in debt arrival
    double alpha = dt / 10e6;
    if (alpha > 1) alpha = 1;
    rate += alpha * (inst - rate);
    lastDebt = debt;
    lastT = now;

    struct Launch { CUfunction fn; CUcontext ctx; CUstream stream; uint64_t ns; };
    std::vector<Launch> shots;
    {
      std::lock_guard<std::mutex> lk(g->mu);
      // refill token buckets; payment itself happens at launch sites
      for (auto& kv : g->streamCtx) {
        double& allow = g->allowance[kv.first];
        allow += rate * dt;
        if (allow > 1e6) allow = 1e6;  // cap: one flush period's worth
      }
      while (!g->injQ.empty()) {
        auto& p = g->injQ.front();
        CUfunction fn = delayFnLocked(p.ctx);
        if (fn != nullptr) shots.push_back({fn, p.ctx, p.stream, p.ns});
        g->injQ.pop_front();
      }
    }
    for (auto& s : shots) {
      void* params[1] = {&s.ns};
      cuCtxPushCurrent(s.ctx);
      CUresult r = cuLaunchKernel(s.fn, 1, 1, 1, 1, 1, 1, 0, s.stream, params,
                                  nullptr);
      cuCtxPopCurrent(nullptr);
      if (r == CUDA_SUCCESS) g->injGpu.fetch_add(s.ns, std::memory_order_relaxed);
    }
  }
  return nullptr;
}

// stream handle out of the driver-API launch params, per cbid
bool launchStreamOf(CUpti_CallbackId cbid, const void* params, CUstream* out) {
  switch (cbid) {
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
      *out = ((const cuLaunchKernel_params*)params)->hStream;
      return true;
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
      auto* cfg = ((const cuLaunchKernelEx_params*)params)->config;
      if (cfg == nullptr) return false;
      *out = cfg->hStream;
      return true;
    }
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
    case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
      *out = ((const cuLaunchCooperativeKernel_params*)params)->hStream;
      return true;
    case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
    case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
      *out = ((const cuGraphLaunch_params*)params)->hStream;
      return true;
    default:
      return false;
  }
}

// true if this launch's stream (or the launch itself) belongs to the target's
// executor and therefore must not be delayed. Caller holds g->mu.
bool onTargetExecutorLocked(const CUpti_CallbackData* cb, CUcontext ctx,
                            CUstream stream) {
  auto it = g->sidCache.find(stream);
  if (it == g->sidCache.end()) {
    uint32_t sid = UINT32_MAX;
    cuptiGetStreamIdEx(ctx, stream, 0, &sid);
    it = g->sidCache.emplace(stream, sid).first;
  }
  if (g->targetSids.count(it->second)) return true;
  // before the first target activity record arrives, fall back to symbol match
  return !g->targetIsStream && cb->symbolName != nullptr &&
         strstr(cb->symbolName, g->targetSubstr.c_str()) != nullptr;
}

// ---- hooks called from xpuperf_preload's CUPTI callback ----
void onCallback(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                const CUpti_CallbackData* cb) {
  if (g == nullptr || !g->enabled || tl_injecting || cb == nullptr) return;

  // COZ rule: delay accrued while a thread is BLOCKED counts as already
  // experienced (its wait end wasn't moved by the target). So debt that piled
  // up during a sync wait is forgiven at exit; the thread pays only debt that
  // accrues while it is actively running (charged at its next launch call).
  if (cb->callbackSite == CUPTI_API_EXIT) {
    const char* fn = cb->functionName;
    if (fn && strstr(fn, "Synchronize")) {
      // pull fresh activity in (rate-limited) so the forgiveness covers the
      // work that actually finished during this wait
      uint64_t now = nowTs();
      uint64_t last = g_lastSyncFlush.load(std::memory_order_relaxed);
      if (now - last > 5'000'000 &&
          g_lastSyncFlush.compare_exchange_strong(last, now)) {
        tl_injecting = true;
        cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        tl_injecting = false;
      }
      tl_paidCpu = g->debt.load(std::memory_order_relaxed);
      tl_paidInit = true;
    }
    return;
  }

  if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
  if (g->curP.load(std::memory_order_relaxed) <= 0.0) return;
  CUstream stream = nullptr;
  if (!launchStreamOf(cbid, cb->functionParams, &stream)) return;

  if (g->slowTarget) {
    const char* sym = cb->symbolName;
    if (g->targetIsStream || sym == nullptr ||
        strstr(sym, g->targetSubstr.c_str()) == nullptr)
      return;  // only the target is slowed
    uint64_t ns = (uint64_t)(g->targetDurEma.load(std::memory_order_relaxed) *
                             g->curP.load(std::memory_order_relaxed) / 100.0);
    if (ns <= kMinChunkNs) return;
    CUfunction fn = nullptr;
    {
      std::lock_guard<std::mutex> lk(g->mu);
      fn = delayFnLocked(cb->context);
    }
    if (fn == nullptr) return;
    void* args[] = {&ns};
    tl_injecting = true;  // the spin is enqueued ahead of the target on its stream
    cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, stream, args, nullptr);
    tl_injecting = false;
    g->injGpu.fetch_add(ns, std::memory_order_relaxed);
    return;
  }

  // CPU share: pay while running, right before submitting more work
  {
    uint64_t debt = g->debt.load(std::memory_order_relaxed);
    if (!tl_paidInit) { tl_paidCpu = debt; tl_paidInit = true; }
    uint64_t due = debt - tl_paidCpu;
    if (due > kMinChunkNs) {
      if (due > kMaxCpuSleepNs) due = kMaxCpuSleepNs;
      tl_injecting = true;
      usleep(due / 1000);
      tl_injecting = false;
      tl_paidCpu += due;
      g->injCpu.fetch_add(due, std::memory_order_relaxed);
    }
  }

  // GPU share: pay up to the token-bucket allowance, right where real work is
  // being queued (a spin with no work behind it would be absorbed by idle)
  {
    std::lock_guard<std::mutex> lk(g->mu);
    if (onTargetExecutorLocked(cb, cb->context, stream)) return;
    if (!g->streamCtx.count(stream)) {
      g->streamCtx[stream] = cb->context;
      g->paidStream[stream] = g->debt.load(std::memory_order_relaxed);
      return;
    }
    uint64_t debt = g->debt.load(std::memory_order_relaxed);
    double& allow = g->allowance[stream];
    uint64_t due = debt - g->paidStream[stream];
    uint64_t pay = (uint64_t)(allow < (double)due ? allow : (double)due);
    if (pay > kMaxGpuChunkNs) pay = kMaxGpuChunkNs;
    if (pay <= kMinChunkNs) return;
    g->paidStream[stream] += pay;
    allow -= (double)pay;
    g->injQ.push_back({cb->context, stream, pay});
  }
}

// called from the activity handler for every finished kernel/memcpy/memset
void onActivity(const char* name, uint32_t streamId, uint64_t start, uint64_t end) {
  if (g == nullptr || !g->enabled) return;
  g->actSeen.fetch_add(1, std::memory_order_relaxed);
  bool isTarget = g->targetIsStream
                      ? streamId == g->targetStream
                      : (name && strstr(name, g->targetSubstr.c_str()) != nullptr);
  if (!isTarget) return;
  // records force-flushed while the kernel was still running carry zero or
  // garbage timestamps — drop them instead of poisoning the busy accounting
  if (end == 0 || end <= start) return;
  g->actTarget.fetch_add(1, std::memory_order_relaxed);
  uint64_t now = nowTs();
  uint64_t lag = now > end ? now - end : 0;
  g->lagSum.fetch_add(lag, std::memory_order_relaxed);
  uint64_t prev = g->lagMax.load(std::memory_order_relaxed);
  while (lag > prev && !g->lagMax.compare_exchange_weak(prev, lag)) {}
  if (g->curP.load(std::memory_order_relaxed) > 0)
    g->actTargetInP.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lk(g->mu);
    g->targetSids.insert(streamId);
  }
  uint64_t dur = end - start;
  uint64_t ema = g->targetDurEma.load(std::memory_order_relaxed);
  g->targetDurEma.store(ema ? (ema * 7 + dur) / 8 : dur, std::memory_order_relaxed);
  double p = g->curP.load(std::memory_order_relaxed);
  if (p <= 0.0) return;
  g->targetBusy.fetch_add(dur, std::memory_order_relaxed);
  if (!g->slowTarget)  // slow mode pays at the launch site instead
    g->debt.fetch_add((uint64_t)(dur * p / 100.0), std::memory_order_relaxed);
}

bool isInjecting() { return tl_injecting; }
bool isEnabled() { return g != nullptr && g->enabled; }

// ---- experiment scheduler ----
void* schedulerMain(void*) {
  usleep(g->warmupNs / 1000);
  size_t pi = 0;
  while (!g->stop.load()) {
    Round r{};
    r.p = g->ps[pi % g->ps.size()];
    pi++;
    // drain stale activity BEFORE arming p, so pre-round kernels aren't charged
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    // zero-init: a progress name may register mid-round (slow CUDA init), and
    // its end-of-round delta must not read an uninitialized snapshot slot
    uint64_t prog0[8] = {0};
    uint64_t tb0 = g->targetBusy.load();
    uint64_t ig0 = g->injGpu.load(), ic0 = g->injCpu.load();
    int np = g_shared ? g_shared->n.load() : 0;
    for (int i = 0; i < np && i < 8; i++) prog0[i] = g_shared->slot[i].count.load();
    r.startTs = nowTs();
    g->curP.store(r.p);

    // pump completed activity records so debt tracks target execution.
    // NEVER use a forced flush while kernels are in flight: it emits records
    // for still-running kernels with zero/garbage timestamps, and deep queues
    // (PyTorch: ~100ms) lose nearly everything. Valid-timestamp harvesting
    // happens at sync exits, where the queue is drained (see onCallback).
    uint64_t slept = 0;
    while (slept < g->roundNs && !g->stop.load()) {
      usleep(5'000);
      slept += 5'000'000;
      cuptiActivityFlushAll(0);
    }

    // flush BEFORE disarming p — kernels that finished in the last ~10ms must
    // still be charged to this round's debt/tbusy
    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
    g->curP.store(0.0);
    r.endTs = nowTs();
    r.tbusy = g->targetBusy.load() - tb0;
    r.injGpu = g->injGpu.load() - ig0;
    r.injCpu = g->injCpu.load() - ic0;
    np = g_shared ? g_shared->n.load() : 0;
    for (int i = 0; i < np && i < 8; i++)
      r.prog[i] = g_shared->slot[i].count.load() - prog0[i];
    {
      // forgive unpaid debt so rounds don't bleed into each other
      std::lock_guard<std::mutex> lk(g->mu);
      uint64_t debt = g->debt.load();
      for (auto& kv : g->paidStream) kv.second = debt;
      for (auto& kv : g->allowance) kv.second = 0.0;
    }
    std::lock_guard<std::mutex> lk(g->roundsMu);
    g->rounds.push_back(r);
  }
  return nullptr;
}

// ---- lifecycle, called from xpuperf_preload ----
void init() {
  const char* spec = getenv("XPUPERF_COZ");
  if (spec == nullptr || *spec == 0) return;
  g = new State();  // leaked on purpose, same reason as the tracer state
  if (strncmp(spec, "kernel:", 7) == 0) {
    g->targetSubstr = spec + 7;
  } else if (strncmp(spec, "stream:", 7) == 0) {
    g->targetIsStream = true;
    g->targetStream = (uint32_t)atoi(spec + 7);
    g->targetSids.insert(g->targetStream);
  } else {
    fprintf(stderr, "[xpuperf-coz] bad XPUPERF_COZ=%s (kernel:<substr>|stream:<id>)\n",
            spec);
    return;
  }
  if (const char* e = getenv("XPUPERF_COZ_PS")) {
    g->ps.clear();
    for (const char* q = e; *q;) {
      g->ps.push_back(atof(q));
      while (*q && *q != ',') q++;
      if (*q == ',') q++;
    }
    if (g->ps.empty()) g->ps = {0, 10, 0, 25, 0, 50, 0, 75};
  }
  if (const char* e = getenv("XPUPERF_COZ_SLOW"))
    g->slowTarget = *e && strcmp(e, "0") != 0;
  if (const char* e = getenv("XPUPERF_COZ_ROUND_MS"))
    g->roundNs = (uint64_t)atol(e) * 1'000'000;
  if (const char* e = getenv("XPUPERF_COZ_WARMUP_MS"))
    g->warmupNs = (uint64_t)atol(e) * 1'000'000;
  g->enabled = true;
  openSharedProgress();  // the counting process may be a sibling (see SharedProgress)
  pthread_create(&g->injThread, nullptr, injectorMain, nullptr);
  pthread_create(&g->thread, nullptr, schedulerMain, nullptr);
  fprintf(stderr, "[xpuperf-coz] causal experiments on: target %s, rounds %" PRIu64
          " ms, ps={", spec, g->roundNs / 1'000'000);
  for (double p : g->ps) fprintf(stderr, "%g,", p);
  fprintf(stderr, "}\n");
}

// final=false snapshots the rounds so far and lets the experiment keep running —
// that is what the live-flush thread needs on a server that never exits.
void dump(const std::string& prefix, bool final) {
  if (g == nullptr || !g->enabled) return;
  if (final) {
    g->stop.store(true);
    g->curP.store(0.0);
  }
  FILE* f = fopen((prefix + "coz.jsonl.tmp").c_str(), "w");
  if (f == nullptr) return;
  std::lock_guard<std::mutex> lk(g->roundsMu);
  const char* target = getenv("XPUPERF_COZ");
  int np = g_shared ? g_shared->n.load() : 0;
  for (auto& r : g->rounds) {
    fprintf(f, "{\"target\":\"%s\",\"p\":%g,\"dur\":%" PRIu64 ",\"tbusy\":%" PRIu64
            ",\"inj_gpu\":%" PRIu64 ",\"inj_cpu\":%" PRIu64 ",\"progress\":{",
            target ? target : "?", r.p, r.endTs - r.startTs, r.tbusy, r.injGpu,
            r.injCpu);
    for (int i = 0; i < np; i++)
      fprintf(f, "%s\"%s\":%" PRIu64, i ? "," : "", g_shared->slot[i].name, r.prog[i]);
    fprintf(f, "}}\n");
  }
  fclose(f);
  rename((prefix + "coz.jsonl.tmp").c_str(), (prefix + "coz.jsonl").c_str());
  if (!final) return;
  uint64_t nt = g->actTarget.load();
  fprintf(stderr, "[xpuperf-coz] wrote %zu experiment rounds "
          "(activity: %" PRIu64 " records, %" PRIu64 " target, %" PRIu64
          " in-p, lag avg %.1f ms max %.1f ms)\n",
          g->rounds.size(), g->actSeen.load(), nt, g->actTargetInP.load(),
          nt ? g->lagSum.load() / (double)nt / 1e6 : 0.0,
          g->lagMax.load() / 1e6);
}

}  // namespace xpuperf_coz
