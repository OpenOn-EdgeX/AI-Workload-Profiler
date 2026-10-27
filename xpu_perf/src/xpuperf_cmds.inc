// Subcommands. Included by xpuperf_analyze.cpp, which owns the data model.
//
// Ordering matters more than it looks: Python dicts iterate in insertion order
// and sorted() is stable, so ties in every table below come out in the order
// the records were first seen. An unordered map here would reorder equal-weight
// rows and the two implementations would stop matching byte for byte.

#include <dirent.h>

static std::vector<std::string> glob_(const std::string& dir,
                                      const std::string& suffix) {
  std::vector<std::string> out;
  DIR* d = opendir(dir.c_str());
  if (!d) return out;
  while (struct dirent* e = readdir(d)) {
    std::string name = e->d_name;
    if (name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
      out.push_back(dir + "/" + name);
  }
  closedir(d);
  return out;
}

// insertion-ordered accumulator: key -> slot index into `vals`
template <typename V>
struct OrderedAgg {
  std::unordered_map<std::string, size_t> idx;
  std::vector<std::pair<std::string, V>> vals;
  V& operator[](const std::string& k) {
    auto it = idx.find(k);
    if (it != idx.end()) return vals[it->second].second;
    idx.emplace(k, vals.size());
    vals.push_back({k, V{}});
    return vals.back().second;
  }
};

// defined in xpuperf_more.inc, used by the commands above it
static void filterToRequest(Profile& prof, const std::string& rid);

struct Args {
  std::string cmd, input = "outputs/xpuperf.data", output, request;
  int64_t period = 1000000;
  bool idle = false, fullNames = false, noLines = false, byRequest = false;
  bool allThreads = false, checkNesting = false;
  double minPct = 0.5;
  long limit = 100000;
  std::string target, speedups = "10,20,30,40,50,60,70,80,90,100";
  double speedup = 20;
  long top = 50, kernels = 0;
  bool sortGpu = false;
  bool withPerf = false, withPy = false, npu = false, npuTrace = false;
  std::string mode;  // record --mode sample|trace ("" = the individual flags)
  std::string gpuDuty;  // record --gpu-duty ON:PERIOD (ms)
  long npuPeriodUs = 20, npuDetail = 5;
  int64_t perfPeriod = 1000000, pyRate = 1000;
  std::string callGraph = "fp";
  int port = 8123;
  bool topdown = false, noFold = false;
  std::string sort = "overhead";
  std::string partition;  // export
  std::vector<std::string> rest;
};

static void ensureParent(const std::string& path) {
  std::string dir = dirname_(path);
  if (dir.empty() || dir == ".") return;
  std::string acc;
  size_t i = 0;
  if (dir[0] == '/') { acc = "/"; i = 1; }
  while (i <= dir.size()) {
    size_t j = dir.find('/', i);
    if (j == std::string::npos) j = dir.size();
    acc += dir.substr(i, j - i);
    mkdir(acc.c_str(), 0777);
    acc += "/";
    i = j + 1;
  }
}

// ------------------------------------------------------------------- report

// npu-import's pseudo-process (npu<pid>) is the same process as <pid>
static size_t processCount(const Profile& prof) {
  size_t n = 0;
  for (const gj::Value& m : prof.metas)
    if (m["npu"].type != gj::Value::BOOL || !m["npu"].b) n++;
  return n;
}

// 3.632e9 -> "3.632 GFLOP"
static std::string siFlop(double x) {
  static const char* units[] = {"", "K", "M", "G", "T", "P", "E"};
  int u = 0;
  while (x >= 1000 && u < 6) {
    x /= 1000;
    u++;
  }
  return fmt("%.4g %sFLOP", x, units[u]);
}

static void printHeader(const Profile& prof, int64_t period, int64_t totalNs,
                        double nsamples) {
  printf("# ========\n");
  size_t npu = 0;
  for (const Record& r : prof.records) npu += isNpu(r.d);
  if (npu)
    printf("# xpuperf report — %zu GPU + %zu NPU records, %zu unique launch stacks, "
           "%zu process(es)\n", prof.records.size() - npu, npu, prof.stacks.size(),
           processCount(prof));
  else
    printf("# xpuperf report — %zu GPU records, %zu unique launch stacks, "
           "%zu process(es)\n",
           prof.records.size(), prof.stacks.size(), processCount(prof));
  printf("# sample period: %ld ns of %s time  (~%.0f samples, %.2f ms %s time "
         "total)\n", (long)period, npu ? "device" : "GPU", nsamples, totalNs / 1e6,
         npu ? "device" : "GPU");
  for (const auto& kv : deviceWindows(prof))
    printf("# %s: busy %.2f ms / window %.2f ms (%.1f%% util)\n",
           devTitle(kv.first).c_str(), kv.second.busy / 1e6, kv.second.wall / 1e6,
           kv.second.wall ? 100.0 * kv.second.busy / kv.second.wall : 0.0);
  for (const gj::Value& m : prof.metas)
    if (m["projected_tasks"].asInt(0) > 0)
      printf("# NPU op split: %ld tasks traced by the SDK profiler, %ld more projected "
             "from them (traced op mix, each task's own measured length)\n",
             (long)m["traced_tasks"].asInt(0), (long)m["projected_tasks"].asInt(0));
  for (const gj::Value& m : prof.metas)
    for (const gj::Value& g : m["graphs"].items()) {
      const double busy = g["busy_ns"].asInt(0), runs = g["runs"].asInt(0);
      if (g["summary"].type != gj::Value::BOOL || !g["summary"].b) {
        printf("# NPU graph %ld (%s): %.0f runs, %.2f ms busy — no compiler summary, "
               "so no FLOPs\n", (long)g["g"].asInt(0), g["at"].asStr("?").c_str(), runs,
               busy / 1e6);
        continue;
      }
      const double flops = g["flops"].asInt(0);
      const gj::Array& d = g["dram"].items();
      double dram[4] = {0, 0, 0, 0};
      for (size_t i = 0; i < 4 && i < d.size(); i++) dram[i] = d[i].asInt(0) / 1e6;
      printf("# NPU graph %ld (%s): %s/run x %.0f runs = %s in %.2f ms busy -> %s/s\n",
             (long)g["g"].asInt(0), g["at"].asStr("?").c_str(), siFlop(flops).c_str(), runs,
             siFlop(flops * runs).c_str(), busy / 1e6,
             siFlop(busy > 0 ? flops * runs / (busy / 1e9) : 0).c_str());
      printf("#   compiler plan: %s/run with tile padding, DRAM %.2f MB (io %.2f, weight "
             "%.2f, stack %.2f, inter-chip %.2f)\n",
             siFlop((double)g["flops_hw"].asInt(0)).c_str(),
             dram[0] + dram[1] + dram[2] + dram[3], dram[0], dram[1], dram[2], dram[3]);
    }
  int64_t maxN = 1;
  double maxOv = 0;
  int64_t launched = 0, got = 0;
  for (const gj::Value& m : prof.metas) {
    int64_t sn = m["sample_n"].asInt(1);
    if (sn > 1) maxN = std::max(maxN, sn);
    launched += m["launches"].asInt(0);
    got += m["sampled"].asInt(0);
    maxOv = std::max(maxOv, m["overhead_pct"].asReal(0));
  }
  if (maxN > 1)
    printf("# callchains sampled 1-in-%ld to stay inside the overhead budget "
           "(%ld/%ld launch sites captured, tracer ~%.1f%%) — GPU times are "
           "exact, callchains are a sample\n",
           (long)maxN, (long)got, (long)launched, maxOv);
  double dutyOn = 0, dutyPeriod = 0;
  for (const gj::Value& m : prof.metas)
    if (m["duty_on_ms"].asReal(0) > 0) {
      dutyOn = m["duty_on_ms"].asReal(0);
      dutyPeriod = m["duty_period_ms"].asReal(0);
    }
  if (dutyOn > 0)
    printf("# GPU activity recorded %.0f ms of every %.0f ms — GPU times cover that "
           "share of the run, and their split is a sample\n", dutyOn, dutyPeriod);
  int64_t tick = 0;
  for (const gj::Value& m : prof.metas) tick = std::max(tick, m["cb_tick_us"].asInt(0));
  if (tick)
    printf("# callchains: launch callbacks on once per %ld us; a kernel launched "
           "between ticks is charged to the launch of the same kernel sampled "
           "nearest it — callchains are a sample\n", (long)tick);
  int64_t dropped = 0;
  for (const gj::Value& m : prof.metas) dropped += m["dropped"].asInt(0);
  if (dropped)
    printf("# WARNING: %ld activity records dropped (buffer overflow)\n",
           (long)dropped);
  printf("# ========\n\n");
}

static int cmdReport(const Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  std::vector<Sample> samples =
      weightedSamples(prof, a.period, a.idle, a.fullNames, !a.noLines);
  if (samples.empty()) {
    fprintf(stderr, "xpuperf: no GPU activity recorded\n");
    return 1;
  }
  int64_t totalNs = 0;
  double totalW = 0;
  for (const Sample& s : samples) { totalNs += s.dur; totalW += s.w; }
  printHeader(prof, a.period, totalNs, totalW);

  struct Flat { double dur = 0; int64_t cnt = 0; };
  OrderedAgg<Flat> flat;
  for (const Sample& s : samples) {
    Flat& f = flat[s.stack.back()];
    f.dur += s.dur;
    f.cnt += 1;
  }
  printf("# %8s  %10s  %8s  GPU Symbol\n", "Overhead", "Time(ms)", "Launches");
  auto rows = flat.vals;
  std::stable_sort(rows.begin(), rows.end(),
                   [](const auto& x, const auto& y) { return x.second.dur > y.second.dur; });
  for (const auto& kv : rows) {
    double pct = 100.0 * kv.second.dur / totalNs;
    if (pct < a.minPct) continue;
    printf("  %7.2f%%  %10.3f  %8ld  %s\n", pct, kv.second.dur / 1e6,
           (long)kv.second.cnt, kv.first.c_str());
  }

  printf("\n# Callchain (top-down, GPU-time-weighted)\n\n");
  // Index-based tree. A node holding a raw child pointer plus a destructor
  // loses its implicit move constructor, so growing the vector copies the node
  // and then destroys the original -- freeing the children the copy still
  // points at. Indices into one flat pool sidestep that entirely.
  struct Node { double val = 0; OrderedAgg<size_t> kids; };
  std::vector<Node> pool(1);  // pool[0] is the root
  for (const Sample& s : samples) {
    size_t cur = 0;
    for (const std::string& name : s.stack) {
      auto it = pool[cur].kids.idx.find(name);
      size_t next;
      if (it == pool[cur].kids.idx.end()) {
        next = pool.size();
        pool.emplace_back();
        pool[cur].kids[name] = next;
      } else {
        next = pool[cur].kids.vals[it->second].second;
      }
      pool[next].val += s.dur;
      cur = next;
    }
  }
  std::function<void(size_t, int)> walk = [&](size_t node, int depth) {
    auto items = pool[node].kids.vals;   // (name, child index), insertion order
    std::stable_sort(items.begin(), items.end(),
                     [&](const auto& x, const auto& y) {
                       return pool[x.second].val > pool[y.second].val;
                     });
    for (const auto& kv : items) {
      double pct = 100.0 * pool[kv.second].val / totalNs;
      if (pct < a.minPct) continue;
      std::string name = kv.first;
      if (!a.fullNames && name.size() > 160) name = name.substr(0, 157) + "...";
      printf("%*s%6.2f%%  %s\n", depth * 2, "", pct, name.c_str());
      walk(kv.second, depth + 1);
    }
  };
  walk(0, 0);
  return 0;
}

// -------------------------------------------------------------------- folded

static std::vector<std::pair<std::string, int64_t>> foldedLines(const Profile& prof,
                                                                const Args& a) {
  OrderedAgg<int64_t> agg;
  for (const Sample& s : weightedSamples(prof, a.period, a.idle, a.fullNames, false)) {
    std::string key;
    for (size_t i = 0; i < s.stack.size(); i++) {
      if (i) key += ";";
      key += s.stack[i];
    }
    agg[key] += s.dur;
  }
  auto rows = agg.vals;
  std::stable_sort(rows.begin(), rows.end(),
                   [](const auto& x, const auto& y) { return x.second > y.second; });
  return rows;
}

static int cmdFolded(const Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  FILE* out = stdout;
  if (!a.output.empty()) {
    ensureParent(a.output);
    out = fopen(a.output.c_str(), "w");
    if (!out) { perror("xpuperf"); return 1; }
  }
  for (const auto& kv : foldedLines(prof, a))
    fprintf(out, "%s %ld\n", kv.first.c_str(), (long)kv.second);
  if (out != stdout) {
    fclose(out);
    fprintf(stderr, "[xpuperf] folded stacks (values = ns) -> %s\n"
                    "  flamegraph.pl %s > flame.svg   # or open in speedscope\n",
            a.output.c_str(), a.output.c_str());
  }
  return 0;
}

// -------------------------------------------------------------------- script

static int cmdScript(const Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  static const std::map<int64_t, const char*> kindNames = {
      {0, "kernel"}, {1, "memcpy"}, {2, "memset"}};
  long emitted = 0;
  FrameCache cache;
  for (const Record& r : prof.records) {
    int64_t t = ((r.b + a.period - 1) / a.period) * a.period;
    if (t >= r.e) continue;  // short kernel between ticks; report weighs these
    std::vector<std::string> stack = buildStack(prof, r, a.fullNames, !a.noLines, &cache);
    while (t < r.e) {
      auto kn = kindNames.find(r.k);
      printf("gpu-sample  dev %ld stream %ld pid %s time %.6fs  %s\n",
             (long)r.d, (long)r.s, r.pid.c_str(), t / 1e9,
             kn == kindNames.end() ? "?" : kn->second);
      for (auto it = stack.rbegin(); it != stack.rend(); ++it)
        printf("\t%s\n", it->c_str());
      printf("\n");
      t += a.period;
      if (++emitted >= a.limit) {
        fprintf(stderr, "# ... truncated at %ld samples (--limit)\n", a.limit);
        return 0;
      }
    }
  }
  return 0;
}

#include "xpuperf_more.inc"
#include "xpuperf_record.inc"
#include "xpuperf_npu.inc"
#include "xpuperf_grid.inc"
#include "xpuperf_export.inc"
#include "xpuperf_view.inc"
#include "xpuperf_tui.inc"

// ------------------------------------------------------------------ dispatch

static void usage() {
  fprintf(stderr,
    "xpuperf — perf-style sampling profiler for CPU, GPU and NPU\n\n"
    "usage: xpuperf <command> [options]\n\n"
    "  record      run a command under the CPU/GPU/NPU tracer\n"
    "  report      perf-report-style flat + callchain view\n"
    "  tui         perf-report-style interactive terminal browser\n"
    "  script      perf-script-style per-sample dump\n"
    "  folded      folded stacks for flamegraph.pl / speedscope\n"
    "  flamegraph  SVG flamegraph\n"
    "  view        interactive HTML viewer (served, or -o FILE)\n"
    "  grid        read CPU and GPU at the same wall-clock instants\n"
    "  requests    per-request GPU time table from req:* marks\n"
    "  whatif      COZ-style virtual-speedup what-if analysis\n"
    "  coz         report online COZ experiment results\n"
    "  npu-import  turn record --npu's NPU data into NPU records\n"
    "  export      the OnEdgeX KETI 2-2 `raw_sample` list (CPU, GPU and NPU rows) as JSON\n"
    "  import      a raw_sample JSON back into a trace directory (then report / view / ...)\n\n"
    "record:\n"
    "  -o DIR              output trace directory (default outputs/xpuperf.data)\n"
    "  --mode sample|trace one switch for CPU, GPU and NPU at one period -c NS\n"
    "                      (default sample, 1000000); both sample the CPU\n"
    "                      with perf and keep every GPU kernel and NPU task.\n"
    "                      sample: one callchain per thread per period, NPU op\n"
    "                      mix from --npu-detail tasks. trace: a callchain for\n"
    "                      every launch, every NPU op from the SDK profiler\n"
    "  --gpu-duty ON:PERIOD record GPU kernel activity ON ms of every PERIOD ms\n"
    "                      (e.g. 20:200): HF generate +17%% -> +8%%; GPU times then\n"
    "                      cover that share and deep callchains are coarse\n"
    "  --with-perf         also sample CPU time with `perf record`\n"
    "  --perf-period NS    ns of CPU time per perf sample (default 1000000)\n"
    "  --with-py           also sample Python stacks with py-spy\n"
    "  --py-rate HZ        py-spy samples per second (default 1000)\n"
    "  --call-graph MODE   perf callchain mode: fp|dwarf|lbr (default fp)\n"
    "  --npu               (always on) FuriosaAI RNGD NPU: per-task device time\n"
    "                      from the PE hardware counters, launch sites from the host\n"
    "                      calls; imported as NPU records after the run. Graphs\n"
    "                      compiled by furiosa-torch also get their FLOPs and DRAM\n"
    "                      plan from the compiler summary (XPUPERF_NPU_SUMMARY=0: off)\n"
    "  --npu-period US     PE counter poll period (default 20)\n"
    "  --npu-detail N      op detail: trace N tasks of each program with the SDK\n"
    "                      profiler and project the op mix onto the rest (default 5,\n"
    "                      0 = per-task records only)\n"
    "  --npu-trace         per-op device timeline from the Furiosa SDK profiler\n"
    "                      instead (+18%% on resnet18)\n"
    "  -- <cmd> [args...]  the program to trace\n\n"
    "analysis (all commands):\n"
    "  -i, --input DIR     trace directory (default outputs/xpuperf.data)\n"
    "  -c, --period NS     ns of GPU time per sample (default 1000000)\n"
    "  --idle              include [GPU idle] pseudo-samples\n"
    "  --full-names        do not truncate long kernel names\n"
    "  --no-lines          omit file:line annotations on CPU frames\n"
    "  --request ID        restrict to GPU records overlapping request ID\n"
    "  --by-request        prefix each stack with its request id\n"
    "  -o, --output FILE   write to FILE instead of stdout\n\n"
    "per command:\n"
    "  report      --min-pct P     hide rows below P%% (default 0.5)\n"
    "  script      --limit N       stop after N samples\n"
    "  tui         --topdown  --no-fold  --sort overhead|name|launches\n"
    "  view        -p, --port PORT (default 8123)\n"
    "  grid        --all-threads  --check-nesting\n"
    "  export      -c PERIOD (default record.json's)  --partition NAME  -o FILE\n"
    "  import      SAMPLE.json -o DIR  [-c PERIOD (default: the grid step)]\n"
    "  requests    --kernels N  --sort time|gpu  --top N\n"
    "  whatif      --target SPEC  --speedup P  --speedups LIST  --top N\n");
}

static int dispatch(int argc, char** argv) {
  if (argc < 2) { usage(); return 2; }
  Args a;
  a.cmd = argv[1];
  if (a.cmd == "record") a.output = "outputs/xpuperf.data";
  std::vector<std::string> cmdline;
  for (int i = 2; i < argc; i++) {
    std::string o = argv[i];
    if (o == "--") {   // record: the rest is the traced program, verbatim
      for (int j = i + 1; j < argc; j++) cmdline.push_back(argv[j]);
      break;
    }
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (o == "-i" || o == "--input") a.input = next();
    else if (o == "-c" || o == "--period") a.period = strtoll(next().c_str(), nullptr, 10);
    else if (o == "-o" || o == "--output") a.output = next();
    else if (o == "--request") a.request = next();
    else if (o == "--min-pct") a.minPct = strtod(next().c_str(), nullptr);
    else if (o == "--limit") a.limit = strtol(next().c_str(), nullptr, 10);
    else if (o == "--target") a.target = next();
    else if (o == "--speedups") a.speedups = next();
    else if (o == "--speedup") a.speedup = strtod(next().c_str(), nullptr);
    else if (o == "--top") a.top = strtol(next().c_str(), nullptr, 10);
    else if (o == "--kernels") a.kernels = strtol(next().c_str(), nullptr, 10);
    else if (o == "--sort") { a.sort = next(); a.sortGpu = (a.sort == "gpu"); }
    else if (o == "--mode") a.mode = next();
    else if (o == "--gpu-duty") a.gpuDuty = next();
    else if (o == "--with-perf") a.withPerf = true;
    else if (o == "--with-py") a.withPy = true;
    else if (o == "--npu") a.npu = true;
    else if (o == "--npu-trace") a.npuTrace = true;
    else if (o == "--npu-detail") a.npuDetail = std::max(0L, strtol(next().c_str(), nullptr, 10));
    else if (o == "--npu-period") a.npuPeriodUs = std::max(10L, strtol(next().c_str(), nullptr, 10));
    else if (o == "--perf-period") a.perfPeriod = strtoll(next().c_str(), nullptr, 10);
    else if (o == "--py-rate") a.pyRate = strtoll(next().c_str(), nullptr, 10);
    else if (o == "--call-graph") a.callGraph = next();
    else if (o == "-p" || o == "--port") a.port = (int)strtol(next().c_str(), nullptr, 10);
    else if (o == "--idle") a.idle = true;
    else if (o == "--full-names") a.fullNames = true;
    else if (o == "--no-lines") a.noLines = true;
    else if (o == "--topdown") a.topdown = true;
    else if (o == "--no-fold") a.noFold = true;
    else if (o == "--by-request") a.byRequest = true;
    else if (o == "--all-threads") a.allThreads = true;
    else if (o == "--check-nesting") a.checkNesting = true;
    else if (o == "--partition") a.partition = next();
    else if (o == "-h" || o == "--help") { usage(); return 0; }
    else a.rest.push_back(o);
  }
  if (a.cmd == "record") return cmdRecord(a, cmdline);
  if (a.cmd == "report") return cmdReport(a);
  if (a.cmd == "folded") return cmdFolded(a);
  if (a.cmd == "script") return cmdScript(a);
  if (a.cmd == "grid") return cmdGrid(a);
  if (a.cmd == "requests") return cmdRequests(a);
  if (a.cmd == "whatif") { if (a.top == 50) a.top = 12; return cmdWhatif(a); }
  if (a.cmd == "coz") return cmdCoz(a);
  if (a.cmd == "npu-import") return cmdNpuImport(a);
  if (a.cmd == "export") return cmdExport(a);
  if (a.cmd == "import") return cmdImport(a);
  if (a.cmd == "flamegraph") return cmdFlamegraph(a);
  if (a.cmd == "view") return cmdView(a);
  if (a.cmd == "tui") return cmdTui(a);
  usage();
  return 2;
}
