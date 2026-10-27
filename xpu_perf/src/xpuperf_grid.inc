// Common-timebase sampling and the py-spy join. Included by xpuperf_analyze.cpp.

// raw(CLOCK_MONOTONIC_RAW) ns -> CUPTI ns, from the clock pairs in meta.json
struct ClockMap {
  bool ok = false;
  double scale = 1;
  int64_t c0 = 0, r0 = 0;
  int64_t operator()(int64_t r) const { return (int64_t)(c0 + (r - r0) * scale); }
};

static ClockMap clockMap(const Profile& prof) {
  for (const gj::Value& m : prof.metas) {
    const gj::Value& clk = m["clk"];
    if (clk.items().size() < 2) continue;
    const gj::Array& a = clk.items()[0].items();
    const gj::Array& b = clk.items()[1].items();
    if (a.size() < 2 || b.size() < 2) continue;
    int64_t c0 = a[0].asInt(), r0 = a[1].asInt();
    int64_t c1 = b[0].asInt(), r1 = b[1].asInt();
    if (r1 <= r0) continue;
    return {true, (double)(c1 - c0) / (double)(r1 - r0), c0, r0};
  }
  return {};
}

// ------------------------------------------------------------ python samples

struct PyFrame { std::string name, file; int64_t line = 0; };
using PyStack = std::vector<PyFrame>;   // leaf first

// py-spy's chrome-trace output: real microseconds as B/E pairs. speedscope was
// the obvious format and the wrong one -- it stamps the nominal 1/rate, so its
// clock runs slow by whatever the sampler actually achieved.
static std::vector<std::pair<int64_t, PyStack>> pySeries(const std::string& indir) {
  std::vector<std::pair<int64_t, PyStack>> out;
  std::string path = indir + "/py_samples.json";
  std::string text;
  if (!exists(path) || !readFile(path, text)) return out;
  gj::Value doc;
  if (!gj::parse(text, doc)) return out;
  const gj::Array* events = nullptr;
  if (doc.type == gj::Value::ARR) events = &doc.items();
  else if (doc["traceEvents"].type == gj::Value::ARR) events = &doc["traceEvents"].items();
  if (!events) return out;

  std::map<int64_t, std::vector<const gj::Value*>> byTid;
  for (const gj::Value& e : *events) {
    const std::string& ph = e["ph"].asStr();
    if ((ph != "B" && ph != "E") || e["ts"].isNull()) continue;
    byTid[e["tid"].asInt()].push_back(&e);
  }
  if (byTid.empty()) return out;
  const std::vector<const gj::Value*>* main = nullptr;
  for (auto& kv : byTid)
    if (!main || kv.second.size() > main->size()) main = &kv.second;

  PyStack stack;
  size_t i = 0;
  while (i < main->size()) {
    int64_t ts = (*(*main)[i])["ts"].asInt();
    while (i < main->size() && (*(*main)[i])["ts"].asInt() == ts) {
      const gj::Value& e = *(*main)[i];
      if (e["ph"].asStr() == "B") {
        stack.push_back({e["name"].asStr("?"),
                         e["args"]["filename"].asStr("?"),
                         e["args"]["line"].asInt(0)});
      } else if (!stack.empty()) {
        stack.pop_back();
      }
      i++;
    }
    PyStack leafFirst(stack.rbegin(), stack.rend());
    out.push_back({ts * 1000, std::move(leafFirst)});
  }
  return out;
}

struct PyAlign { bool ok = false; int64_t off = 0; double conf = 0; size_t pulses = 0; };

// The offset from py-spy's clock to CUPTI's, by cross-correlation: the callback
// stacks say which Python functions issue CUDA, py-spy says when those were on
// the stack, and CUPTI says exactly when the GPU was busy.
static PyAlign pyAlign(const Profile& prof,
                       const std::vector<std::pair<int64_t, PyStack>>& timeline,
                       int64_t res = 1000000) {
  PyAlign r;
  if (timeline.empty() || prof.records.empty()) return r;
  std::set<std::string> launch;
  size_t step = std::max<size_t>(1, prof.records.size() / 400);
  for (size_t i = 0; i < prof.records.size(); i += step) {
    auto it = prof.corr.find({prof.records[i].pid, prof.records[i].c});
    if (it == prof.corr.end() || (size_t)it->second.stackId >= prof.stacks.size())
      continue;
    for (const Frame& f : prof.stacks[(size_t)it->second.stackId])
      if (f.python && !f.sym.empty()) launch.insert(f.sym);
  }
  if (launch.empty()) return r;

  int64_t spanNs = 0, busyNs = 0;
  int64_t lo = prof.records[0].b, hi = prof.records[0].e;
  for (const Record& rec : prof.records) {
    lo = std::min(lo, rec.b);
    hi = std::max(hi, rec.e);
    busyNs += rec.e - rec.b;
  }
  spanNs = hi - lo;
  double duty = spanNs ? (double)busyNs / spanNs : 0.05;

  // A name carries timing information only if it appears about as often as the
  // GPU is busy. `main` and `<module>` sit on every stack and a bare
  // `<listcomp>` on a third of them; including those flattens the peak from
  // 17x to 3x and the anchor lands a whole phase off.
  std::unordered_map<std::string, int64_t> dur;
  int64_t total = timeline.back().first - timeline.front().first;
  for (size_t i = 0; i + 1 < timeline.size(); i++) {
    std::set<std::string> seen;
    for (const PyFrame& f : timeline[i].second) seen.insert(f.name);
    for (const std::string& nm : seen) dur[nm] += timeline[i + 1].first - timeline[i].first;
  }
  std::set<std::string> keep;
  for (const std::string& nm : launch) {
    auto it = dur.find(nm);
    if (it != dur.end() && (double)it->second < 4 * duty * total) keep.insert(nm);
  }
  std::set<int64_t> hot;
  for (size_t i = 0; i + 1 < timeline.size(); i++) {
    bool any = false;
    for (const PyFrame& f : timeline[i].second)
      if (keep.count(f.name)) { any = true; break; }
    if (!any) continue;
    for (int64_t k = timeline[i].first / res; k <= timeline[i + 1].first / res; k++)
      hot.insert(k);
  }
  if (hot.size() < 8) { r.pulses = hot.size(); return r; }

  std::set<int64_t> busy;
  for (const Record& rec : prof.records)
    for (int64_t k = rec.b / res; k <= rec.e / res; k++) busy.insert(k);
  if (busy.empty()) { r.pulses = hot.size(); return r; }

  auto scan = [&](int64_t a, int64_t b, int64_t stepNs, int64_t& best, int64_t& peak,
                  double& mean) {
    best = a; peak = -1;
    int64_t tot = 0, n = 0;
    for (int64_t s = a; s <= b; s += stepNs) {
      int64_t k = s / res, hits = 0;
      for (int64_t h : hot) if (busy.count(h + k)) hits++;
      tot += hits;
      n++;
      if (hits > peak) { peak = hits; best = s; }
    }
    mean = n ? (double)tot / n : 0;
  };
  int64_t loShift = *busy.begin() * res - *hot.rbegin() * res;
  int64_t hiShift = *busy.rbegin() * res - *hot.begin() * res;
  int64_t best, peak;
  double mean;
  scan(loShift, hiShift, res * 10, best, peak, mean);
  double mean2;
  scan(best - res * 10, best + res * 10, res, best, peak, mean2);
  r.ok = true;
  r.off = best;
  r.conf = mean ? peak / mean : 0;
  r.pulses = hot.size();
  return r;
}

// ---------------------------------------------------------------- cpu series

using CpuStackKey = std::vector<std::pair<std::string, std::string>>;  // (sym, module)

struct CpuSeries {
  // Insertion-ordered, not sorted by tid: grid_samples takes the first thread
  // that has a live sample at t_k, and with --with-perf a run has one main
  // thread per process. Ordering these numerically instead of by first
  // appearance silently picks a different process's stack at every instant.
  std::vector<int64_t> tidOrder;
  std::map<int64_t, std::vector<std::pair<int64_t, int64_t>>> byTid;  // tid -> (t, sid)
  std::vector<CpuStackKey> tab;
  std::map<int64_t, int64_t> pidOf;  // tid -> pid
  int64_t period = 1000000;
};

static CpuSeries cpuSeries(const Profile& prof, const std::string& indir,
                           bool mainOnly) {
  CpuSeries out;
  ClockMap cm = clockMap(prof);
  std::string path = indir + "/cpu_samples.jsonl";
  if (!exists(path) || !cm.ok) return out;
  std::string metaText;
  gj::Value cpuMeta;
  if (readFile(indir + "/cpu_meta.json", metaText) && gj::parse(metaText, cpuMeta))
    out.period = cpuMeta["period"].asInt(1000000);
  // Stacks are interned: a 7 s run repeats a few thousand distinct chains
  // across ~190k samples, so holding them raw costs more than the whole trace.
  std::map<CpuStackKey, int64_t> ids;
  forEachJsonLine(path, [&](const gj::Value& v) {
    int64_t tid = v["tid"].asInt(), pid = v["p"].asInt();
    if (mainOnly && tid != pid) return;
    const gj::Array& f = v["f"].items();
    if (f.empty()) return;
    CpuStackKey key;
    key.reserve(f.size());
    for (const gj::Value& fr : f)
      key.push_back({fr["s"].asStr(""), basename_(fr["m"].asStr("?"))});
    auto it = ids.find(key);
    int64_t sid;
    if (it == ids.end()) {
      sid = (int64_t)out.tab.size();
      ids.emplace(key, sid);
      out.tab.push_back(key);
    } else {
      sid = it->second;
    }
    auto& vec = out.byTid[tid];
    if (vec.empty()) { out.tidOrder.push_back(tid); out.pidOf[tid] = pid; }
    vec.push_back({cm(v["t"].asInt()), sid});
  });
  for (auto& kv : out.byTid) std::sort(kv.second.begin(), kv.second.end());
  return out;
}

// ---------------------------------------------------------------- grid rows

struct GridRow {
  int64_t t = 0;
  const std::string* gpu = nullptr;
  const std::string* npu = nullptr;  // NPU records (device >= kNpuDeviceBase)
  int64_t cpu = -1;
  const PyStack* py = nullptr;
  const std::string* phase = nullptr;
};

struct GridResult {
  std::vector<GridRow> rows;
  CpuSeries cpu;
  double pyConf = 0;
  bool havePy = false;
  bool haveGpu = false, haveNpu = false;
};

static GridResult gridSamples(const Profile& prof, const std::string& indir,
                              int64_t period, bool mainOnly,
                              std::vector<std::pair<int64_t, PyStack>>* pyKeep) {
  GridResult g;
  std::vector<std::pair<int64_t, PyStack>> py = pySeries(indir);
  PyAlign pa;
  if (!py.empty()) pa = pyAlign(prof, py);
  g.pyConf = pa.conf;
  g.cpu = cpuSeries(prof, indir, mainOnly);
  int64_t hold = std::max(period, 2 * g.cpu.period);

  const std::vector<Record>& recs = prof.records;  // load() already sorted by b
  std::vector<int64_t> starts;
  starts.reserve(recs.size());
  int64_t maxdur = 0;
  for (const Record& r : recs) {
    starts.push_back(r.b);
    maxdur = std::max(maxdur, r.e - r.b);
    (isNpu(r.d) ? g.haveNpu : g.haveGpu) = true;
  }
  std::vector<int64_t> pts;
  std::vector<const std::string*> pns;
  for (const auto& m : prof.marks) {
    pts.push_back(std::get<0>(m));
    pns.push_back(&std::get<1>(m));
  }
  if (recs.empty()) return g;

  int64_t lo = recs.front().b, hi = recs.back().e;
  for (const Record& r : recs) hi = std::max(hi, r.e);
  for (int64_t tid : g.cpu.tidOrder) {
    const auto& v = g.cpu.byTid[tid];
    if (v.empty()) continue;
    lo = std::min(lo, v.front().first);
    hi = std::max(hi, v.back().first);
  }
  int64_t k0 = (lo + period - 1) / period, k1 = hi / period;

  std::vector<int64_t> pyts;
  pyts.reserve(py.size());
  for (const auto& p : py) pyts.push_back(p.first);

  std::map<int64_t, size_t> cur;
  for (int64_t tid : g.cpu.tidOrder) cur[tid] = 0;

  g.rows.reserve((size_t)std::max<int64_t>(0, k1 - k0 + 1));
  for (int64_t k = k0; k <= k1; k++) {
    GridRow row;
    row.t = k * period;
    int64_t t = row.t;
    long i = (long)(std::upper_bound(starts.begin(), starts.end(), t) - starts.begin()) - 1;
    // the latest-starting record covering t, on the GPUs and on the NPUs apart
    for (long j = i; j >= 0; j--) {
      const Record& r = recs[(size_t)j];
      if (r.b <= t && t < r.e) {
        const std::string*& slot = isNpu(r.d) ? row.npu : row.gpu;
        if (!slot) slot = &prof.names[(size_t)r.n];
        if ((row.gpu || !g.haveGpu) && (row.npu || !g.haveNpu)) break;
      }
      if (t - r.b > maxdur) break;
    }
    for (int64_t tid : g.cpu.tidOrder) {
      const auto& v = g.cpu.byTid[tid];
      size_t p = cur[tid];
      while (p + 1 < v.size() && v[p + 1].first <= t) p++;
      cur[tid] = p;
      if (!v.empty() && v[p].first <= t && t - v[p].first <= hold) {
        row.cpu = v[p].second;
        break;
      }
    }
    if (pa.ok) {
      long pi = (long)(std::upper_bound(pyts.begin(), pyts.end(), t - pa.off) -
                       pyts.begin()) - 1;
      if (pi >= 0) { row.py = &py[(size_t)pi].second; g.havePy = true; }
    }
    long pi = (long)(std::upper_bound(pts.begin(), pts.end(), t) - pts.begin()) - 1;
    if (pi >= 0) row.phase = pns[(size_t)pi];
    g.rows.push_back(row);
  }
  if (pyKeep) *pyKeep = std::move(py);  // rows hold pointers into it
  return g;
}

static int cmdGrid(const Args& a) {
  Profile prof = load(a.input);
  std::string indir = resolveInput(a.input);
  std::vector<std::pair<int64_t, PyStack>> pyOwn;
  GridResult g = gridSamples(prof, indir, a.period, !a.allThreads, &pyOwn);
  if (g.rows.empty()) {
    fprintf(stderr, "xpuperf: no grid points — needs a trace with GPU records\n");
    return 1;
  }
  size_t n = g.rows.size();
  double span = (g.rows.back().t - g.rows.front().t) / 1e9;
  printf("# xpuperf grid — %ld ns period, anchored at k*period on the CUPTI "
         "timeline\n", (long)a.period);
  printf("# %zu instants over %.2f s   (both sides read at the same t_k, not "
         "merely at the same rate)\n", n, span);
  size_t busy = 0, nbusy = 0, oncpu = 0, both = 0, neither = 0;
  for (const GridRow& r : g.rows) {
    const bool dev = r.gpu || r.npu;
    if (r.gpu) busy++;
    if (r.npu) nbusy++;
    if (r.cpu >= 0) oncpu++;
    if (dev && r.cpu >= 0) both++;
    if (!dev && r.cpu < 0) neither++;
  }
  if (g.haveNpu)
    printf("#\n# GPU busy at %5.1f%%   NPU busy at %5.1f%%   CPU on-cpu at %5.1f%%   "
           "a device and CPU at %5.1f%%   none at %5.1f%%\n",
           100.0 * busy / n, 100.0 * nbusy / n, 100.0 * oncpu / n, 100.0 * both / n,
           100.0 * neither / n);
  else
    printf("#\n# GPU busy at %5.1f%%   CPU on-cpu at %5.1f%%   both at %5.1f%%   "
           "neither at %5.1f%%\n",
           100.0 * busy / n, 100.0 * oncpu / n, 100.0 * both / n, 100.0 * neither / n);
  bool havePy = false;
  for (const GridRow& r : g.rows) if (r.py) { havePy = true; break; }
  if (havePy)
    printf("# python stacks from py-spy, anchored to the CUPTI clock by "
           "cross-correlation with GPU busy time (peak %.1fx mean%s)\n",
           g.pyConf, g.pyConf >= 2 ? "" : " — TOO FLAT, do not trust");

  struct PhaseAgg {
    int64_t pts = 0, gpu = 0, npu = 0, oncpu = 0;
    OrderedAgg<int64_t> leaf, pyfn;
  };
  OrderedAgg<PhaseAgg> by;
  for (const GridRow& r : g.rows) {
    PhaseAgg& p = by[r.phase ? *r.phase : "(unmarked)"];
    p.pts++;
    if (r.gpu) p.gpu++;
    if (r.npu) p.npu++;
    if (r.cpu >= 0) {
      p.oncpu++;
      p.leaf[g.cpu.tab[(size_t)r.cpu][0].first] += 1;
    }
    if (r.py && !r.py->empty()) {
      const PyFrame& f = r.py->front();
      p.pyfn[fmt("%s (%s:%ld)", f.name.c_str(), basename_(f.file).c_str(),
                 (long)f.line)] += 1;
    }
  }
  // the npu busy column only appears when the trace has NPU records
  const std::string npuHdr = g.haveNpu ? fmt("%10s", "npu busy") : "";
  printf("\n%-18s%9s%8s%10s%s%9s   top cpu leaf at those instants\n",
         "phase", "grid pts", "share", "gpu busy", npuHdr.c_str(), "on-cpu");
  auto rows = by.vals;
  std::stable_sort(rows.begin(), rows.end(),
                   [](const auto& x, const auto& y) { return x.second.pts > y.second.pts; });
  for (auto& kv : rows) {
    PhaseAgg& p = kv.second;
    // Python's max() over a dict keeps the first maximum in insertion order
    std::string topName = "-";
    int64_t topVal = 0;
    for (const auto& lv : p.leaf.vals)
      if (lv.second > topVal) { topVal = lv.second; topName = lv.first; }
    const std::string npuCol = g.haveNpu ? fmt("%9.1f%%", 100.0 * p.npu / p.pts) : "";
    printf("%-18s%9ld%7.1f%%%9.1f%%%s%8.1f%%   %.34s %.0f%%\n", kv.first.c_str(),
           (long)p.pts, 100.0 * p.pts / n, 100.0 * p.gpu / p.pts, npuCol.c_str(),
           100.0 * p.oncpu / p.pts, topName.c_str(), 100.0 * topVal / p.pts);
    if (havePy && !p.pyfn.vals.empty()) {
      auto fns = p.pyfn.vals;
      std::stable_sort(fns.begin(), fns.end(),
                       [](const auto& x, const auto& y) { return x.second > y.second; });
      for (size_t i = 0; i < fns.size() && i < 3; i++)
        printf("%-18s%9s%8s%10s%s%9s     py %4.0f%%  %s\n", "", "", "", "",
               g.haveNpu ? fmt("%10s", "").c_str() : "", "",
               100.0 * fns[i].second / p.pts, fns[i].first.c_str());
    }
  }

  if (a.checkNesting) {
    std::vector<std::pair<int64_t, PyStack>> pyOwn2;
    GridResult c = gridSamples(prof, indir, a.period * 2, !a.allThreads, &pyOwn2);
    std::set<int64_t> fine;
    for (const GridRow& r : g.rows) fine.insert(r.t);
    size_t miss = 0;
    for (const GridRow& r : c.rows) if (!fine.count(r.t)) miss++;
    printf("\n# nesting check: %zu instants at %ld ns, %zu of them absent from "
           "the %ld ns grid (%s)\n", c.rows.size(), (long)(a.period * 2), miss,
           (long)a.period, miss ? "NOT a subset" : "subset");
  }
  return 0;
}
