// requests / whatif / coz / flamegraph. Included by xpuperf_cmds.inc.

// ----------------------------------------------------- per-request windows

struct Window { std::string id, pid, label; int64_t b = 0, e = 0; };

static std::vector<Window> requestWindows(const Profile& prof) {
  std::vector<std::pair<std::pair<std::string, std::string>, Window>> open_;
  std::vector<Window> wins;
  auto findOpen = [&](const std::string& pid, const std::string& rid) {
    for (size_t i = 0; i < open_.size(); i++)
      if (open_[i].first.first == pid && open_[i].first.second == rid) return (long)i;
    return -1L;
  };
  for (const auto& m : prof.marks) {
    const std::string& name = std::get<1>(m);
    if (name.rfind("req:", 0) != 0) continue;
    // split(":", 3): id, kind, then the rest is the label, colons and all
    size_t p1 = name.find(':', 4);
    if (p1 == std::string::npos) continue;
    std::string rid = name.substr(4, p1 - 4);
    size_t p2 = name.find(':', p1 + 1);
    std::string kind = name.substr(p1 + 1, p2 == std::string::npos ? std::string::npos
                                                                  : p2 - p1 - 1);
    std::string label = p2 == std::string::npos ? "" : name.substr(p2 + 1);
    const std::string& pid = std::get<2>(m);
    if (kind == "B") {
      open_.push_back({{pid, rid}, {rid, pid, label, std::get<0>(m), 0}});
    } else if (kind == "E") {
      long i = findOpen(pid, rid);
      if (i >= 0) {
        Window w = open_[(size_t)i].second;
        w.e = std::get<0>(m);
        wins.push_back(w);
        open_.erase(open_.begin() + i);
      }
    }
  }
  if (!open_.empty()) {
    int64_t last = 0;
    for (const Record& r : prof.records) last = std::max(last, r.e);
    for (auto& kv : open_) {
      Window w = kv.second;
      if (last > w.b) {
        w.e = last;
        w.label = (w.label.empty() ? "" : w.label + " ") + "(unclosed)";
        wins.push_back(w);
      }
    }
  }
  std::stable_sort(wins.begin(), wins.end(),
                   [](const Window& a, const Window& b) { return a.b < b.b; });
  return wins;
}

struct ReqStat {
  double windowNs = 0, shareNs = 0;
  int64_t launches = 0;
  OrderedAgg<double> kernels;
};

static std::map<std::pair<std::string, std::string>, ReqStat> gpuByRequest(
    const Profile& prof, const std::vector<Window>& wins) {
  std::map<std::pair<std::string, std::string>, ReqStat> stats;
  for (const Window& w : wins) stats[{w.pid, w.id}];
  std::vector<int64_t> starts;
  for (const Window& w : wins) starts.push_back(w.b);
  for (const Record& r : prof.records) {
    if (r.e <= r.b) continue;
    size_t upto = (size_t)(std::upper_bound(starts.begin(), starts.end(), r.e) -
                           starts.begin());
    std::vector<const Window*> cand;
    for (size_t i = 0; i < upto; i++)
      if (wins[i].e > r.b) cand.push_back(&wins[i]);
    if (cand.empty()) continue;
    const std::string& name = prof.names[(size_t)r.n];
    for (const Window* w : cand) {
      ReqStat& st = stats[{w->pid, w->id}];
      st.windowNs += std::min(r.e, w->e) - std::max(r.b, w->b);
      st.launches += 1;
    }
    // fair share: split the record at window boundaries, divide each segment
    // among the windows open during it
    std::set<int64_t> bset{r.b, r.e};
    for (const Window* w : cand) {
      bset.insert(std::max(r.b, w->b));
      bset.insert(std::min(r.e, w->e));
    }
    std::vector<int64_t> bounds(bset.begin(), bset.end());
    for (size_t i = 0; i + 1 < bounds.size(); i++) {
      int64_t lo = bounds[i], hi = bounds[i + 1];
      if (hi <= lo) continue;
      std::vector<const Window*> act;
      for (const Window* w : cand)
        if (w->b <= lo && w->e >= hi) act.push_back(w);
      if (act.empty()) continue;
      double piece = (double)(hi - lo) / act.size();
      for (const Window* w : act) {
        ReqStat& st = stats[{w->pid, w->id}];
        st.shareNs += piece;
        st.kernels[name] += piece;
      }
    }
  }
  return stats;
}

static void filterToRequest(Profile& prof, const std::string& rid) {
  std::vector<Window> wins;
  for (const Window& w : requestWindows(prof))
    if (w.id == rid) wins.push_back(w);
  if (wins.empty()) {
    fprintf(stderr, "xpuperf: request '%s' not found (try `xpuperf requests` to "
                    "list them)\n", rid.c_str());
    exit(1);
  }
  std::vector<Record> keep;
  for (const Record& r : prof.records)
    for (const Window& w : wins)
      if (r.e > w.b && r.b < w.e) { keep.push_back(r); break; }
  prof.records = std::move(keep);
}

static int cmdRequests(const Args& a) {
  Profile prof = load(a.input);
  std::vector<Window> wins = requestWindows(prof);
  if (wins.empty()) {
    fprintf(stderr, "xpuperf: no request marks in the trace — instrument the app "
                    "with xpuperf_mark(\"req:<id>:B\")/(\"...:E\") (HTTP servers: "
                    "python/xpuperf_asgi.py middleware)\n");
    return 1;
  }
  auto stats = gpuByRequest(prof, wins);
  int64_t totalGpu = 0;
  for (const Record& r : prof.records) totalGpu += std::max<int64_t>(r.e - r.b, 0);
  double attributed = 0;
  for (auto& kv : stats) attributed += kv.second.shareNs;
  int64_t t0 = wins[0].b;
  printf("# %zu requests, GPU time attributed %.2f / %.2f ms (%.1f%% — rest ran "
         "outside request windows)\n", wins.size(), attributed / 1e6,
         totalGpu / 1e6, totalGpu ? 100.0 * attributed / totalGpu : 0.0);
  printf("# %8s  %9s  %9s  %9s  %10s  %8s  label\n", "id", "start(s)", "wall(ms)",
         "gpu-share", "gpu-window", "launches");
  std::vector<const Window*> rows;
  for (const Window& w : wins) rows.push_back(&w);
  if (a.sortGpu)
    std::stable_sort(rows.begin(), rows.end(), [&](const Window* x, const Window* y) {
      return stats[{x->pid, x->id}].shareNs > stats[{y->pid, y->id}].shareNs;
    });
  for (size_t i = 0; i < rows.size() && i < (size_t)a.top; i++) {
    const Window* w = rows[i];
    ReqStat& st = stats[{w->pid, w->id}];
    printf("  %8s  %9.3f  %9.2f  %9.2f  %10.2f  %8ld  %s\n", w->id.c_str(),
           (w->b - t0) / 1e9, (w->e - w->b) / 1e6, st.shareNs / 1e6,
           st.windowNs / 1e6, (long)st.launches, w->label.c_str());
    if (a.kernels) {
      auto ks = st.kernels.vals;
      std::stable_sort(ks.begin(), ks.end(),
                       [](const auto& x, const auto& y) { return x.second > y.second; });
      for (size_t k = 0; k < ks.size() && k < (size_t)a.kernels; k++) {
        std::string name = ks[k].first;
        if (name.size() > 100) name = name.substr(0, 97) + "...";
        double pct = st.shareNs ? 100.0 * ks[k].second / st.shareNs : 0;
        printf("           %5.1f%%  %9.2f ms  %s\n", pct, ks[k].second / 1e6,
               name.c_str());
      }
    }
  }
  if (rows.size() > (size_t)a.top)
    printf("# ... %zu more (--top)\n", rows.size() - (size_t)a.top);
  return 0;
}

// --------------------------------------------------------------- what-if

static int64_t launchTsOf(const Profile& prof, const Record& r) {
  auto it = prof.corr.find({r.pid, r.c});
  return it == prof.corr.end() ? -1 : it->second.ts;
}

// Reschedule the recorded timeline with per-record duration scaling; see the
// Python original for the constraint model. Returns the replayed makespan.
static double replay(const Profile& prof,
                     const std::function<double(const Record&)>& scaleFn) {
  std::map<std::tuple<std::string, int64_t, int64_t>, std::vector<const Record*>> streams;
  for (const Record& r : prof.records) streams[{r.pid, r.d, r.s}].push_back(&r);
  int64_t origMin = prof.records[0].b;
  for (const Record& r : prof.records) origMin = std::min(origMin, r.b);
  double spanEnd = 0;
  for (auto& kv : streams) {
    auto& rs = kv.second;
    std::stable_sort(rs.begin(), rs.end(),
                     [](const Record* a, const Record* b) { return a->b < b->b; });
    bool havePrev = false;
    int64_t prevOrig = 0;
    double prevNew = 0;
    for (const Record* r : rs) {
      double dur = (double)(r->e - r->b) * scaleFn(*r);
      int64_t lts = launchTsOf(prof, *r);
      double ob;
      if (havePrev && lts >= 0) ob = std::max<double>(prevOrig, lts);
      else if (havePrev) ob = prevOrig;
      else if (lts >= 0) ob = lts;
      else ob = r->b;
      double delta = std::max(0.0, r->b - ob);
      double nb;
      if (havePrev && lts >= 0) nb = std::max<double>(prevNew, lts);
      else if (havePrev) nb = prevNew;
      else if (lts >= 0) nb = lts;
      else nb = r->b;
      double ne = nb + delta + dur;
      prevOrig = r->e;
      prevNew = ne;
      havePrev = true;
      spanEnd = std::max(spanEnd, ne);
    }
  }
  return spanEnd - origMin;
}

static int cmdWhatif(const Args& a) {
  Profile prof = load(a.input);
  // The replay runs each stream in order. An RNGD PE group is not a stream:
  // its DMA engines and tensor units overlap (up to 6 DMAs at once), so
  // replaying NPU ops in order would invent a timeline that never happened.
  size_t npu = 0;
  for (const Record& r : prof.records) npu += isNpu(r.d);
  if (npu) {
    prof.records.erase(std::remove_if(prof.records.begin(), prof.records.end(),
                                      [](const Record& r) { return isNpu(r.d); }),
                       prof.records.end());
    fprintf(stderr, "# note: %zu NPU records left out — whatif replays in-order "
                    "streams, and RNGD DMA/compute engines run concurrently\n", npu);
  }
  if (prof.records.empty()) {
    fprintf(stderr, "xpuperf: no GPU activity recorded\n");
    return 1;
  }
  for (size_t i = 0; i < prof.records.size() && i < 100; i++)
    if (launchTsOf(prof, prof.records[i]) < 0) {
      fprintf(stderr, "# note: trace has no launch timestamps (old tracer) — "
                      "CPU-side constraints approximated by preserving all gaps\n\n");
      break;
    }
  double baseline = replay(prof, [](const Record&) { return 1.0; });
  int64_t totalGpu = 0, lo = prof.records[0].b, hi = prof.records[0].e;
  for (const Record& r : prof.records) {
    totalGpu += r.e - r.b;
    lo = std::min(lo, r.b);
    hi = std::max(hi, r.e);
  }
  auto experiment = [&](const std::function<bool(const Record&)>& match, double pct) {
    double scale = 1.0 - pct / 100.0;
    double span = replay(prof, [&](const Record& r) { return match(r) ? scale : 1.0; });
    return 100.0 * (baseline - span) / baseline;
  };
  printf("# xpuperf whatif — baseline replay span %.2f ms (measured %.2f ms), "
         "GPU time %.2f ms\n", baseline / 1e6, (hi - lo) / 1e6, totalGpu / 1e6);

  if (!a.target.empty()) {
    std::string kind = a.target.substr(0, a.target.find(':'));
    std::string rest = a.target.find(':') == std::string::npos
                           ? "" : a.target.substr(a.target.find(':') + 1);
    std::string label;
    std::function<bool(const Record&)> match;
    if (kind == "kernel" && !rest.empty()) {
      std::set<int64_t> ids;
      for (size_t i = 0; i < prof.names.size(); i++)
        if (prof.names[i].find(rest) != std::string::npos) ids.insert((int64_t)i);
      std::set<int64_t> used;
      for (const Record& r : prof.records) if (ids.count(r.n)) used.insert(r.n);
      if (used.empty()) {
        fprintf(stderr, "xpuperf: no GPU records match kernel substring '%s'\n",
                rest.c_str());
        return 1;
      }
      label = fmt("kernel: '%s' (%zu name(s))", rest.c_str(), used.size());
      match = [ids](const Record& r) { return ids.count(r.n) > 0; };
    } else if (kind == "stream" && !rest.empty()) {
      long d = 0, s = 0;
      sscanf(rest.c_str(), "%ld:%ld", &d, &s);
      label = fmt("stream: dev%ld stream%ld", d, s);
      match = [d, s](const Record& r) { return r.d == d && r.s == s; };
    } else if (kind == "gpu" && !rest.empty()) {
      long d = strtol(rest.c_str(), nullptr, 10);
      label = fmt("gpu: dev%ld", d);
      match = [d](const Record& r) { return r.d == d; };
    } else if (kind == "kernels" && !rest.empty()) {
      // every kernel on the device, copies excluded: what a larger GPU (more SMs,
      // e.g. a bigger MIG slice) speeds up, while host-bound memcpy stays put
      long d = strtol(rest.c_str(), nullptr, 10);
      label = fmt("kernels: dev%ld", d);
      match = [d](const Record& r) { return r.d == d && r.k == 0; };
    } else {
      fprintf(stderr, "xpuperf: --target must be kernel:<substr> | "
                      "stream:<dev>:<id> | gpu:<dev> | kernels:<dev>\n");
      return 1;
    }
    printf("# target %s — COZ-style virtual speedup curve\n\n", label.c_str());
    printf("# virtual speedup   program speedup\n");
    std::string sp = a.speedups;
    size_t i = 0;
    while (i <= sp.size()) {
      size_t j = sp.find(',', i);
      if (j == std::string::npos) j = sp.size();
      if (j > i) {
        double pct = strtod(sp.substr(i, j - i).c_str(), nullptr);
        printf("  %14.0f%%   %+14.2f%%\n", pct, experiment(match, pct));
      }
      i = j + 1;
    }
    return 0;
  }

  double pct = a.speedup;
  printf("# virtual speedup %.0f%% applied to each target independently\n\n", pct);
  struct Target { std::string label; std::function<bool(const Record&)> match;
                  int64_t ns; int kind; };
  OrderedAgg<int64_t> byName, byStream, byGpu;
  std::map<std::string, std::pair<int64_t, int64_t>> streamKey;
  for (const Record& r : prof.records) {
    int64_t dur = r.e - r.b;
    byName[std::to_string(r.n)] += dur;
    std::string sk = fmt("%ld:%ld", (long)r.d, (long)r.s);
    byStream[sk] += dur;
    streamKey[sk] = {r.d, r.s};
    byGpu[std::to_string(r.d)] += dur;
  }
  std::vector<Target> kernels, rest;
  for (auto& kv : byName.vals) {
    int64_t nid = strtoll(kv.first.c_str(), nullptr, 10);
    kernels.push_back({"kernel: " + prof.names[(size_t)nid],
                       [nid](const Record& r) { return r.n == nid; }, kv.second, 0});
  }
  for (auto& kv : byStream.vals) {
    auto ds = streamKey[kv.first];
    rest.push_back({fmt("stream: dev%ld stream%ld", (long)ds.first, (long)ds.second),
                    [ds](const Record& r) { return r.d == ds.first && r.s == ds.second; },
                    kv.second, 1});
  }
  for (auto& kv : byGpu.vals) {
    int64_t d = strtoll(kv.first.c_str(), nullptr, 10);
    rest.push_back({fmt("gpu: dev%ld", (long)d),
                    [d](const Record& r) { return r.d == d; }, kv.second, 2});
  }
  auto byNs = [](const Target& x, const Target& y) { return x.ns > y.ns; };
  std::stable_sort(kernels.begin(), kernels.end(), byNs);
  std::stable_sort(rest.begin(), rest.end(), byNs);
  printf("# %15s  %9s  target\n", "program-speedup", "gpu-time%");
  std::vector<Target> all;
  for (size_t i = 0; i < kernels.size() && i < (size_t)a.top; i++) all.push_back(kernels[i]);
  for (const Target& t : rest) all.push_back(t);
  for (Target& t : all) {
    std::string label = t.label;
    if (label.size() > 110) label = label.substr(0, 107) + "...";
    printf("  %+14.2f%%  %8.2f%%  %s\n", experiment(t.match, pct),
           100.0 * t.ns / totalGpu, label.c_str());
  }
  return 0;
}

// -------------------------------------------------------------------- coz

static int cmdCoz(const Args& a) {
  struct Round { double p = 0, dur = 0, tbusy = 0, prog = 0; std::string target; };
  std::vector<Round> rounds;
  std::vector<std::string> files = glob_(resolveInput(a.input), ".coz.jsonl");
  std::sort(files.begin(), files.end());
  for (const std::string& path : files)
    forEachJsonLine(path, [&](const gj::Value& v) {
      Round r;
      r.p = v["p"].asReal(0);
      r.dur = v["dur"].asReal(0);
      r.tbusy = v["tbusy"].asReal(0);
      r.target = v["target"].asStr();
      const gj::Value& pr = v["progress"];
      if (pr.type == gj::Value::OBJ && pr.obj)
        for (auto& kv : *pr.obj) r.prog += kv.second.asReal(0);
      if (r.prog > 0 && r.dur > 0) rounds.push_back(r);
    });
  if (rounds.empty()) {
    fprintf(stderr, "xpuperf: no experiment rounds with progress in '%s' — run "
                    "under XPUPERF_COZ with XPUPERF_PROGRESS() in the app\n",
            a.input.c_str());
    return 1;
  }
  std::string target = rounds[0].target;
  size_t nbase = 0;
  for (const Round& r : rounds) if (r.p == 0) nbase++;
  size_t nexp = rounds.size() - nbase;
  if (!nbase || !nexp) {
    fprintf(stderr, "xpuperf: need both baseline (p=0) and experiment rounds\n");
    return 1;
  }
  // Compare against ADJACENT baseline rounds so clock/thermal drift cancels.
  std::map<double, std::vector<double>> byP;
  for (size_t i = 0; i < rounds.size(); i++) {
    const Round& r = rounds[i];
    if (r.p == 0) continue;
    std::vector<double> neigh;
    for (long j : {(long)i - 1, (long)i + 1})
      if (j >= 0 && j < (long)rounds.size() && rounds[(size_t)j].p == 0)
        neigh.push_back(rounds[(size_t)j].dur / rounds[(size_t)j].prog);
    if (neigh.empty()) continue;
    double basePeriod = 0;
    for (double x : neigh) basePeriod += x;
    basePeriod /= neigh.size();
    double period = r.dur / r.prog;
    double delayPP = (r.p / 100.0) * r.tbusy / r.prog;
    byP[r.p].push_back(100.0 * (basePeriod - (period - delayPP)) / basePeriod);
  }
  double sumDur = 0, sumProg = 0, nIters = 0;
  for (const Round& r : rounds) {
    if (r.p == 0) { sumDur += r.dur; sumProg += r.prog; }
    nIters += r.prog;
  }
  printf("# xpuperf coz — online causal profiling, target %s\n", target.c_str());
  printf("# %zu baseline + %zu experiment rounds, %.0f progress hits, mean "
         "baseline period %.1f us\n", nbase, nexp, nIters, (sumDur / sumProg) / 1e3);
  printf("\n# virtual speedup   program speedup (measured)\n");
  for (auto& kv : byP) {
    const std::vector<double>& v = kv.second;
    double mean = 0;
    for (double x : v) mean += x;
    mean /= v.size();
    double sd = 0;
    for (double x : v) sd += (x - mean) * (x - mean);
    sd = sqrt(sd / v.size());
    printf("  %14.0f%%   %+13.2f%%  (±%.2f, n=%zu)\n", kv.first, mean, sd, v.size());
  }
  return 0;
}

// -------------------------------------------------------------- flamegraph

static int cmdFlamegraph(const Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  auto lines = foldedLines(prof, a);
  if (lines.empty()) {
    fprintf(stderr, "xpuperf: no GPU activity recorded\n");
    return 1;
  }
  struct Node { int64_t val = 0; OrderedAgg<size_t> kids; };
  std::vector<Node> pool(1);
  int64_t total = 0;
  for (auto& kv : lines) {
    total += kv.second;
    pool[0].val += kv.second;
    size_t cur = 0;
    size_t i = 0;
    while (i <= kv.first.size()) {
      size_t j = kv.first.find(';', i);
      if (j == std::string::npos) j = kv.first.size();
      std::string name = kv.first.substr(i, j - i);
      auto it = pool[cur].kids.idx.find(name);
      size_t next;
      if (it == pool[cur].kids.idx.end()) {
        next = pool.size();
        pool.emplace_back();
        pool[cur].kids[name] = next;
      } else {
        next = pool[cur].kids.vals[it->second].second;
      }
      pool[next].val += kv.second;
      cur = next;
      i = j + 1;
    }
  }
  const int W = 1400, RH = 17, PAD = 10;
  std::function<int(size_t)> depthOf = [&](size_t n) {
    int d = 0;
    for (auto& kv : pool[n].kids.vals) d = std::max(d, depthOf(kv.second));
    return 1 + d;
  };
  int H = depthOf(0) * RH + 2 * PAD + 20;
  struct Rect { double x, w; int y; std::string name; int64_t val; };
  std::vector<Rect> rects;
  auto color = [](const std::string& name) {
    uint64_t h = 0;
    for (unsigned char c : name) h += c;
    h = (h * 2654435761ULL) % 4294967296ULL;
    if (name.rfind("[GPU", 0) == 0)
      return fmt("rgb(%lu,%lu,%lu)", 80 + h % 60, 170 + h % 60, 80 + h % 40);
    if (name.rfind("[NPU", 0) == 0)
      return fmt("rgb(%lu,%lu,%lu)", 70 + h % 50, 130 + h % 50, 200 + h % 50);
    if (name.find("Launch") != std::string::npos ||
        name.find("Memcpy") != std::string::npos ||
        name.find("Memset") != std::string::npos)
      return fmt("rgb(%lu,%lu,%lu)", 220 + h % 30, 190 + h % 40, 60 + h % 50);
    return fmt("rgb(%lu,%lu,%lu)", 205 + h % 50, 90 + h % 60, 54 + h % 40);
  };
  std::function<void(size_t, const std::string&, double, int)> layout =
      [&](size_t node, const std::string& name, double x, int depth) {
        double w = (double)pool[node].val / total * (W - 2 * PAD);
        if (w >= 0.3) rects.push_back({x, w, H - PAD - (depth + 1) * RH, name,
                                       pool[node].val});
        double cx = x;
        auto kids = pool[node].kids.vals;
        // Children widest-first, except the root level under --by-request:
        // requests read left to right, and near-equal columns in width order
        // would come out shuffled.
        if (a.byRequest && depth == 0) {
          auto key = [](const std::string& n) -> std::pair<int, long> {
            if (n.rfind("[req ", 0) == 0)
              return {0, strtol(n.c_str() + 5, nullptr, 10)};
            return {1, 0};
          };
          std::stable_sort(kids.begin(), kids.end(), [&](const auto& p, const auto& q) {
            auto kp = key(p.first), kq = key(q.first);
            if (kp != kq) return kp < kq;
            return p.first < q.first;
          });
        } else {
          std::stable_sort(kids.begin(), kids.end(), [&](const auto& p, const auto& q) {
            return pool[p.second].val > pool[q.second].val;
          });
        }
        for (auto& kv : kids) {
          layout(kv.second, kv.first, cx, depth + 1);
          cx += (double)pool[kv.second].val / total * (W - 2 * PAD);
        }
      };
  layout(0, "all", PAD, 0);

  auto esc = [](const std::string& s) {
    std::string o;
    for (char c : s) {
      if (c == '&') o += "&amp;";
      else if (c == '<') o += "&lt;";
      else if (c == '>') o += "&gt;";
      else o += c;
    }
    return o;
  };
  std::string svg =
      fmt("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" "
          "font-family=\"monospace\" font-size=\"11\">\n"
          "<rect width=\"%d\" height=\"%d\" fill=\"#f8f8f8\"/>\n"
          "<text x=\"%d\" y=\"%d\" text-anchor=\"middle\" font-size=\"14\">"
          "xpuperf flamegraph — GPU time (total %.1f ms)</text>",
          W, H, W, H, W / 2, PAD + 8, total / 1e6);
  for (const Rect& r : rects) {
    std::string label;
    if (r.w > 25) {
      size_t n = (size_t)std::max(1, (int)(r.w / 6.5));
      label = esc(r.name.substr(0, std::min(n, r.name.size())));
    }
    svg += fmt("\n<g><title>%s — %.3f ms (%.2f%%)</title>"
               "<rect x=\"%.2f\" y=\"%d\" width=\"%.2f\" height=\"%d\" fill=\"%s\" "
               "rx=\"1\"/><text x=\"%.2f\" y=\"%d\">%s</text></g>",
               esc(r.name).c_str(), r.val / 1e6, 100.0 * r.val / total, r.x, r.y,
               std::max(r.w, 0.3), RH - 1, color(r.name).c_str(), r.x + 2, r.y + 12,
               label.c_str());
  }
  svg += "\n</svg>";
  std::string out = a.output.empty() ? "outputs/gpu_flame.svg" : a.output;
  ensureParent(out);
  FILE* f = fopen(out.c_str(), "w");
  if (!f) { perror("xpuperf"); return 1; }
  fwrite(svg.data(), 1, svg.size(), f);
  fclose(f);
  fprintf(stderr, "[xpuperf] flamegraph -> %s\n", out.c_str());
  return 0;
}
