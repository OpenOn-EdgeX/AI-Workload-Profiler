// npu-import: the FuriosaAI RNGD device timeline as xpuperf records.
// Included by xpuperf_cmds.inc.
//
// `xpuperf record --npu` leaves, per process, <pid>.npu_calls.jsonl -- the
// Python calls into the RNGD runtime the tracer hooked (span + callchain,
// CLOCK_REALTIME) -- and one of two device-side files:
//
//   <pid>.npu_counters.jsonl  (default) the PE groups' hardware counters as the
//       tracer's poller saw them change. Each change is one finished task:
//       CycleCount says when on the device clock, TaskCycleCount how long it
//       executed. One record per task, no op detail, ~zero overhead.
//   <pid>.npu_trace.json  (record --npu-trace) the Chrome trace of the Furiosa
//       SDK profiler: every device op (TuExec, ParallelCopy, DMA ...) with its
//       own span, at the profiler's cost (+18% on resnet18).
//
// This joins host and device into a pseudo-process `npu<pid>` in the format the
// tracer writes for CUDA -- records, names, stacks, corr2stack, meta -- so
// every analysis command reads NPU work exactly like GPU work, with the device
// leaf labelled [NPU]. A trace, when present, wins over counters.
//
// Launch sites. Device work carries no link back to the host, so it is matched
// to the hooked calls by time:
//   trace: "Task" events with a begin cycle split the ops into tasks, and tasks
//     are matched in FIFO order to the runtime's Stream::launch spans (the RNGD
//     stream runs tasks in submission order). Each task takes the callchain of
//     the innermost hooked call containing its submission.
//   counters: tasks are matched in FIFO order to the outermost calls of the
//     one hooked method whose call count is closest to the task count
//     (Runnable.execute for furiosa-torch). FIFO rather than "the latest call
//     before the task" because the host runs ahead: resnet18 has ~15 executes
//     queued before the first task finishes.
// With several NPU devices driven at once the submissions carry no device, so
// the match is only right for one device per process.
//
// Clocks. Records are on the tracer's CUPTI clock; meta.json's clk_rt pair maps
// realtime onto it (an NPU-only process still has that pair -- the CUPTI clock
// runs without a GPU). Counter times come from a least-squares fit of the
// device cycle counter against the poll times that bracket each change.

// record "d" = kNpuDeviceBase (1000) + chip index, see xpuperf_analyze.cpp

static int64_t jsonNum(const gj::Value& v, int64_t dflt = -1) {
  if (v.type == gj::Value::INT) return v.asInt();
  if (v.type == gj::Value::REAL) return (int64_t)v.asReal();
  if (v.type == gj::Value::STR && !v.asStr().empty())
    return strtoll(v.asStr().c_str(), nullptr, 10);
  return dflt;
}

struct NpuOp {
  int64_t b, e, chip, pe;
  std::string name;
  int kind;      // 0 compute, 1 copy, 2 memset -- same codes as CUDA records
  int64_t call;  // index into the hooked calls, -1 = no launch site
  int64_t subTs; // the submission's time (realtime), -1 = none
};

struct NpuCallRec { int64_t b, e, tid, n, st, g; };  // g: compiled graph, 0 = unknown

// the innermost hooked call containing t, or -1
static int64_t npuCallAt(const std::vector<NpuCallRec>& calls, int64_t t) {
  int64_t best = -1;
  for (size_t i = 0; i < calls.size() && calls[i].b <= t; i++)
    if (t <= calls[i].e &&
        (best < 0 || calls[i].e - calls[i].b < calls[best].e - calls[best].b))
      best = (int64_t)i;
  return best;
}

// indices of the hooked calls not nested in an earlier one
static std::vector<int64_t> npuOutermost(const std::vector<NpuCallRec>& calls) {
  std::vector<int64_t> out;
  int64_t outerEnd = -1;
  for (size_t i = 0; i < calls.size(); i++)
    if (calls[i].b >= outerEnd) { out.push_back((int64_t)i); outerEnd = calls[i].e; }
  return out;
}

// The submitting calls, in order, when nothing better says which calls launch
// tasks: the outermost calls of the one method whose count is closest to the
// number of tasks (ties: more total time, then the lower name id). Other hooked
// methods -- tensor-copy helpers, compile-time calls -- launch no task, and
// counting them would shift every later match.
static std::vector<int64_t> npuSubmitters(const std::vector<NpuCallRec>& calls, size_t nTasks) {
  std::vector<int64_t> outer = npuOutermost(calls);
  std::map<int64_t, std::pair<int64_t, int64_t>> per;  // name -> (count, total ns)
  for (int64_t i : outer) {
    auto& p = per[calls[(size_t)i].n];
    p.first++;
    p.second += calls[(size_t)i].e - calls[(size_t)i].b;
  }
  int64_t best = -1, bestDiff = 0, bestDur = 0;
  for (const auto& kv : per) {
    int64_t diff = std::llabs(kv.second.first - (int64_t)nTasks);
    if (best < 0 || diff < bestDiff || (diff == bestDiff && kv.second.second > bestDur)) {
      best = kv.first;
      bestDiff = diff;
      bestDur = kv.second.second;
    }
  }
  std::vector<int64_t> out;
  for (int64_t i : outer)
    if (calls[(size_t)i].n == best) out.push_back(i);
  return out;
}

// FIFO: the k-th task (by start) takes the k-th submission, which must not
// come after the task started; a task with none of its own reuses the last.
// Sets call/subTs on each op of `order`; returns how many reused one.
static size_t npuMatchFifo(const std::vector<NpuCallRec>& calls,
                           const std::vector<int64_t>& subs, std::vector<NpuOp>& ops,
                           const std::vector<size_t>& order) {
  size_t next = 0, late = 0;
  for (size_t k : order) {
    NpuOp& o = ops[k];
    int64_t sub = -1;
    if (next < subs.size() && calls[(size_t)subs[next]].b <= o.b) {
      sub = subs[next++];
    } else if (next > 0) {
      sub = subs[next - 1];
      late++;
    }
    if (sub >= 0) {
      o.call = sub;
      o.subTs = calls[(size_t)sub].b;
    }
  }
  return late;
}

// An SDK Chrome trace: its device ops (sorted by start), the starts of its
// tasks ("Task" events with a begin cycle) and the runtime's Stream::launch
// spans, both sorted.
static bool npuParseTrace(const std::string& path, std::vector<NpuOp>& ops,
                          std::vector<std::pair<int64_t, int64_t>>& taskStarts,
                          std::vector<std::pair<int64_t, int64_t>>& launches) {
  std::string text;
  gj::Value trace;
  if (!readFile(path, text) || !gj::parse(text, trace)) return false;
  const gj::Value& evs = trace.type == gj::Value::OBJ ? trace["traceEvents"] : trace;
  for (const gj::Value& e : evs.items()) {
    const std::string cat = e["cat"].asStr("");
    const std::string ph = e["ph"].asStr("");
    const std::string name = e["name"].asStr("");
    const gj::Value& a = e["args"];
    if (cat == "Furiosa" && ph == "b") {
      int64_t b = jsonNum(a["start_ts"]), en = jsonNum(a["end_ts"]);
      int64_t chip = jsonNum(a["chip_index"], 0), pe = jsonNum(a["pe_start"], 0);
      if (name == "Task") {
        if (jsonNum(a["begin_cycle"], 0) != 0) taskStarts.push_back({b, chip});
        continue;
      }
      if (b < 0 || en < b) continue;
      int kind = 1;
      if (name.find("TuExec") != std::string::npos) kind = 0;
      else if (name.find("MemSet") != std::string::npos) kind = 2;
      ops.push_back({b, en, chip, pe, name, kind, -1, -1});
    } else if (cat == "DeviceRuntime2" && ph == "X" && name == "Stream::launch") {
      launches.push_back({jsonNum(a["start_ts"]), jsonNum(a["end_ts"])});
    }
  }
  std::stable_sort(ops.begin(), ops.end(),
                   [](const NpuOp& x, const NpuOp& y) { return x.b < y.b; });
  std::sort(taskStarts.begin(), taskStarts.end());
  std::sort(launches.begin(), launches.end());
  return true;
}

// the task (index into taskStarts) each op of a parsed trace belongs to
static std::vector<size_t> npuOpTasks(const std::vector<NpuOp>& ops,
                                      const std::vector<std::pair<int64_t, int64_t>>& taskStarts) {
  std::vector<size_t> opTask(ops.size(), 0);
  size_t t = 0;
  for (size_t i = 0; i < ops.size(); i++) {
    while (t + 1 < taskStarts.size() && taskStarts[t + 1].first <= ops[i].b) t++;
    opTask[i] = t;
  }
  return opTask;
}

// SDK trace -> one op per device event. Returns the task and submission counts
// through *tasks / *subs, and how many tasks reused a submission through *late.
static bool npuOpsFromTrace(const std::string& path, const std::vector<NpuCallRec>& calls,
                            std::vector<NpuOp>& ops, size_t* tasks, size_t* subsN,
                            size_t* late, bool* fromLaunch) {
  std::vector<std::pair<int64_t, int64_t>> taskStarts;   // (start, chip)
  std::vector<std::pair<int64_t, int64_t>> launches;     // runtime Stream::launch spans
  if (!npuParseTrace(path, ops, taskStarts, launches)) return false;

  std::vector<int64_t> subs;
  if (!launches.empty()) {
    for (const auto& l : launches) subs.push_back(l.first);
  } else {
    for (int64_t i : npuSubmitters(calls, std::max<size_t>(taskStarts.size(), 1)))
      subs.push_back(calls[(size_t)i].b);
  }
  std::vector<size_t> opTask = npuOpTasks(ops, taskStarts);
  size_t nTasks = std::max<size_t>(taskStarts.size(), 1);
  std::vector<int64_t> taskCall(nTasks, -1), taskSubTs(nTasks, -1);
  size_t next = 0;
  *late = 0;
  for (size_t t = 0; t < nTasks; t++) {
    int64_t start = taskStarts.empty() ? (ops.empty() ? 0 : ops[0].b) : taskStarts[t].first;
    if (next < subs.size() && subs[next] <= start) {
      taskSubTs[t] = subs[next++];
    } else if (next > 0) {  // more tasks than submissions: reuse the last one
      taskSubTs[t] = subs[next - 1];
      (*late)++;
    }
    if (taskSubTs[t] >= 0) taskCall[t] = npuCallAt(calls, taskSubTs[t]);
  }
  for (size_t i = 0; i < ops.size(); i++) {
    ops[i].call = taskCall[opTask[i]];
    ops[i].subTs = taskSubTs[opTask[i]];
  }
  *tasks = taskStarts.size();
  *subsN = subs.size();
  *fromLaunch = !launches.empty();
  return true;
}

// furiosa-llm's EDF profiler (EDF_PROFILER_OUTPUT_PATH, TUC_PROFILE_LEVEL=info):
// one CSV row per executed program, in execution order -- leader PE group,
// program name (e.g. "Attention(AttentionBucket { batch_size: 1, ... }) #0")
// and its cycles. No timestamps; the counters supply those.
struct EdfRow { int64_t chip, pe, peEnd, cyc; std::string name; };

static std::vector<EdfRow> npuReadEdf(const std::string& path) {
  std::vector<EdfRow> out;
  std::string text;
  if (!readFile(path, text)) return out;
  size_t i = 0;
  bool header = true;
  while (i < text.size()) {
    size_t j = text.find('\n', i);
    if (j == std::string::npos) j = text.size();
    std::string line = text.substr(i, j - i);
    i = j + 1;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (header) { header = false; continue; }  // leader_device,name,cycle
    std::vector<std::string> f;
    std::string cur;
    bool quoted = false;
    for (size_t k = 0; k < line.size(); k++) {
      const char ch = line[k];
      if (quoted) {
        if (ch == '"' && k + 1 < line.size() && line[k + 1] == '"') { cur += '"'; k++; }
        else if (ch == '"') quoted = false;
        else cur += ch;
      } else if (ch == '"') {
        quoted = true;
      } else if (ch == ',') {
        f.push_back(cur);
        cur.clear();
      } else {
        cur += ch;
      }
    }
    f.push_back(cur);
    if (f.size() < 3) continue;
    unsigned chip = 0, a = 0, b = 0;
    int used = 0;
    if (sscanf(f[0].c_str(), "npu%upe%u%n", &chip, &a, &used) != 2) continue;
    b = a;
    if (f[0][(size_t)used] == '-') sscanf(f[0].c_str() + used, "-%u", &b);
    out.push_back({(int64_t)chip, (int64_t)a, (int64_t)b, strtoll(f[2].c_str(), nullptr, 10), f[1]});
  }
  return out;
}

// Lines EDF programs up with counter changes, in order. A change normally is
// one program; a change that took several (they finished within one poll) has
// task cycles = their sum plus a per-task overhead the EDF figure leaves out
// (seen 3k-25k cycles). Returns (first row, count) per change, count 0 when
// nothing fits; then the next rows offset where three changes fit one-to-one
// is searched to resync.
static std::vector<std::pair<size_t, size_t>> npuAlignEdf(const std::vector<int64_t>& D,
                                                          const std::vector<int64_t>& c) {
  const int64_t kOmax = 40000;
  std::vector<std::pair<size_t, size_t>> out;
  size_t i = 0;
  for (size_t j = 0; j < D.size(); j++) {
    size_t got = 0;
    int64_t sum = 0;
    for (size_t n = 1; n <= 32 && i + n <= c.size(); n++) {
      sum += c[i + n - 1];
      if (sum > D[j]) break;
      if (D[j] - sum <= (int64_t)n * kOmax) { got = n; break; }
    }
    if (got == 0) {
      for (size_t skip = 1; skip <= 8 && got == 0; skip++) {
        const size_t k = i + skip;
        bool fits = true;
        for (size_t q = 0; q < 3 && fits; q++)
          fits = k + q < c.size() && j + q < D.size() && D[j + q] >= c[k + q] &&
                 D[j + q] - c[k + q] <= kOmax;
        if (fits) { i = k; got = 1; }
      }
      if (got == 0) { out.push_back({i, 0}); continue; }
    }
    out.push_back({i, got});
    i += got;
  }
  return out;
}

// Launch sites by containment, for submitters that run many tasks per call
// (furiosa-llm's LLM.generate runs a whole prefill + decode inside one call):
// each task takes the latest submitting call that began before it. Returns
// how many tasks started after that call had already returned.
static size_t npuMatchContain(const std::vector<NpuCallRec>& calls,
                              const std::vector<int64_t>& subs, std::vector<NpuOp>& ops) {
  size_t k = 0, late = 0;
  for (NpuOp& o : ops) {  // ops are sorted by start
    while (k + 1 < subs.size() && calls[(size_t)subs[k + 1]].b <= o.b) k++;
    if (subs.empty() || calls[(size_t)subs[k]].b > o.b) continue;
    o.call = subs[k];
    o.subTs = calls[(size_t)subs[k]].b;
    if (o.b > calls[(size_t)subs[k]].e) late++;
  }
  return late;
}

// PE counters -> one op per task. *groups gets the number of PE groups.
// With EDF rows, each task is named after its program (rows of the group's own
// leader; a group with none borrows another group's on the same chip when at
// least 90% of its changes line up -- tensor-parallel groups run the same
// programs) and a change holding several programs is split back into them.
// *edfNamed counts tasks so named.
static bool npuOpsFromCounters(const std::string& path, const std::vector<NpuCallRec>& calls,
                               const std::vector<EdfRow>& edf, std::vector<NpuOp>& ops,
                               size_t* groupsN, size_t* subsN, size_t* late,
                               size_t* edfNamed) {
  struct Row { int64_t t0, t, chip, pe, peEnd, cyc, task, hz; bool base; };
  std::vector<Row> rows;
  forEachJsonLine(path, [&](const gj::Value& v) {
    rows.push_back({v["t0"].asInt(), v["t"].asInt(), v["chip"].asInt(), v["pe"].asInt(),
                    v["pe_end"].asInt(), v["cyc"].asInt(), v["task"].asInt(),
                    v["hz"].asInt(2000000000), v["base"].asInt() != 0});
  });
  if (rows.empty()) return false;
  std::vector<std::tuple<int64_t, int64_t, int64_t>> keys;  // groups, first-seen order
  for (const Row& r : rows) {
    auto k = std::make_tuple(r.chip, r.pe, r.peEnd);
    if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
  }
  *edfNamed = 0;
  for (const auto& key : keys) {
    const int64_t chip = std::get<0>(key), pe = std::get<1>(key), peEnd = std::get<2>(key);
    std::vector<NpuOp> gops;
    std::vector<int64_t> gdk;  // task cycles of each of gops
    const std::string name = pe == peEnd ? fmt("pe%ld task", (long)pe)
                                         : fmt("pe%ld-%ld task", (long)pe, (long)peEnd);
    // segments: a counter that goes backwards (device reopened) starts over
    struct Change { int64_t t0, t, x, dk; };
    std::vector<std::vector<Change>> segs;
    std::vector<std::pair<int64_t, int64_t>> refs;  // (t, cyc) of each segment's base
    std::vector<int64_t> hzs;
    const Row* prev = nullptr;
    for (const Row& r : rows) {
      if (r.chip != chip || r.pe != pe || r.peEnd != peEnd) continue;
      if (r.base || prev == nullptr || r.cyc < prev->cyc || r.task < prev->task) {
        segs.emplace_back();
        refs.push_back({r.t, r.cyc});
        hzs.push_back(r.hz > 0 ? r.hz : 2000000000);
        prev = &r;
        continue;
      }
      if (r.cyc == prev->cyc && r.task == prev->task) { prev = &r; continue; }
      segs.back().push_back({r.t0, r.t, r.cyc - refs.back().second, r.task - prev->task});
      prev = &r;
    }
    for (size_t si = 0; si < segs.size(); si++) {
      const std::vector<Change>& ch = segs[si];
      if (ch.empty()) continue;
      const int64_t tRef = refs[si].first;
      const double nominal = 1e9 / (double)hzs[si];  // ns per cycle
      const double n = (double)ch.size();
      double mx = 0, my = 0;
      for (const Change& c : ch) {
        mx += (double)c.x;
        my += (double)(c.t0 + (c.t - c.t0) / 2 - tRef);
      }
      mx /= n;
      my /= n;
      double slope = nominal, icpt = 0;
      bool fit = false;
      if (ch.size() >= 8) {
        double sxx = 0, sxy = 0;
        for (const Change& c : ch) {
          const double dx = (double)c.x - mx;
          sxx += dx * dx;
          sxy += dx * ((double)(c.t0 + (c.t - c.t0) / 2 - tRef) - my);
        }
        if (sxx > 0) {
          const double s = sxy / sxx;
          if (std::fabs(s / nominal - 1.0) <= 0.01) { slope = s; icpt = my - s * mx; fit = true; }
        }
      }
      if (!fit) {
        double acc = 0;
        for (const Change& c : ch)
          acc += (double)(c.t0 + (c.t - c.t0) / 2 - tRef) - slope * (double)c.x;
        icpt = acc / n;
      }
      for (const Change& c : ch) {
        const int64_t end = tRef + (int64_t)std::floor(icpt + slope * (double)c.x + 0.5);
        const int64_t busy = (int64_t)std::floor((double)c.dk * slope + 0.5);
        gops.push_back({end - busy, end, chip, pe, name, 0, -1, -1});
        gdk.push_back(c.dk);
      }
    }
    // EDF rows for this group: its own, else another leader's on this chip
    std::vector<size_t> rowsOf;
    bool borrowed = false;
    for (size_t i = 0; i < edf.size(); i++)
      if (edf[i].chip == chip && edf[i].pe == pe && edf[i].peEnd == peEnd) rowsOf.push_back(i);
    if (rowsOf.empty()) {
      for (size_t i = 0; i < edf.size(); i++)
        if (edf[i].chip == chip &&
            (rowsOf.empty() || (edf[i].pe == edf[rowsOf[0]].pe &&
                                edf[i].peEnd == edf[rowsOf[0]].peEnd)))
          rowsOf.push_back(i);
      borrowed = true;
    }
    if (!rowsOf.empty() && !gops.empty()) {
      std::vector<int64_t> cyc;
      for (size_t i : rowsOf) cyc.push_back(edf[i].cyc);
      std::vector<std::pair<size_t, size_t>> al = npuAlignEdf(gdk, cyc);
      size_t fit = 0;
      for (const auto& a : al) fit += a.second > 0;
      if (!borrowed || 10 * fit >= 9 * al.size()) {
        std::vector<NpuOp> named;
        for (size_t k = 0; k < gops.size(); k++) {
          const NpuOp& o = gops[k];
          const size_t r0 = al[k].first, n = al[k].second;
          if (n == 0) { named.push_back(o); continue; }
          int64_t sum = 0;
          for (size_t q = 0; q < n; q++) sum += cyc[r0 + q];
          int64_t cursor = o.b;
          for (size_t q = 0; q < n; q++) {
            const int64_t len = q + 1 == n ? o.e - cursor
                                           : (int64_t)std::floor((double)(o.e - o.b) *
                                                                     (double)cyc[r0 + q] /
                                                                     (double)sum + 0.5);
            NpuOp part = o;
            part.b = cursor;
            part.e = cursor + len;
            part.name = edf[rowsOf[r0 + q]].name;
            named.push_back(part);
            cursor += len;
          }
          *edfNamed += n;
        }
        gops.swap(named);
      }
    }
    ops.insert(ops.end(), gops.begin(), gops.end());
  }
  std::stable_sort(ops.begin(), ops.end(),
                   [](const NpuOp& x, const NpuOp& y) { return x.b < y.b; });
  std::vector<size_t> order(ops.size());
  for (size_t i = 0; i < ops.size(); i++) order[i] = i;
  std::vector<int64_t> subs = npuSubmitters(calls, ops.size());
  // a submitter called far less often than tasks run launches many per call
  *late = !subs.empty() && 2 * subs.size() < ops.size() ? npuMatchContain(calls, subs, ops)
                                                         : npuMatchFifo(calls, subs, ops, order);
  *groupsN = keys.size();
  *subsN = subs.size();
  return true;
}

// Op detail for counter tasks from the sampled SDK traces (<pid>.npu_sample.*).
// A sampled task is replaced by its traced ops. Every other task of the same
// program -- same PE group, same launch site -- gets the op mix of that
// program's last sampled task, stretched to its own measured length: op
// offsets and lengths scale by (task length / sampled task length). Tasks of a
// program never sampled stay one record. *traced / *projected count tasks.
static void npuExpandSamples(const std::vector<std::string>& samples,
                             const std::vector<NpuCallRec>& calls, std::vector<NpuOp>& ops,
                             size_t* traced, size_t* projected) {
  *traced = *projected = 0;
  struct Sampled { int64_t b, e, chip, pe; std::vector<NpuOp> ops; };
  std::vector<Sampled> sampled;
  for (const std::string& path : samples) {
    std::vector<NpuOp> sops;
    std::vector<std::pair<int64_t, int64_t>> taskStarts, launches;
    if (!npuParseTrace(path, sops, taskStarts, launches) || sops.empty()) continue;
    std::vector<size_t> opTask = npuOpTasks(sops, taskStarts);
    std::vector<Sampled> here(std::max<size_t>(taskStarts.size(), 1));
    for (size_t i = 0; i < sops.size(); i++) {
      Sampled& t = here[opTask[i]];
      if (t.ops.empty()) { t.b = sops[i].b; t.e = sops[i].e; t.chip = sops[i].chip; t.pe = sops[i].pe; }
      t.b = std::min(t.b, sops[i].b);
      t.e = std::max(t.e, sops[i].e);
      t.ops.push_back(sops[i]);
    }
    for (Sampled& t : here)
      if (!t.ops.empty()) sampled.push_back(std::move(t));
  }
  if (sampled.empty()) return;

  // each sampled task -> the counter task it overlaps most (same PE group)
  std::vector<int64_t> match(ops.size(), -1);  // counter op -> sampled index
  for (size_t si = 0; si < sampled.size(); si++) {
    const Sampled& t = sampled[si];
    int64_t best = -1, bestOv = 0;
    for (size_t i = 0; i < ops.size(); i++) {
      if (ops[i].chip != t.chip || ops[i].pe != t.pe) continue;
      const int64_t ov = std::min(ops[i].e, t.e) - std::max(ops[i].b, t.b);
      if (ov > bestOv) { best = (int64_t)i; bestOv = ov; }
    }
    const int64_t shorter = best < 0 ? 0 : std::min(ops[(size_t)best].e - ops[(size_t)best].b,
                                                    t.e - t.b);
    if (best >= 0 && 2 * bestOv > shorter && match[(size_t)best] < 0)
      match[(size_t)best] = (int64_t)si;
  }
  // program key -> the last sampled task of that program
  auto keyOf = [&](const NpuOp& o) {
    const NpuCallRec* c = o.call >= 0 ? &calls[(size_t)o.call] : nullptr;
    return std::make_tuple(o.chip, o.pe, c ? c->n : -1, c ? c->st : -1);
  };
  std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, int64_t> tmpl;
  for (size_t i = 0; i < ops.size(); i++)
    if (match[i] >= 0) tmpl[keyOf(ops[i])] = match[i];

  std::vector<NpuOp> out;
  for (size_t i = 0; i < ops.size(); i++) {
    const NpuOp& task = ops[i];
    int64_t si = match[i];
    if (si >= 0) {  // traced: the real ops
      for (NpuOp o : sampled[(size_t)si].ops) {
        o.call = task.call;
        o.subTs = task.subTs;
        out.push_back(o);
      }
      (*traced)++;
      continue;
    }
    auto it = tmpl.find(keyOf(task));
    if (it == tmpl.end()) { out.push_back(task); continue; }
    const Sampled& t = sampled[(size_t)it->second];
    const double scale = t.e > t.b ? (double)(task.e - task.b) / (double)(t.e - t.b) : 1.0;
    for (NpuOp o : t.ops) {
      const int64_t b = task.b + (int64_t)std::floor((double)(o.b - t.b) * scale + 0.5);
      const int64_t e = task.b + (int64_t)std::floor((double)(o.e - t.b) * scale + 0.5);
      o.b = b;
      o.e = e;
      o.call = task.call;
      o.subTs = task.subTs;
      out.push_back(o);
    }
    (*projected)++;
  }
  std::stable_sort(out.begin(), out.end(),
                   [](const NpuOp& x, const NpuOp& y) { return x.b < y.b; });
  ops.swap(out);
}

static int npuImportOne(const std::string& indir, const std::string& pid) {
  const std::string src = indir + "/" + pid + ".";
  const std::string dst = indir + "/npu" + pid + ".";

  std::vector<NpuCallRec> calls;
  forEachJsonLine(src + "npu_calls.jsonl", [&](const gj::Value& v) {
    calls.push_back({v["b"].asInt(), v["e"].asInt(), v["tid"].asInt(), v["n"].asInt(),
                     v["st"].asInt(), v["g"].asInt(0)});
  });
  std::sort(calls.begin(), calls.end(), [](const NpuCallRec& x, const NpuCallRec& y) {
    return x.b != y.b ? x.b < y.b : x.e > y.e;  // outer before inner at the same start
  });

  std::vector<NpuOp> ops;
  size_t tasks = 0, subs = 0, late = 0, groups = 0, edfNamed = 0;
  bool fromLaunch = false;
  bool trace = exists(src + "npu_trace.json");
  if (trace) {
    if (!npuOpsFromTrace(src + "npu_trace.json", calls, ops, &tasks, &subs, &late,
                         &fromLaunch)) {
      fprintf(stderr, "xpuperf npu-import: %snpu_trace.json unreadable\n", src.c_str());
      return 1;
    }
    // The SDK profiler sees only work that runs through furiosa-torch's
    // runtime; furiosa-llm's native engine leaves it an empty trace, while the
    // PE counters, recorded in every mode, still hold every task.
    if (ops.empty() && exists(src + "npu_counters.jsonl")) {
      fprintf(stderr, "xpuperf npu-import: no device ops in %snpu_trace.json; "
                      "using the PE counters\n", src.c_str());
      trace = false;
      tasks = subs = late = 0;
      fromLaunch = false;
    }
  }
  if (!trace && !npuOpsFromCounters(src + "npu_counters.jsonl", calls,
                                    npuReadEdf(src + "npu_edf.csv"), ops, &groups, &subs,
                                    &late, &edfNamed)) {
    fprintf(stderr, "xpuperf npu-import: no NPU device data for pid %s\n", pid.c_str());
    return 1;
  }
  if (ops.empty()) {
    fprintf(stderr, trace ? "xpuperf npu-import: no device ops in %snpu_trace.json "
                            "(the SDK profiler must run at op detail: ProfileScope.Full, or "
                            "FURIOSA_TORCH_PROFILE=trace on 2026.4)\n"
                          : "xpuperf npu-import: no NPU task finished in %snpu_counters.jsonl\n",
            src.c_str());
    return 1;
  }
  size_t traced = 0, projected = 0;
  if (!trace) {
    tasks = ops.size();
    std::vector<std::string> samples;
    for (const std::string& path : glob_(indir, ".json")) {
      const std::string base = basename_(path);
      if (base.rfind(pid + ".npu_sample.", 0) == 0) samples.push_back(path);
    }
    std::sort(samples.begin(), samples.end());
    npuExpandSamples(samples, calls, ops, &traced, &projected);
  }

  // Per compiled graph (sitecustomize's npu_graphs.jsonl, with the compiler
  // summary's FLOPs and DRAM plan): runs = submissions tagged with the graph
  // that got device work, busy = the union of that work's device time.
  std::map<int64_t, std::pair<std::set<int64_t>, std::vector<std::pair<int64_t, int64_t>>>> use;
  for (const NpuOp& o : ops)
    if (o.call >= 0 && calls[(size_t)o.call].g > 0) {
      auto& u = use[calls[(size_t)o.call].g];
      u.first.insert(o.call);
      u.second.push_back({o.b, o.e});
    }
  std::string graphs;
  forEachJsonLine(src + "npu_graphs.jsonl", [&](const gj::Value& v) {
    auto it = use.find(v["g"].asInt(0));
    if (it == use.end()) return;  // compiled, never run
    auto& spans = it->second.second;
    std::sort(spans.begin(), spans.end());
    int64_t busy = 0, b = -1, e = -1;
    for (const auto& sp : spans) {
      if (sp.first > e) {
        busy += e - b;
        b = sp.first;
        e = sp.second;
      } else {
        e = std::max(e, sp.second);
      }
    }
    busy += e - b;
    graphs += fmt("%s{\"g\":%ld,\"at\":\"%s\",\"summary\":%s,\"flops\":%ld,\"flops_hw\":%ld,"
                  "\"dram\":[%ld,%ld,%ld,%ld],\"est_cycles\":%ld,\"runs\":%zu,\"busy_ns\":%ld}",
                  graphs.empty() ? "" : ",", (long)v["g"].asInt(0),
                  jsonEscape(v["at"].asStr("?")).c_str(),
                  v["cache"].type == gj::Value::STR ? "true" : "false",
                  (long)v["flops"].asInt(0), (long)v["flops_hw"].asInt(0),
                  (long)v["dram_io"].asInt(0), (long)v["dram_weight"].asInt(0),
                  (long)v["dram_stack"].asInt(0), (long)v["dram_inter_chip"].asInt(0),
                  (long)v["est_cycles"].asInt(0), it->second.first.size(), (long)busy);
  });

  std::string text;
  std::vector<std::string> names;
  forEachJsonLine(src + "names.jsonl", [&](const gj::Value& v) {
    names.push_back(v["name"].asStr(""));
  });
  std::vector<std::string> stackLines;
  if (readFile(src + "stacks.jsonl", text)) {
    size_t i = 0;
    while (i < text.size()) {
      size_t j = text.find('\n', i);
      if (j == std::string::npos) j = text.size();
      if (j > i) stackLines.push_back(text.substr(i, j - i));
      i = j + 1;
    }
  }
  gj::Value meta;
  int64_t rt2cupti = 0;
  if (readFile(src + "meta.json", text) && gj::parse(text, meta)) {
    const gj::Array& p = meta["clk_rt"].items();
    if (p.size() == 2 && p[0].asInt() > 0) rt2cupti = p[0].asInt() - p[1].asInt();
  }

  // write npu<pid>.*: stacks and names are the subset the matched calls use
  std::map<int64_t, int64_t> stackMap, nameMap;
  std::vector<std::string> outNames;
  auto nameId = [&](const std::string& n) -> int64_t {
    for (size_t i = 0; i < outNames.size(); i++)
      if (outNames[i] == n) return (int64_t)i;
    outNames.push_back(n);
    return (int64_t)outNames.size() - 1;
  };
  std::map<std::string, int64_t> opNameIds;
  FILE* fr = fopen((dst + "records.jsonl").c_str(), "w");
  FILE* fc = fopen((dst + "corr2stack.txt").c_str(), "w");
  FILE* fs = fopen((dst + "stacks.jsonl").c_str(), "w");
  if (!fr || !fc || !fs) {
    fprintf(stderr, "xpuperf npu-import: cannot write %s*\n", dst.c_str());
    if (fr) fclose(fr);
    if (fc) fclose(fc);
    if (fs) fclose(fs);
    return 1;
  }
  int64_t linked = 0;
  for (size_t i = 0; i < ops.size(); i++) {
    const NpuOp& o = ops[i];
    auto it = opNameIds.find(o.name);
    int64_t nid = it != opNameIds.end() ? it->second : (opNameIds[o.name] = nameId(o.name));
    int64_t corr = (int64_t)i + 1;
    fprintf(fr, "{\"c\":%ld,\"k\":%d,\"n\":%ld,\"d\":%ld,\"s\":%ld,\"b\":%ld,\"e\":%ld,\"z\":0}\n",
            (long)corr, o.kind, (long)nid, (long)(kNpuDeviceBase + o.chip), (long)o.pe,
            (long)(o.b + rt2cupti), (long)(o.e + rt2cupti));
    if (o.call < 0) continue;
    const NpuCallRec& c = calls[(size_t)o.call];
    if (c.st < 0 || (size_t)c.st >= stackLines.size()) continue;
    auto sit = stackMap.find(c.st);
    if (sit == stackMap.end()) {
      int64_t id = (int64_t)stackMap.size();
      sit = stackMap.emplace(c.st, id).first;
      // re-number the line: the analyzers index stacks by line order
      std::string line = stackLines[(size_t)c.st];
      size_t k = line.find("\"frames\"");
      fprintf(fs, "{\"id\":%ld,%s\n", (long)id,
              k == std::string::npos ? "\"frames\":[]}" : line.substr(k).c_str());
    }
    auto nit = nameMap.find(c.n);
    if (nit == nameMap.end())
      nit = nameMap.emplace(c.n, nameId(c.n >= 0 && (size_t)c.n < names.size()
                                            ? names[(size_t)c.n] : "?")).first;
    fprintf(fc, "%ld %ld %ld %ld\n", (long)corr, (long)sit->second, (long)nit->second,
            (long)(o.subTs + rt2cupti));
    linked++;
  }
  fclose(fr);
  fclose(fc);
  fclose(fs);
  FILE* fn = fopen((dst + "names.jsonl").c_str(), "w");
  if (fn) {
    for (size_t i = 0; i < outNames.size(); i++)
      fprintf(fn, "{\"id\":%zu,\"name\":\"%s\"}\n", i, jsonEscape(outNames[i]).c_str());
    fclose(fn);
  }
  // meta: the source process's identity and clocks, so CPU samples and marks
  // line up, but no GPU counters of its own
  FILE* fm = fopen((dst + "meta.json").c_str(), "w");
  if (fm) {
    fprintf(fm, "{\"pid\":%ld,\"exe\":\"%s\",\"npu\":true,\"source\":\"%s\",\"records\":%zu,"
                "\"stacks\":%zu,\"tasks\":%zu,\"submissions\":%zu,\"traced_tasks\":%zu,"
                "\"projected_tasks\":%zu",
            (long)meta["pid"].asInt(0), jsonEscape(meta["exe"].asStr("")).c_str(),
            trace ? "trace" : "counters", ops.size(), stackMap.size(), tasks, subs,
            trace ? tasks : traced, projected);
    const gj::Array& clk = meta["clk"].items();
    if (clk.size() == 2 && clk[0].items().size() == 2 && clk[1].items().size() == 2)
      fprintf(fm, ",\"clk\":[[%ld,%ld],[%ld,%ld]]", (long)clk[0].items()[0].asInt(),
              (long)clk[0].items()[1].asInt(), (long)clk[1].items()[0].asInt(),
              (long)clk[1].items()[1].asInt());
    if (!graphs.empty()) fprintf(fm, ",\"graphs\":[%s]", graphs.c_str());
    fprintf(fm, "}\n");
    fclose(fm);
  }
  if (trace)
    fprintf(stderr,
            "[xpuperf] npu%s: %zu device ops in %zu tasks, %zu submissions (%s), "
            "%ld ops linked to a launch site%s\n",
            pid.c_str(), ops.size(), tasks, subs,
            fromLaunch ? "runtime Stream::launch" : "outermost hooked calls", (long)linked,
            late ? fmt(" — %zu tasks had no submission of their own", late).c_str() : "");
  else
    fprintf(stderr,
            "[xpuperf] npu%s: %zu tasks from PE counters (%zu PE group%s), %zu submissions, "
            "%ld records linked to a launch site%s%s%s\n",
            pid.c_str(), tasks, groups, groups == 1 ? "" : "s", subs, (long)linked,
            edfNamed ? fmt("; %zu tasks named from the EDF profiler", edfNamed).c_str() : "",
            traced ? fmt("; op detail: %zu tasks traced, %zu projected from them", traced,
                         projected).c_str() : "",
            late ? fmt(" — %zu tasks had no submission of their own", late).c_str() : "");
  return 0;
}

static int cmdNpuImport(const Args& a) {
  std::string indir = resolveInput(a.input);
  int imported = 0, failed = 0;
  std::vector<std::string> pids;
  for (const char* suffix : {".npu_trace.json", ".npu_counters.jsonl"})
    for (const std::string& path : glob_(indir, suffix)) {
      std::string base = basename_(path);
      std::string pid = base.substr(0, base.find('.'));
      if (std::find(pids.begin(), pids.end(), pid) == pids.end()) pids.push_back(pid);
    }
  std::sort(pids.begin(), pids.end());
  for (const std::string& pid : pids) {
    if (npuImportOne(indir, pid) == 0) imported++;
    else failed++;
  }
  if (!imported && !failed)
    fprintf(stderr, "xpuperf npu-import: no NPU data in '%s' "
                    "(the recorded program ran nothing on an NPU)\n", indir.c_str());
  return imported ? 0 : 1;
}
