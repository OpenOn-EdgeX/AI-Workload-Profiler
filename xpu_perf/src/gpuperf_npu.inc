// npu-import: the FuriosaAI RNGD device timeline as gpuperf records.
// Included by gpuperf_cmds.inc.
//
// `gpuperf record --npu` leaves two NPU files per process next to the tracer's
// own: <pid>.npu_calls.jsonl, the Python calls into the RNGD runtime the tracer
// hooked (span + callchain, CLOCK_REALTIME), and <pid>.npu_trace.json, the
// Chrome trace the Furiosa SDK profiler wrote. This joins the two into a
// pseudo-process `npu<pid>` in the same format the tracer writes for CUDA --
// records, names, stacks, corr2stack, meta -- so every analysis command reads
// NPU work exactly like GPU work, with the device leaf labelled [NPU].
//
// Device ops. Every "Furiosa" event is one device op (TuExec, ParallelCopy,
// DMA ...) with its own begin/end converted from device cycles to realtime by
// the SDK. "Task" events carry no duration; the ones with a begin cycle mark
// the start of a task, i.e. one submitted program, and split the ops into
// tasks.
//
// Launch sites. The device events have no link back to the host, so a task is
// matched to its submission in FIFO order: the RNGD stream runs tasks in the
// order they were submitted. Submissions are the runtime's Stream::launch spans
// when the trace has them (ProfileScope.Full), otherwise the outermost hooked
// calls. Each task then takes the callchain of the innermost hooked call that
// contains its submission. With several NPU devices driven at once the order is
// shared across devices, so the match is only right for one device per process.
//
// Clocks. Records are on the tracer's CUPTI clock; meta.json's clk_rt pair maps
// realtime onto it (an NPU-only process still has that pair -- the CUPTI clock
// runs without a GPU).

// record "d" = kNpuDeviceBase (1000) + chip index, see gpuperf_analyze.cpp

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
  int kind;  // 0 compute, 1 copy, 2 memset -- same codes as CUDA records
};

struct NpuCallRec { int64_t b, e, tid, n, st; };

static int npuImportOne(const std::string& indir, const std::string& pid) {
  const std::string src = indir + "/" + pid + ".";
  const std::string dst = indir + "/npu" + pid + ".";
  std::string text;
  gj::Value trace;
  if (!readFile(src + "npu_trace.json", text) || !gj::parse(text, trace)) {
    fprintf(stderr, "gpuperf npu-import: %snpu_trace.json missing or unreadable\n",
            src.c_str());
    return 1;
  }
  const gj::Value& evs = trace.type == gj::Value::OBJ ? trace["traceEvents"] : trace;

  std::vector<NpuOp> ops;
  std::vector<std::pair<int64_t, int64_t>> taskStarts;   // (start, chip)
  std::vector<std::pair<int64_t, int64_t>> launches;     // runtime Stream::launch spans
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
      ops.push_back({b, en, chip, pe, name, kind});
    } else if (cat == "DeviceRuntime2" && ph == "X" && name == "Stream::launch") {
      launches.push_back({jsonNum(a["start_ts"]), jsonNum(a["end_ts"])});
    }
  }
  if (ops.empty()) {
    fprintf(stderr, "gpuperf npu-import: no device ops in %snpu_trace.json "
                    "(the SDK profiler must run with ProfileScope.Full)\n", src.c_str());
    return 1;
  }
  std::stable_sort(ops.begin(), ops.end(),
                   [](const NpuOp& x, const NpuOp& y) { return x.b < y.b; });
  std::sort(taskStarts.begin(), taskStarts.end());
  std::sort(launches.begin(), launches.end());

  std::vector<NpuCallRec> calls;
  forEachJsonLine(src + "npu_calls.jsonl", [&](const gj::Value& v) {
    calls.push_back({v["b"].asInt(), v["e"].asInt(), v["tid"].asInt(), v["n"].asInt(),
                     v["st"].asInt()});
  });
  std::sort(calls.begin(), calls.end(), [](const NpuCallRec& x, const NpuCallRec& y) {
    return x.b != y.b ? x.b < y.b : x.e > y.e;  // outer before inner at the same start
  });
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

  // submissions, in order
  std::vector<int64_t> subs;
  if (!launches.empty()) {
    for (const auto& l : launches) subs.push_back(l.first);
  } else {
    int64_t outerEnd = -1;
    for (const NpuCallRec& c : calls)
      if (c.b >= outerEnd) { subs.push_back(c.b); outerEnd = c.e; }
  }
  // the innermost hooked call containing t, or -1
  auto callAt = [&](int64_t t) -> int64_t {
    int64_t best = -1;
    for (size_t i = 0; i < calls.size() && calls[i].b <= t; i++)
      if (t <= calls[i].e &&
          (best < 0 || calls[i].e - calls[i].b < calls[best].e - calls[best].b))
        best = (int64_t)i;
    return best;
  };

  // task index per op, then FIFO task -> submission
  std::vector<size_t> opTask(ops.size(), 0);
  {
    size_t t = 0;
    for (size_t i = 0; i < ops.size(); i++) {
      while (t + 1 < taskStarts.size() && taskStarts[t + 1].first <= ops[i].b) t++;
      opTask[i] = t;
    }
  }
  size_t nTasks = std::max<size_t>(taskStarts.size(), 1);
  std::vector<int64_t> taskCall(nTasks, -1), taskSubTs(nTasks, -1);
  size_t next = 0, late = 0;
  for (size_t t = 0; t < nTasks; t++) {
    int64_t start = taskStarts.empty() ? ops[0].b : taskStarts[t].first;
    if (next < subs.size() && subs[next] <= start) {
      taskSubTs[t] = subs[next++];
    } else if (next > 0) {  // more tasks than submissions: reuse the last one
      taskSubTs[t] = subs[next - 1];
      late++;
    }
    if (taskSubTs[t] >= 0) taskCall[t] = callAt(taskSubTs[t]);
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
    fprintf(stderr, "gpuperf npu-import: cannot write %s*\n", dst.c_str());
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
    int64_t ci = taskCall[opTask[i]];
    if (ci < 0) continue;
    const NpuCallRec& c = calls[(size_t)ci];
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
            (long)(taskSubTs[opTask[i]] + rt2cupti));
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
    fprintf(fm, "{\"pid\":%ld,\"exe\":\"%s\",\"npu\":true,\"records\":%zu,"
                "\"stacks\":%zu,\"tasks\":%zu,\"submissions\":%zu",
            (long)meta["pid"].asInt(0), jsonEscape(meta["exe"].asStr("")).c_str(),
            ops.size(), stackMap.size(), taskStarts.size(), subs.size());
    const gj::Array& clk = meta["clk"].items();
    if (clk.size() == 2 && clk[0].items().size() == 2 && clk[1].items().size() == 2)
      fprintf(fm, ",\"clk\":[[%ld,%ld],[%ld,%ld]]", (long)clk[0].items()[0].asInt(),
              (long)clk[0].items()[1].asInt(), (long)clk[1].items()[0].asInt(),
              (long)clk[1].items()[1].asInt());
    fprintf(fm, "}\n");
    fclose(fm);
  }
  fprintf(stderr,
          "[gpuperf] npu%s: %zu device ops in %zu tasks, %zu submissions (%s), "
          "%ld ops linked to a launch site%s\n",
          pid.c_str(), ops.size(), taskStarts.size(), subs.size(),
          launches.empty() ? "outermost hooked calls" : "runtime Stream::launch",
          (long)linked,
          late ? fmt(" — %zu tasks had no submission of their own", late).c_str() : "");
  return 0;
}

static int cmdNpuImport(const Args& a) {
  std::string indir = resolveInput(a.input);
  int imported = 0, failed = 0;
  std::vector<std::string> traces = glob_(indir, ".npu_trace.json");
  std::sort(traces.begin(), traces.end());
  for (const std::string& path : traces) {
    std::string base = basename_(path);
    std::string pid = base.substr(0, base.find('.'));
    if (npuImportOne(indir, pid) == 0) imported++;
    else failed++;
  }
  if (!imported && !failed)
    fprintf(stderr, "gpuperf npu-import: no *.npu_trace.json in '%s' "
                    "(record with `gpuperf record --npu -- <cmd>`)\n", indir.c_str());
  return imported ? 0 : 1;
}
