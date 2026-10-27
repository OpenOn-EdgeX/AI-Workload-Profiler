// export: one recording as the `sample` object of the OnEdgeX KETI 2-2 response
// ("연세대 모델 정의 및 메트릭_v5", 샘플링 기반 성능 향상 예측 프로파일링 응답). Field names
// and units are the spec's. Included by xpuperf_cmds.inc after the grid code.
//
//   gpu_raw   one row per k*P grid instant per GPU activity covering it (b <= t < e)
//   npu_raw   the NPU counter changes as recorded (<pid>.npu_counters.jsonl)
//   timeline  one row per k*P instant per thing running then: CPU threads (perf),
//             GPU activities, NPU tasks
// Only the chosen device's raw list is present (--device auto|gpu|npu; auto = GPU if
// the recording has GPU activity, else NPU), as the spec asks. Times are epoch ns on the
// CUPTI clock; CPU samples are mapped onto it with the meta.json clock pairs.

static int64_t pidNumber(const std::string& pid) {  // "165033" / "npu165033" -> 165033
  size_t i = 0;
  while (i < pid.size() && !isdigit((unsigned char)pid[i])) i++;
  return strtoll(pid.c_str() + i, nullptr, 10);
}

// Python frames of a record's launch stack, leaf first, "func (file:line)"
static std::string pyStackOf(const Profile& prof, const Record& rec) {
  auto it = prof.corr.find({rec.pid, rec.c});
  if (it == prof.corr.end() || (size_t)it->second.stackId >= prof.stacks.size()) return "";
  std::string out;
  for (const Frame& f : prof.stacks[(size_t)it->second.stackId]) {
    if (!f.python) continue;
    if (!out.empty()) out += ";";
    out += f.loc.empty() ? f.sym : f.sym + " (" + f.loc + ")";
  }
  return out;
}

// NPU partition "pe0-3" from the task name npu-import writes ("pe0-3 task"), else ""
static std::string npuPartition(const std::string& name) {
  if (name.rfind("pe", 0) != 0) return "";
  size_t j = 2;
  while (j < name.size() && (isdigit((unsigned char)name[j]) || name[j] == '-')) j++;
  return j > 2 ? name.substr(0, j) : "";
}

static int cmdExport(const Args& a) {
  std::string indir = resolveInput(a.input);
  // NPU tasks become records through npu-import; do it here if it has not run yet
  bool npuRaw = !glob_(indir, ".npu_counters.jsonl").empty() ||
                !glob_(indir, ".npu_trace.json").empty();
  bool npuImported = false;
  for (const std::string& p : glob_(indir, ".records.jsonl"))
    if (basename_(p).rfind("npu", 0) == 0) npuImported = true;
  if (npuRaw && !npuImported) {
    Args imp = a;
    cmdNpuImport(imp);
  }

  Profile prof = load(a.input);
  int64_t period = a.period;
  std::string text;
  gj::Value rec;
  if (period == 1000000 && readFile(indir + "/record.json", text) && gj::parse(text, rec))
    period = rec["period"].asInt(period);

  bool haveGpu = false, haveNpu = false;
  for (const Record& r : prof.records) (isNpu(r.d) ? haveNpu : haveGpu) = true;
  std::string device = a.device;
  if (device == "auto") device = haveGpu ? "gpu" : "npu";
  if (device != "gpu" && device != "npu") {
    fprintf(stderr, "xpuperf export: --device gpu|npu|auto\n");
    return 2;
  }

  FILE* out = a.output.empty() ? stdout : fopen(a.output.c_str(), "w");
  if (!out) { fprintf(stderr, "xpuperf export: cannot write %s\n", a.output.c_str()); return 1; }

  // grid span over device records and CPU samples
  CpuSeries cpu = cpuSeries(prof, indir, false);
  const std::vector<Record>& recs = prof.records;  // sorted by b
  int64_t lo = INT64_MAX, hi = INT64_MIN, maxdur = 0;
  std::vector<int64_t> starts;
  for (const Record& r : recs) {
    lo = std::min(lo, r.b); hi = std::max(hi, r.e);
    maxdur = std::max(maxdur, r.e - r.b);
    starts.push_back(r.b);
  }
  for (int64_t tid : cpu.tidOrder) {
    const auto& v = cpu.byTid[tid];
    if (v.empty()) continue;
    lo = std::min(lo, v.front().first); hi = std::max(hi, v.back().first);
  }
  int64_t hold = std::max(period, 2 * cpu.period);
  int64_t k0 = lo == INT64_MAX ? 1 : (lo + period - 1) / period, k1 = lo == INT64_MAX ? 0 : hi / period;

  // records covering t, oldest first
  auto covering = [&](int64_t t) {
    std::vector<const Record*> hit;
    long i = (long)(std::upper_bound(starts.begin(), starts.end(), t) - starts.begin()) - 1;
    for (long j = i; j >= 0; j--) {
      const Record& r = recs[(size_t)j];
      if (t - r.b > maxdur) break;
      if (r.b <= t && t < r.e) hit.push_back(&r);
    }
    std::reverse(hit.begin(), hit.end());
    return hit;
  };

  fprintf(out, "{");
  // ------------------------------------------------------------- gpu_raw / npu_raw
  if (device == "gpu") {
    fprintf(out, "\"gpu_raw\":[");
    bool first = true;
    FrameCache cache;
    for (int64_t k = k0; k <= k1; k++) {
      int64_t t = k * period;
      for (const Record* r : covering(t)) {
        if (isNpu(r->d)) continue;
        std::vector<std::string> chain = buildStack(prof, *r, true, true, &cache);
        chain.back() = prof.names[(size_t)r->n];   // leaf without the "[GPU] " tag
        fprintf(out, "%s\n{\"dev\":%ld,\"stream\":%ld,\"pid\":%ld,\"t\":%ld,\"kind\":\"%s\","
                     "\"name\":\"%s\",\"callchain\":[",
                first ? "" : ",", (long)r->d, (long)r->s, (long)pidNumber(r->pid), (long)t,
                r->k == 0 ? "kernel" : "memcpy", jsonEscape(prof.names[(size_t)r->n]).c_str());
        for (size_t i = 0; i < chain.size(); i++)   // leaf first
          fprintf(out, "%s\"%s\"", i ? "," : "", jsonEscape(chain[chain.size() - 1 - i]).c_str());
        fprintf(out, "]}");
        first = false;
      }
    }
    fprintf(out, "],");
  } else {
    fprintf(out, "\"npu_raw\":[");
    bool first = true;
    for (const std::string& path : glob_(indir, ".npu_counters.jsonl")) {
      std::string base = basename_(path);
      int64_t pid = pidNumber(base.substr(0, base.find('.')));
      forEachJsonLine(path, [&](const gj::Value& v) {
        fprintf(out, "%s\n{\"t0\":%ld,\"t\":%ld,\"chip\":%ld,\"pe\":[%ld,%ld],\"pid\":%ld,"
                     "\"cyc\":%ld,\"task\":%ld,\"hz\":%ld}",
                first ? "" : ",", (long)v["t0"].asInt(), (long)v["t"].asInt(),
                (long)v["chip"].asInt(), (long)v["pe"].asInt(), (long)v["pe_end"].asInt(),
                (long)pid, (long)v["cyc"].asInt(), (long)v["task"].asInt(),
                (long)v["hz"].asInt(2000000000));
        first = false;
      });
    }
    fprintf(out, "],");
  }

  // ------------------------------------------------------------- timeline
  fprintf(out, "\"timeline\":[");
  bool first = true;
  std::map<int64_t, size_t> cur;
  for (int64_t tid : cpu.tidOrder) cur[tid] = 0;
  for (int64_t k = k0; k <= k1; k++) {
    int64_t t = k * period;
    for (int64_t tid : cpu.tidOrder) {   // every thread on-CPU at t
      const auto& v = cpu.byTid[tid];
      size_t p = cur[tid];
      while (p + 1 < v.size() && v[p + 1].first <= t) p++;
      cur[tid] = p;
      if (v.empty() || v[p].first > t || t - v[p].first > hold) continue;
      const CpuStackKey& st = cpu.tab[(size_t)v[p].second];
      std::string name = st.empty() ? "?" : st[0].first + " [" + st[0].second + "]";
      fprintf(out, "%s\n{\"t_ns\":%ld,\"source\":\"cpu\",\"device\":\"CPU\",\"partition\":\"\","
                   "\"pid\":%ld,\"tid\":%ld,\"stream\":null,\"kind\":\"cpu\",\"name\":\"%s\","
                   "\"bytes\":null,\"py_stack\":null}",
              first ? "" : ",", (long)t, (long)cpu.pidOf[tid], (long)tid, jsonEscape(name).c_str());
      first = false;
    }
    for (const Record* r : covering(t)) {
      const std::string& name = prof.names[(size_t)r->n];
      std::string py = pyStackOf(prof, *r);
      bool npu = isNpu(r->d);
      std::string part = npu ? npuPartition(name) : a.partition;
      std::string bytes = (!npu && r->k != 0) ? std::to_string((long)r->z) : "null";
      std::string stream = npu ? "null" : std::to_string((long)r->s);
      fprintf(out, "%s\n{\"t_ns\":%ld,\"source\":\"%s\",\"device\":\"%s\",\"partition\":\"%s\","
                   "\"pid\":%ld,\"tid\":null,\"stream\":%s,\"kind\":\"%s\",\"name\":\"%s\","
                   "\"bytes\":%s,\"py_stack\":%s}",
              first ? "" : ",", (long)t, npu ? "npu" : "gpu", devName(r->d).c_str(),
              jsonEscape(part).c_str(), (long)pidNumber(r->pid), stream.c_str(),
              npu ? "npu_op" : (r->k == 0 ? "kernel" : "memcpy"), jsonEscape(name).c_str(),
              bytes.c_str(), py.empty() ? "null" : ("\"" + jsonEscape(py) + "\"").c_str());
      first = false;
    }
  }
  fprintf(out, "]}\n");
  if (out != stdout) fclose(out);
  return 0;
}
