// export: one recording as the `raw_sample` list of the OnEdgeX KETI 2-2 response
// ("연세대 모델 정의 및 메트릭_v6", 샘플링 기반 성능 향상 예측 프로파일링 응답). Field names
// and units are the spec's. Included by xpuperf_cmds.inc after the grid code.
//
// One row per k*P grid instant per thing running then: every on-CPU thread (perf), every
// GPU activity and every NPU task covering the instant (b <= t < e), told apart by `source`.
// Times are epoch ns on the CUPTI clock; CPU samples are mapped onto it with the meta.json
// clock pairs.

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

  fprintf(out, "{\"raw_sample\":[");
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

// import: the reverse of export -- a raw_sample JSON (a KETI 2-2 response, or export's own
// output) back into a recording directory, so report / view / flamegraph / tui read it.
// Each GPU / NPU row becomes a P-long activity at t_ns whose launch stack is the row's
// py_stack (Python frames only: the spec carries no native frames); each CPU row becomes a
// perf sample of one frame. P is the smallest step between instants unless -c is given.

static void writeFile_(const std::string& path, const std::string& text) {
  FILE* f = fopen(path.c_str(), "w");
  if (f) { fwrite(text.data(), 1, text.size(), f); fclose(f); }
}

static int cmdImport(const Args& a) {
  if (a.rest.empty() || a.output.empty()) {
    fprintf(stderr, "usage: xpuperf import SAMPLE.json -o DIR\n");
    return 2;
  }
  std::string text;
  gj::Value doc;
  if (!readFile(a.rest[0], text) || !gj::parse(text, doc)) {
    fprintf(stderr, "xpuperf import: cannot read %s\n", a.rest[0].c_str());
    return 1;
  }
  const gj::Value& rowsV = doc["raw_sample"];
  if (rowsV.type != gj::Value::ARR) {
    fprintf(stderr, "xpuperf import: no raw_sample list in %s\n", a.rest[0].c_str());
    return 1;
  }
  const gj::Array& rows = rowsV.items();

  std::set<int64_t> ts;
  for (const gj::Value& r : rows) ts.insert(r["t_ns"].asInt());
  int64_t period = a.period;
  if (period == 1000000 && ts.size() > 1) {   // default -c: take the grid step
    int64_t step = INT64_MAX, prev = -1;
    for (int64_t t : ts) { if (prev >= 0 && t > prev) step = std::min(step, t - prev); prev = t; }
    if (step != INT64_MAX) period = step;
  }
  int64_t t0 = ts.empty() ? 0 : *ts.begin(), t1 = ts.empty() ? 1 : *ts.rbegin() + period;

  // one pseudo-process per (pid, GPU or NPU), like record + npu-import write them
  struct Group {
    std::vector<std::string> names;
    std::map<std::string, size_t> nameId, stackId;
    std::vector<std::string> stacks, records, corr;
  };
  std::map<std::string, Group> groups;
  std::string cpuSamples;
  auto intern = [](std::map<std::string, size_t>& ids, std::vector<std::string>& tab,
                   const std::string& key, const std::string& line) {
    auto it = ids.find(key);
    if (it != ids.end()) return it->second;
    ids[key] = tab.size();
    tab.push_back(line);
    return tab.size() - 1;
  };
  for (const gj::Value& r : rows) {
    std::string src = r["source"].asStr("");
    int64_t pid = r["pid"].asInt(), t = r["t_ns"].asInt();
    if (src == "cpu") {
      std::string name = r["name"].asStr("?"), sym = name, mod = "?";
      size_t lb = name.rfind(" [");
      if (lb != std::string::npos && name.back() == ']') {
        sym = name.substr(0, lb);
        mod = name.substr(lb + 2, name.size() - lb - 3);
      }
      cpuSamples += fmt("{\"c\":\"python\",\"p\":%ld,\"tid\":%ld,\"t\":%ld,\"f\":[{\"s\":\"%s\",\"m\":\"%s\"}]}\n",
                        (long)pid, (long)r["tid"].asInt(pid), (long)t, jsonEscape(sym).c_str(),
                        jsonEscape(mod).c_str());
      continue;
    }
    bool npu = src == "npu";
    Group& g = groups[(npu ? "npu" : "") + std::to_string(pid)];
    if (g.names.empty()) g.names.push_back("(launch)");   // name 0: the API slot of each stack
    std::string kname = r["name"].asStr("?");
    size_t n = intern(g.nameId, g.names, kname, kname);
    std::string py = r["py_stack"].type == gj::Value::STR ? r["py_stack"].asStr() : "";
    std::string frames;
    size_t p = 0;
    while (p < py.size()) {   // "func (file:line);..." leaf first, as stacks.jsonl is
      size_t q = py.find(';', p);
      if (q == std::string::npos) q = py.size();
      std::string fr = py.substr(p, q - p), sym = fr, loc;
      size_t lp = fr.rfind(" (");
      if (lp != std::string::npos && fr.back() == ')') { sym = fr.substr(0, lp); loc = fr.substr(lp + 2, fr.size() - lp - 3); }
      frames += fmt("%s{\"ip\":\"\",\"mod\":\"\",\"off\":\"\",\"sym\":\"%s\",\"loc\":\"%s\",\"python\":true}",
                    frames.empty() ? "" : ",", jsonEscape(sym).c_str(), jsonEscape(loc).c_str());
      p = q + 1;
    }
    size_t sid = intern(g.stackId, g.stacks, py, "");
    if (g.stacks[sid].empty()) g.stacks[sid] = fmt("{\"id\":%zu,\"frames\":[%s]}", sid, frames.c_str());
    std::string dev = r["device"].asStr("");
    int64_t d = strtoll(dev.c_str() + (dev.size() > 3 ? 3 : dev.size()), nullptr, 10) + (npu ? kNpuDeviceBase : 0);
    size_t c = g.records.size() + 1;
    bool memcpy_ = r["kind"].asStr("") == "memcpy";
    g.records.push_back(fmt("{\"c\":%zu,\"k\":%d,\"n\":%zu,\"d\":%ld,\"s\":%ld,\"b\":%ld,\"e\":%ld,\"z\":%ld}",
                            c, memcpy_ ? 1 : 0, n, (long)d, (long)r["stream"].asInt(0), (long)t,
                            (long)(t + period), (long)r["bytes"].asInt(0)));
    g.corr.push_back(fmt("%zu %zu 0 %ld", c, sid, (long)t));
  }

  ensureParent(a.output + "/x");
  std::string meta = fmt("{\"clk\":[[%ld,%ld],[%ld,%ld]]}\n", (long)t0, (long)t0, (long)t1, (long)t1);
  if (groups.empty()) groups["0"].names.push_back("(launch)");   // CPU-only: load() needs one
  for (auto& kv : groups) {
    const std::string prefix = a.output + "/" + kv.first + ".";
    std::string names, joined;
    for (size_t i = 0; i < kv.second.names.size(); i++)
      names += fmt("{\"id\":%zu,\"name\":\"%s\"}\n", i, jsonEscape(kv.second.names[i]).c_str());
    writeFile_(prefix + "meta.json", meta);
    writeFile_(prefix + "names.jsonl", names);
    joined.clear(); for (auto& s : kv.second.stacks) joined += s + "\n";
    writeFile_(prefix + "stacks.jsonl", joined);
    joined.clear(); for (auto& s : kv.second.records) joined += s + "\n";
    writeFile_(prefix + "records.jsonl", joined);
    joined.clear(); for (auto& s : kv.second.corr) joined += s + "\n";
    writeFile_(prefix + "corr2stack.txt", joined);
  }
  if (!cpuSamples.empty()) {
    writeFile_(a.output + "/cpu_samples.jsonl", cpuSamples);
    writeFile_(a.output + "/cpu_meta.json", fmt("{\"period\": %ld}\n", (long)period));
  }
  writeFile_(a.output + "/record.json", fmt("{\"mode\": \"sample\", \"period\": %ld}\n", (long)period));
  fprintf(stderr, "[xpuperf] %zu raw_sample rows (P = %ld ns) -> %s\n", rows.size(), (long)period,
          a.output.c_str());
  return 0;
}
