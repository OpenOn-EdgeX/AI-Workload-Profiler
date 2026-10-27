// view: the standalone HTML page and the localhost server behind it.
#include <netinet/in.h>
#include <sys/socket.h>
#include "view_html.inc"

// json.dumps() defaults, matched so the emitted page is byte-identical:
// ", " between items and ": " after a key.
struct JsonOut {
  std::string s;
  void raw(const std::string& t) { s += t; }
  void str(const std::string& t) {
    s += '"';
    for (unsigned char c : t) {
      switch (c) {
        case '"': s += "\\\""; break;
        case '\\': s += "\\\\"; break;
        case '\n': s += "\\n"; break;
        case '\r': s += "\\r"; break;
        case '\t': s += "\\t"; break;
        default:
          if (c < 0x20) s += fmt("\\u%04x", c);
          else s += (char)c;
      }
    }
    s += '"';
  }
  void num(int64_t v) { s += std::to_string(v); }
  void key(const char* k) { str(k); s += ": "; }
  void comma() { s += ", "; }
};

// synchronizing CUDA APIs: a CPU sample taken inside one is attributed to the
// kernel that was on the GPU at that instant (bperf's blocking subclass)
static bool isSyncApi(const std::string& s) {
  static const char* kSync[] = {"cudaDeviceSynchronize", "cudaStreamSynchronize",
                                "cudaEventSynchronize", "cuCtxSynchronize",
                                "cuStreamSynchronize", "cuEventSynchronize"};
  for (const char* k : kSync) if (s.find(k) != std::string::npos) return true;
  for (const char* k : {"cudaMemcpy", "cuMemcpy"}) {
    size_t p = s.find(k);
    while (p != std::string::npos) {
      if (s.compare(p + strlen(k), 5, "Async") != 0) return true;  // not ...Async
      p = s.find(k, p + 1);
    }
  }
  return false;
}

struct ViewFrame { std::string l, m, t; };

struct ViewAgg {
  OrderedAgg<std::pair<int64_t, int64_t>> agg;   // key -> (value ns, count)
  std::vector<std::string> cmds;                 // parallel to agg.vals
  std::vector<std::vector<int64_t>> fids;
  std::vector<std::string> kinds;
};

static int64_t loadCpuSamples(const Profile& prof, const std::string& indir,
                              ViewAgg& va,
                              const std::function<int64_t(const ViewFrame&)>& fid,
                              const std::map<std::string, std::string>& cmdmap) {
  std::string path = indir + "/cpu_samples.jsonl";
  if (!exists(path)) return 0;
  int64_t period = 1000000;
  std::string metaText;
  gj::Value cpuMeta;
  if (readFile(indir + "/cpu_meta.json", metaText) && gj::parse(metaText, cpuMeta))
    period = cpuMeta["period"].asInt(1000000);
  ClockMap cm = clockMap(prof);
  std::vector<int64_t> starts;
  int64_t maxdur = 0;
  for (const Record& r : prof.records) {
    starts.push_back(r.b);
    maxdur = std::max(maxdur, r.e - r.b);
  }
  int64_t total = 0;
  forEachJsonLine(path, [&](const gj::Value& v) {
    const gj::Array& f = v["f"].items();
    std::vector<int64_t> ids;
    for (auto it = f.rbegin(); it != f.rend(); ++it) {  // perf is leaf-first
      const std::string& mod = (*it)["m"].asStr();
      std::string base = basename_(mod);
      ids.push_back(fid({(*it)["s"].asStr(), base.empty() ? "?" : base,
                         mod.rfind("[kernel", 0) == 0 ? "k" : "."}));
    }
    bool sync = false;
    for (const gj::Value& fr : f) if (isSyncApi(fr["s"].asStr())) { sync = true; break; }
    if (cm.ok && !prof.records.empty() && sync) {
      int64_t t = cm(v["t"].asInt());
      long i = (long)(std::upper_bound(starts.begin(), starts.end(), t) -
                      starts.begin()) - 1;
      for (long j = i; j >= 0; j--) {
        const Record& r = prof.records[(size_t)j];
        if (r.b <= t && t < r.e) {
          ids.push_back(fid({(isNpu(r.d) ? "[NPU-wait] " : "[GPU-wait] ") +
                                 prof.names[(size_t)r.n],
                             devName(r.d), devTag(r.d, "w")}));
          break;
        }
        if (t - r.b > maxdur) break;
      }
    }
    // normalize the command by pid so perf's comm merges with the exe name
    std::string pidStr = std::to_string(v["p"].asInt());
    auto cit = cmdmap.find(pidStr);
    std::string cmd = cit != cmdmap.end() ? cit->second : v["c"].asStr();
    std::string key = cmd;
    key += '\x01';
    for (int64_t id : ids) { key += std::to_string(id); key += ','; }
    key += "\x01c";
    size_t before = va.agg.vals.size();
    auto& slot = va.agg[key];
    if (va.agg.vals.size() != before) {
      va.cmds.push_back(cmd);
      va.fids.push_back(ids);
      va.kinds.push_back("c");
    }
    slot.first += period;
    slot.second += 1;
    total += period;
  });
  return total;
}

static int cmdView(const Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  std::string indir = resolveInput(a.input);
  std::map<std::string, std::string> cmdmap;
  for (const gj::Value& m : prof.metas) {
    std::string base = basename_(m["exe"].asStr());
    cmdmap[std::to_string(m["pid"].asInt())] = base.empty() ? "?" : base;
  }
  std::map<std::string, int64_t> frameIds;
  std::vector<ViewFrame> framesTbl;
  auto fid = [&](const ViewFrame& f) -> int64_t {
    std::string key = f.l + '\x01' + f.m + '\x01' + f.t;
    auto it = frameIds.find(key);
    if (it != frameIds.end()) return it->second;
    int64_t id = (int64_t)framesTbl.size();
    frameIds[key] = id;
    framesTbl.push_back(f);
    return id;
  };

  ViewAgg va;
  FrameCache fcache;
  for (const Record& r : prof.records) {
    int64_t dur = r.e - r.b;
    if (dur <= 0) continue;
    std::vector<int64_t> ids;
    for (const OutFrame& f : buildFrames(prof, r, true, !a.noLines, &fcache))
      ids.push_back(fid({f.l, f.m, f.t}));
    // npu-import's npu<pid> is process <pid>
    auto cit = cmdmap.find(r.pid.rfind("npu", 0) == 0 ? r.pid.substr(3) : r.pid);
    std::string cmd = cit != cmdmap.end() ? cit->second : "?";
    std::string key = cmd;
    key += '\x01';
    for (int64_t id : ids) { key += std::to_string(id); key += ','; }
    key += "\x01g";
    size_t before = va.agg.vals.size();
    auto& slot = va.agg[key];
    if (va.agg.vals.size() != before) {
      va.cmds.push_back(cmd);
      va.fids.push_back(ids);
      va.kinds.push_back("g");
    }
    slot.first += dur;
    slot.second += 1;
  }
  if (a.idle)
    for (const auto& kv : deviceWindows(prof)) {
      int64_t gap = kv.second.wall - kv.second.busy;
      if (gap <= 0) continue;
      std::vector<int64_t> ids{fid({"[" + devTitle(kv.first) + " idle]",
                                    devName(kv.first), devTag(kv.first, "idle")})};
      std::string key = "-";
      key += '\x01';
      key += std::to_string(ids[0]) + ",";
      key += "\x01g";
      size_t before = va.agg.vals.size();
      auto& slot = va.agg[key];
      if (va.agg.vals.size() != before) {
        va.cmds.push_back("-");
        va.fids.push_back(ids);
        va.kinds.push_back("g");
      }
      slot.first += gap;
    }
  if (va.agg.vals.empty()) {
    fprintf(stderr, "gpuperf: no GPU activity recorded\n");
    return 1;
  }
  int64_t cpuTotal = loadCpuSamples(prof, indir, va, fid, cmdmap);

  int64_t totalNs = 0;
  for (size_t i = 0; i < va.agg.vals.size(); i++)
    if (va.kinds[i] == "g") totalNs += va.agg.vals[i].second.first;

  JsonOut j;
  j.raw("{");
  j.key("frames");
  j.raw("[");
  for (size_t i = 0; i < framesTbl.size(); i++) {
    if (i) j.comma();
    j.raw("{"); j.key("l"); j.str(framesTbl[i].l); j.comma();
    j.key("m"); j.str(framesTbl[i].m); j.comma();
    j.key("t"); j.str(framesTbl[i].t); j.raw("}");
  }
  j.raw("], ");
  j.key("samples");
  j.raw("[");
  for (size_t i = 0; i < va.agg.vals.size(); i++) {
    if (i) j.comma();
    j.raw("{"); j.key("cmd"); j.str(va.cmds[i]); j.comma();
    j.key("f"); j.raw("[");
    for (size_t k = 0; k < va.fids[i].size(); k++) {
      if (k) j.comma();
      j.num(va.fids[i][k]);
    }
    j.raw("], ");
    j.key("v"); j.num(va.agg.vals[i].second.first); j.comma();
    j.key("n"); j.num(va.agg.vals[i].second.second); j.comma();
    j.key("e"); j.str(va.kinds[i]); j.raw("}");
  }
  j.raw("], ");
  j.key("total"); j.num(totalNs); j.comma();
  j.key("totalCpu"); j.num(cpuTotal); j.comma();
  j.key("records"); j.num((int64_t)prof.records.size()); j.comma();
  j.key("stacks"); j.num((int64_t)prof.stacks.size()); j.comma();
  j.key("period"); j.num(a.period); j.comma();
  j.key("gpus"); j.raw("[");
  bool first = true;
  for (const auto& kv : deviceWindows(prof)) {
    if (!first) j.comma();
    first = false;
    j.raw("{"); j.key("dev"); j.num(kv.first); j.comma();
    j.key("wall"); j.num(kv.second.wall); j.comma();
    j.key("busy"); j.num(kv.second.busy); j.raw("}");
  }
  j.raw("], ");
  char abs[4096];
  j.key("input");
  j.str(realpath(indir.c_str(), abs) ? std::string(abs) : indir);
  j.raw("}");

  // escape "</" so a kernel name like foo<bar/baz> cannot end the script tag
  std::string payload;
  for (size_t i = 0; i < j.s.size(); i++) {
    if (j.s[i] == '<' && i + 1 < j.s.size() && j.s[i + 1] == '/') { payload += "<\\/"; i++; }
    else payload += j.s[i];
  }
  std::string html = kViewHtml;
  size_t at = html.find("/*DATA*/null");
  if (at != std::string::npos) html.replace(at, strlen("/*DATA*/null"), payload);

  if (!a.output.empty()) {
    ensureParent(a.output);
    FILE* f = fopen(a.output.c_str(), "w");
    if (!f) { perror("gpuperf"); return 1; }
    fwrite(html.data(), 1, html.size(), f);
    fclose(f);
    fprintf(stderr, "[gpuperf] view -> %s\n", a.output.c_str());
    return 0;
  }

  int srv = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons((uint16_t)a.port);
  if (bind(srv, (sockaddr*)&addr, sizeof addr) != 0) {
    addr.sin_port = 0;  // port taken: let the kernel pick, like the Python one
    if (bind(srv, (sockaddr*)&addr, sizeof addr) != 0) { perror("gpuperf"); return 1; }
  }
  socklen_t alen = sizeof addr;
  getsockname(srv, (sockaddr*)&addr, &alen);
  listen(srv, 16);
  fprintf(stderr, "[gpuperf] serving %s at http://localhost:%d/  (Ctrl-C to stop)\n",
          a.input.c_str(), ntohs(addr.sin_port));
  std::string head = fmt("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                         "Content-Length: %zu\r\nConnection: close\r\n\r\n", html.size());
  while (true) {
    int c = accept(srv, nullptr, nullptr);
    if (c < 0) break;
    char buf[8192];
    ssize_t got = read(c, buf, sizeof buf);  // request line; the page is
    (void)got;                              // the only resource served
    std::string resp = head + html;
    size_t off = 0;
    while (off < resp.size()) {
      ssize_t w = write(c, resp.data() + off, resp.size() - off);
      if (w <= 0) break;
      off += (size_t)w;
    }
    close(c);
  }
  return 0;
}
