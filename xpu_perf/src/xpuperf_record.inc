// record: run a program under the tracer. Included by xpuperf_cmds.inc.

static std::string which_(const std::string& name) {
  if (name.find('/') != std::string::npos) return exists(name) ? name : "";
  const char* pathEnv = getenv("PATH");
  if (!pathEnv) return "";
  std::string p = pathEnv;
  size_t i = 0;
  while (i <= p.size()) {
    size_t j = p.find(':', i);
    if (j == std::string::npos) j = p.size();
    std::string cand = p.substr(i, j - i) + "/" + name;
    if (access(cand.c_str(), X_OK) == 0) return cand;
    i = j + 1;
  }
  return "";
}

static int runCommand(const std::vector<std::string>& argv) {
  std::vector<char*> cargv;
  for (const std::string& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
  cargv.push_back(nullptr);
  pid_t pid = fork();
  if (pid < 0) return 127;
  if (pid == 0) {
    execvp(cargv[0], cargv.data());
    fprintf(stderr, "xpuperf: failed to run %s: %s\n", cargv[0], strerror(errno));
    _exit(127);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

static std::string jsonEscape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) o += fmt("\\u%04x", c);
        else o += (char)c;
    }
  }
  return o;
}

// perf script -> cpu_samples.jsonl ({t,p,tid,c,f:[{s,m}...] leaf-first})
static long convertPerfData(const std::string& perfData, const std::string& outdir) {
  std::string cmd = "perf script -i '" + perfData +
                    "' --ns -F comm,pid,tid,time,ip,sym,dso 2>/dev/null";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) {
    fprintf(stderr, "[xpuperf] perf script failed\n");
    return 0;
  }
  FILE* out = fopen((outdir + "/cpu_samples.jsonl").c_str(), "w");
  if (!out) { pclose(p); return 0; }
  long nsamples = 0;
  std::string comm;
  long long pid = 0, tid = 0, ts = 0;
  std::vector<std::pair<std::string, std::string>> frames;  // sym, dso
  bool have = false;
  auto flush = [&] {
    if (!have || frames.empty()) { have = false; frames.clear(); return; }
    fprintf(out, "{\"c\": \"%s\", \"p\": %lld, \"tid\": %lld, \"t\": %lld, \"f\": [",
            jsonEscape(comm).c_str(), pid, tid, ts);
    for (size_t i = 0; i < frames.size(); i++)
      fprintf(out, "%s{\"s\": \"%s\", \"m\": \"%s\"}", i ? ", " : "",
              jsonEscape(frames[i].first).c_str(), jsonEscape(frames[i].second).c_str());
    fprintf(out, "]}\n");
    nsamples++;
    have = false;
    frames.clear();
  };
  char* line = nullptr;
  size_t cap = 0;
  ssize_t len;
  while ((len = getline(&line, &cap, p)) >= 0) {
    while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
    if (line[0] && !isspace((unsigned char)line[0])) {
      // header: "<comm> <pid>/<tid> <sec>.<nsec>:"
      flush();
      char c[512];
      long long p1, t1, sec, nsec;
      if (sscanf(line, "%511s %lld/%lld %lld.%lld:", c, &p1, &t1, &sec, &nsec) == 5) {
        comm = c; pid = p1; tid = t1; ts = sec * 1000000000LL + nsec;
        have = true;
      }
      continue;
    }
    if (!have) continue;
    if (len == 0) { flush(); continue; }
    // frame: "<spaces><hex ip> <sym>[ (<dso>)]"
    const char* q = line;
    while (*q && isspace((unsigned char)*q)) q++;
    const char* ipStart = q;
    while (isxdigit((unsigned char)*q)) q++;
    if (q == ipStart || !isspace((unsigned char)*q)) continue;
    std::string ip(ipStart, q - ipStart);
    while (*q && isspace((unsigned char)*q)) q++;
    std::string rest(q);
    std::string sym = rest, dso = "?";
    if (!rest.empty() && rest.back() == ')') {
      // the Python regex is lazy on the symbol, so the earliest " (" that still
      // ends the line with ")" is the split point
      size_t k = rest.find(" (");
      if (k != std::string::npos) {
        sym = rest.substr(0, k);
        dso = rest.substr(k + 2, rest.size() - k - 3);
      }
    }
    while (!sym.empty() && isspace((unsigned char)sym.back())) sym.pop_back();
    if (sym == "[unknown]" || sym.empty()) {
      std::string stripped = ip;
      size_t nz = stripped.find_first_not_of('0');
      stripped = nz == std::string::npos ? "" : stripped.substr(nz);
      sym = stripped.empty() ? "[unknown]" : basename_(dso) + "+0x" + stripped;
    }
    frames.push_back({sym, dso});
  }
  free(line);
  flush();
  fclose(out);
  pclose(p);
  return nsamples;
}

static int cmdNpuImport(const Args& a);

static int cmdRecord(Args& a, const std::vector<std::string>& cmdline) {
  std::string preloadLib = gRepo + "/lib/libxpuperf.so";
  if (!exists(preloadLib)) {
    fprintf(stderr, "xpuperf: %s not found — run `make` in %s first\n",
            preloadLib.c_str(), gRepo.c_str());
    return 1;
  }
  if (cmdline.empty()) {
    fprintf(stderr, "xpuperf record: missing command "
                    "(xpuperf record -- <cmd> [args...])\n");
    return 2;
  }
  // --mode: one switch for every device at one period (-c). Both modes keep
  // every device-side record -- GPU kernels from CUPTI, NPU tasks from the PE
  // counters -- because the hardware stamps those almost for free; the mode
  // decides how often the expensive host side runs: the callchain unwind and
  // the SDK's per-op trace. The CPU is sampled by perf in both, there being no
  // cheap way to trace every function it runs. sample is the default.
  if (a.mode.empty()) a.mode = "sample";
  {
    if (a.mode != "sample" && a.mode != "trace") {
      fprintf(stderr, "xpuperf record: --mode is sample or trace, not %s\n",
              a.mode.c_str());
      return 2;
    }
    if (a.period <= 0) {
      fprintf(stderr, "xpuperf record: -c must be a positive number of ns\n");
      return 2;
    }
    if (!which_("perf").empty()) {
      a.withPerf = true;
      a.perfPeriod = a.period;
    } else if (!a.withPerf) {
      fprintf(stderr, "[xpuperf] perf not in PATH: recording without CPU samples\n");
    }
    if (a.mode == "trace") a.npuTrace = true;
  }
  // --gpu-duty ON:PERIOD: kernel activity on ON ms of every PERIOD ms, toggled
  // on the CUDA thread (XPUPERF_SAMPLE's "cb:" form). Long windows are what pay:
  // every enable/disable costs, so 1:10 saved little on HF generate and 20:200
  // halved sample mode's overhead.
  if (!a.gpuDuty.empty()) {
    double on = 0, per = 0;
    if (sscanf(a.gpuDuty.c_str(), "%lf:%lf", &on, &per) != 2 || on <= 0 || per <= on) {
      fprintf(stderr, "xpuperf record: --gpu-duty wants ON:PERIOD in ms with ON < PERIOD\n");
      return 2;
    }
  }
  char abs[4096];
  std::string outdir = realpath(a.output.c_str(), abs)
                           ? std::string(abs)
                           : (a.output[0] == '/' ? a.output
                                                 : std::string(getcwd(abs, sizeof abs)) +
                                                       "/" + a.output);
  ensureParent(outdir);
  if (exists(outdir)) {
    std::string old = outdir + ".old";
    if (exists(old)) { int rc = system(("rm -rf '" + old + "'").c_str()); (void)rc; }
    rename(outdir.c_str(), old.c_str());
  }
  std::string preload = preloadLib;
  if (const char* e = getenv("LD_PRELOAD")) if (*e) preload += std::string(":") + e;

  std::string pyJson = outdir + "/py_samples.json";
  std::vector<std::string> inner{"env", "LD_PRELOAD=" + preload,
                                 "XPUPERF_OUT=" + outdir};
  {
    // Always on: whatever the program runs on an NPU is recorded, and a program
    // that opens none costs nothing (the poller finds no PE group in
    // /proc/self/fd, the Python hooks wait for modules never imported).
    // the tracer polls the PE groups' hardware counters (XPUPERF_NPU), and
    // python/npu_site/sitecustomize.py installs the NPU host-call hook --
    // plus, for --npu-trace only, the Furiosa SDK profiler
    std::string site = gRepo + "/python/npu_site";
    const char* pp = getenv("PYTHONPATH");
    inner.push_back("PYTHONPATH=" + site + (pp && *pp ? std::string(":") + pp : ""));
    inner.push_back("XPUPERF_NPU=1");
    inner.push_back(std::string("XPUPERF_NPU_SCOPE=") + (a.npuTrace ? "full" : "off"));
    inner.push_back("XPUPERF_NPU_PERIOD_US=" + std::to_string(a.npuPeriodUs));
    inner.push_back("XPUPERF_NPU_DETAIL=" + std::to_string(a.npuDetail));
  }
  if (!a.gpuDuty.empty()) inner.push_back("XPUPERF_SAMPLE=cb:" + a.gpuDuty);
  if (a.mode == "sample") {
    // launch callbacks are on once per period, and a thread's callchain is
    // unwound at most once per period, as perf takes one stack per tick
    const std::string us = std::to_string(std::max<int64_t>(1, a.period / 1000));
    inner.push_back("XPUPERF_CB_TICK_US=" + us);
    inner.push_back("XPUPERF_STACK_PERIOD_US=" + us);
  } else if (a.mode == "trace") {
    inner.push_back("XPUPERF_MAX_OVERHEAD=0");  // no 1-in-N governor
    inner.push_back("XPUPERF_SITE_CACHE=0");    // unwind every launch afresh
  }
  inner.insert(inner.end(), cmdline.begin(), cmdline.end());

  if (a.withPy) {
    // py-spy is usually installed into the same env as the interpreter being
    // traced, which is rarely the one on PATH.
    std::vector<std::string> cands{which_("py-spy")};
    std::string exe = which_(cmdline[0]);
    if (exe.empty()) exe = cmdline[0];
    if (realpath(exe.c_str(), abs)) cands.push_back(dirname_(abs) + "/py-spy");
    std::string pyspy;
    for (const std::string& c : cands)
      if (!c.empty() && exists(c)) { pyspy = c; break; }
    if (pyspy.empty()) {
      fprintf(stderr, "xpuperf: --with-py needs py-spy on PATH or beside the "
                      "traced interpreter (pip install py-spy)\n");
      return 1;
    }
    mkdir(outdir.c_str(), 0777);
    std::vector<std::string> wrap{pyspy, "record", "-r", std::to_string(a.pyRate),
                                  "--nonblocking", "-i", "-f", "chrometrace",
                                  "-o", pyJson, "--"};
    wrap.insert(wrap.end(), inner.begin(), inner.end());
    inner = wrap;
  }

  int ret;
  if (a.withPerf) {
    if (which_("perf").empty()) {
      fprintf(stderr, "xpuperf: --with-perf needs `perf` in PATH\n");
      return 1;
    }
    std::string perfData = outdir + ".perf.data";
    std::vector<std::string> cmd{"perf", "record", "-q", "-k", "CLOCK_MONOTONIC_RAW",
                                 "-e", "task-clock", "-c", std::to_string(a.perfPeriod),
                                 "--call-graph", a.callGraph, "-o", perfData, "--"};
    cmd.insert(cmd.end(), inner.begin(), inner.end());
    ret = runCommand(cmd);
    if (exists(outdir) && exists(perfData)) {
      long n = convertPerfData(perfData, outdir);
      FILE* f = fopen((outdir + "/cpu_meta.json").c_str(), "w");
      if (f) {
        fprintf(f, "{\"period\": %ld, \"event\": \"task-clock\", "
                   "\"callgraph\": \"%s\", \"samples\": %ld}",
                (long)a.perfPeriod, a.callGraph.c_str(), n);
        fclose(f);
      }
      rename(perfData.c_str(), (outdir + "/perf.data").c_str());
      fprintf(stderr, "[xpuperf] %ld CPU samples (perf, %ld ns/sample)\n", n,
              (long)a.perfPeriod);
    } else if (exists(perfData)) {
      unlink(perfData.c_str());
    }
  } else {
    ret = runCommand(inner);
  }

  // CPython's perf trampoline writes /tmp/perf-<pid>.map and never cleans it up
  std::vector<std::string> metas = glob_(outdir, ".meta.json");
  if (!metas.empty()) {
    std::sort(metas.begin(), metas.end());
    std::string text;
    gj::Value meta;
    if (readFile(metas[0], text) && gj::parse(text, meta)) {
      int64_t traced = meta["pid"].asInt(0);
      std::string src = fmt("/tmp/perf-%ld.map", (long)traced);
      if (traced && exists(src)) {
        std::string body;
        if (readFile(src, body)) {
          FILE* f = fopen((outdir + "/perf.map").c_str(), "w");
          if (f) { fwrite(body.data(), 1, body.size(), f); fclose(f); }
          fprintf(stderr, "[xpuperf] copied %s (CPython perf trampoline symbols)\n",
                  src.c_str());
        }
      }
    }
  }
  if (!a.mode.empty() && exists(outdir)) {
    FILE* f = fopen((outdir + "/record.json").c_str(), "w");
    if (f) {
      fprintf(f, "{\"mode\": \"%s\", \"period\": %ld}", a.mode.c_str(), (long)a.period);
      fclose(f);
    }
  }
  if (exists(outdir) && (!glob_(outdir, ".npu_counters.jsonl").empty() ||
                         !glob_(outdir, ".npu_trace.json").empty())) {
    Args imp;
    imp.input = outdir;
    cmdNpuImport(imp);
  }
  if (a.withPy && exists(pyJson))
    fprintf(stderr, "[xpuperf] python stacks in %s (%ld Hz, py-spy)\n",
            pyJson.c_str(), (long)a.pyRate);
  if (exists(outdir))
    fprintf(stderr, "\n[xpuperf] data in %s — try: xpuperf view -i %s\n",
            outdir.c_str(), a.output.c_str());
  else
    fprintf(stderr, "\n[xpuperf] no data written (program did no CUDA/NPU work or "
                    "crashed before exit handlers ran)\n");
  return ret;
}
