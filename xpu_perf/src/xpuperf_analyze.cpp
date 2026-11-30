// xpuperf analyzer — the reading half of the profiler, in C++.
//
// Reads what libxpuperf.so wrote (records, launch stacks, names, marks) and
// projects the GPU timeline into perf-style samples. This replaces the Python
// implementation so the tool ships as one executable plus one shared library,
// with no interpreter on the analysis path.
//
// Output is kept byte-identical to the Python version: the two are diffed
// against the same traces, so any divergence is a bug in this file.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <poll.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "json.hpp"

// ------------------------------------------------------------------ utilities

static std::string gRepo;  // <repo>, from the executable's real path

static std::string fmt(const char* f, ...) {
  va_list ap;
  va_start(ap, f);
  char buf[8192];
  int n = vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  if (n < (int)sizeof buf) return std::string(buf, n < 0 ? 0 : n);
  std::string big((size_t)n + 1, '\0');
  va_start(ap, f);
  vsnprintf(&big[0], big.size(), f, ap);
  va_end(ap);
  big.resize(n);
  return big;
}

static bool exists(const std::string& p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static bool isDir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
static std::string basename_(const std::string& p) {
  size_t s = p.rfind('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}
static std::string dirname_(const std::string& p) {
  size_t s = p.rfind('/');
  return s == std::string::npos ? std::string(".") : p.substr(0, s);
}
static bool readFile(const std::string& path, std::string& out) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  out.resize(n > 0 ? n : 0);
  if (n > 0 && fread(&out[0], 1, n, f) != (size_t)n) { fclose(f); return false; }
  fclose(f);
  return true;
}
static std::vector<std::string> glob_(const std::string& dir, const std::string& suffix);

// each line of a .jsonl is one object; a torn last line is skipped, because the
// tracer appends while the program runs and may be cut mid-write
static void forEachJsonLine(const std::string& path,
                            const std::function<void(const gj::Value&)>& fn) {
  std::string text;
  if (!readFile(path, text)) return;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find('\n', i);
    if (j == std::string::npos) j = text.size();
    if (j > i) {
      gj::Parser p(text.data() + i, text.data() + j);
      gj::Value v;
      if (p.parse(v)) fn(v);
    }
    i = j + 1;
  }
}

// ------------------------------------------------------------------ profile

struct Frame {
  std::string ip, mod, off, sym, loc;
  bool python = false;
};

struct Record {
  int64_t c = 0, k = 0, n = 0, d = 0, s = 0, b = 0, e = 0, z = 0;
  std::string pid;
};

struct CorrEntry { int64_t stackId = -1, apiId = -1, ts = -1; };

// NPU records (xpuperf npu-import) share the CUDA record format; their device
// ids start here, so one device id names one GPU or one NPU chip
static const int64_t kNpuDeviceBase = 1000;
static bool isNpu(int64_t d) { return d >= kNpuDeviceBase; }
static std::string devName(int64_t d) {  // "GPU0" / "NPU0"
  return isNpu(d) ? "NPU" + std::to_string(d - kNpuDeviceBase) : "GPU" + std::to_string(d);
}
static std::string devTitle(int64_t d) {  // "GPU 0" / "NPU 0"
  return isNpu(d) ? fmt("NPU %ld", (long)(d - kNpuDeviceBase)) : fmt("GPU %ld", (long)d);
}
static std::string devTag(int64_t d, const char* what) {  // "G-k" / "N-k"
  return std::string(isNpu(d) ? "N-" : "G-") + what;
}

struct Profile {
  std::vector<Record> records;
  std::vector<std::vector<Frame>> stacks;
  std::vector<std::string> names;
  std::map<std::pair<std::string, int64_t>, CorrEntry> corr;
  std::vector<gj::Value> metas;
  std::vector<std::tuple<int64_t, std::string, std::string>> marks;  // ts, name, pid
};

static const char* kSkipModules[] = {"libxpuperf", "libcupti", "libcuda.so",
                                     "libcudart", "libnvperf"};

static std::string resolveInput(const std::string& indir) {
  if (isDir(indir)) return indir;
  std::string cand = gRepo + "/outputs/serving/" + indir;
  return isDir(cand) ? cand : indir;
}

static void loadPerfMap(const std::string& path, Profile& prof, size_t from);

static Profile load(const std::string& indirRaw) {
  std::string indir = resolveInput(indirRaw);
  Profile prof;
  std::vector<std::string> metas = glob_(indir, ".meta.json");
  std::sort(metas.begin(), metas.end());
  if (metas.empty()) {
    fprintf(stderr, "xpuperf: no *.meta.json in '%s' — did the traced program run "
                    "any CUDA work? (run `xpuperf record -- <cmd>` first)\n",
            indir.c_str());
    exit(1);
  }
  for (const std::string& metapath : metas) {
    std::string base = basename_(metapath);
    std::string pid = base.substr(0, base.find('.'));
    std::string prefix = indir + "/" + pid + ".";
    bool complete = true;
    for (const char* s : {"names.jsonl", "stacks.jsonl", "corr2stack.txt",
                          "records.jsonl"})
      if (!exists(prefix + s)) complete = false;
    if (!complete) {
      fprintf(stderr, "xpuperf: skipping incomplete data for pid %s\n", pid.c_str());
      continue;
    }
    std::string metaText;
    gj::Value meta;
    if (readFile(metapath, metaText) && gj::parse(metaText, meta))
      prof.metas.push_back(meta);

    size_t nameOff = prof.names.size();
    forEachJsonLine(prefix + "names.jsonl", [&](const gj::Value& v) {
      prof.names.push_back(v["name"].asStr(""));
    });

    size_t stackOff = prof.stacks.size();
    forEachJsonLine(prefix + "stacks.jsonl", [&](const gj::Value& v) {
      std::vector<Frame> frames;
      for (const gj::Value& f : v["frames"].items()) {
        Frame fr;
        fr.ip = f["ip"].asStr("");
        fr.mod = f["mod"].asStr("");
        fr.off = f["off"].asStr("");
        fr.sym = f["sym"].asStr("");
        fr.loc = f["loc"].asStr("");
        fr.python = f["python"].type == gj::Value::BOOL && f["python"].b;
        frames.push_back(std::move(fr));
      }
      prof.stacks.push_back(std::move(frames));
    });

    if (exists(indir + "/perf.map")) loadPerfMap(indir + "/perf.map", prof, stackOff);

    {
      std::string text;
      if (readFile(prefix + "corr2stack.txt", text)) {
        size_t i = 0;
        while (i < text.size()) {
          size_t j = text.find('\n', i);
          if (j == std::string::npos) j = text.size();
          // strtoll within the line: glibc sscanf strlen()s the whole remaining buffer
          // on every call, which made this loop quadratic (minutes on a 19 MB file)
          long long v[4] = {0, 0, 0, -1};
          int got = 0;
          const char* p = text.c_str() + i;
          const char* end = text.c_str() + j;
          while (got < 4 && p < end) {
            char* q;
            long long x = strtoll(p, &q, 10);
            if (q == p || q > end) break;
            v[got++] = x;
            p = q;
          }
          long long c = v[0], s = v[1], a = v[2], ts = v[3];
          if (got >= 3)
            prof.corr[{pid, c}] = {(int64_t)s + (int64_t)stackOff,
                                   (int64_t)a + (int64_t)nameOff,
                                   got > 3 ? (int64_t)ts : -1};
          i = j + 1;
        }
      }
    }

    const size_t recStart = prof.records.size();
    forEachJsonLine(prefix + "records.jsonl", [&](const gj::Value& v) {
      Record r;
      r.c = v["c"].asInt(); r.k = v["k"].asInt();
      r.n = v["n"].asInt() + (int64_t)nameOff;
      r.d = v["d"].asInt(); r.s = v["s"].asInt();
      r.b = v["b"].asInt(); r.e = v["e"].asInt(); r.z = v["z"].asInt();
      r.pid = pid;
      prof.records.push_back(std::move(r));
    });

    if (exists(prefix + "marks.jsonl"))
      forEachJsonLine(prefix + "marks.jsonl", [&](const gj::Value& v) {
        prof.marks.emplace_back(v["t"].asInt(), v["m"].asStr(""), pid);
      });

    // A sample-mode trace (cb_tick_us) had its launch callbacks on once per
    // tick, so a kernel launched between ticks has no corr2stack entry. It is
    // charged to the launch of the same kernel sampled last before it (else
    // first after it, else to any launch sampled before it), as perf charges
    // a tick's time to the stack it caught. A kernel's launch sites are few --
    // the launch-site cache keys on the kernel too -- while the launch sampled
    // just before it is, at ~100 launches a tick, as often a different op.
    // Its launch time is unknown.
    if (meta["cb_tick_us"].asInt(0) > 0) {
      using Hit = std::pair<int64_t, CorrEntry>;  // (corr, entry), ascending corr
      std::vector<Hit> any;
      std::map<int64_t, std::vector<Hit>> byName;
      for (size_t i = recStart; i < prof.records.size(); i++) {
        const Record& r = prof.records[i];
        auto it = prof.corr.find({pid, r.c});
        if (it != prof.corr.end()) byName[r.n].push_back({r.c, it->second});
      }
      for (auto it = prof.corr.lower_bound({pid, INT64_MIN});
           it != prof.corr.end() && it->first.first == pid; ++it)
        any.push_back({it->first.second, it->second});
      for (auto& kv : byName) std::sort(kv.second.begin(), kv.second.end(),
                                        [](const Hit& x, const Hit& y) { return x.first < y.first; });
      auto after = [](const std::vector<Hit>& v, int64_t c) {
        return std::upper_bound(v.begin(), v.end(), c,
                                [](int64_t x, const Hit& e) { return x < e.first; });
      };
      std::vector<std::pair<int64_t, CorrEntry>> carried;
      for (size_t i = recStart; i < prof.records.size(); i++) {
        const Record& r = prof.records[i];
        if (prof.corr.count({pid, r.c})) continue;
        const CorrEntry* e = nullptr;
        auto bn = byName.find(r.n);
        if (bn != byName.end()) {
          auto ub = after(bn->second, r.c);
          e = ub != bn->second.begin() ? &std::prev(ub)->second : &ub->second;
        } else {
          auto ub = after(any, r.c);
          if (ub != any.begin()) e = &std::prev(ub)->second;
        }
        if (!e) continue;
        CorrEntry c = *e;
        c.ts = -1;
        carried.push_back({r.c, c});
      }
      for (const auto& kv : carried) prof.corr[{pid, kv.first}] = kv.second;
    }
  }
  std::stable_sort(prof.records.begin(), prof.records.end(),
                   [](const Record& a, const Record& b) { return a.b < b.b; });
  std::sort(prof.marks.begin(), prof.marks.end());
  return prof;
}

// --------------------------------------------------------------- perf JIT map

static void loadPerfMap(const std::string& path, Profile& prof, size_t from) {
  struct R { uint64_t lo, hi; std::string name, loc; };
  std::vector<R> ranges;
  std::string text;
  if (!readFile(path, text)) return;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find('\n', i);
    if (j == std::string::npos) j = text.size();
    std::string line = text.substr(i, j - i);
    i = j + 1;
    char* endp = nullptr;
    uint64_t start = strtoull(line.c_str(), &endp, 16);
    if (!endp || *endp != ' ') continue;
    uint64_t size = strtoull(endp, &endp, 16);
    if (!endp) continue;
    while (*endp == ' ') endp++;
    std::string name(endp);
    while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
    std::string loc;
    // CPython writes `py::<func>:<file>`; shorten to the shape the tracer's own
    // interpreted frames already use
    if (name.rfind("py::", 0) == 0) {
      size_t colon = name.find(':', 4);
      if (colon != std::string::npos) {
        loc = name.substr(colon + 1);
        name = name.substr(4, colon - 4);
      }
    }
    ranges.push_back({start, start + size, name, loc});
  }
  if (ranges.empty()) return;
  std::sort(ranges.begin(), ranges.end(),
            [](const R& a, const R& b) { return a.lo < b.lo; });
  for (size_t si = from; si < prof.stacks.size(); si++)
    for (Frame& fr : prof.stacks[si]) {
      if (!fr.sym.empty() || fr.ip.empty()) continue;
      uint64_t ip = strtoull(fr.ip.c_str(), nullptr, 16);
      auto it = std::upper_bound(ranges.begin(), ranges.end(), ip,
                                 [](uint64_t v, const R& r) { return v < r.lo; });
      if (it == ranges.begin()) continue;
      --it;
      if (ip < it->lo || ip >= it->hi) continue;
      fr.sym = it->name;
      fr.python = true;
      if (!it->loc.empty()) fr.loc = basename_(it->loc);
    }
}

// --------------------------------------------------------------- symbolization

static bool elfIsDyn(const std::string& path) {
  static std::unordered_map<std::string, bool> cache;
  auto it = cache.find(path);
  if (it != cache.end()) return it->second;
  bool dyn = true;
  FILE* f = fopen(path.c_str(), "rb");
  if (f) {
    unsigned char hdr[18];
    if (fread(hdr, 1, 18, f) == 18 && memcmp(hdr, "\x7f" "ELF", 4) == 0)
      dyn = (hdr[16] | (hdr[17] << 8)) == 3;  // ET_DYN
    fclose(f);
  }
  cache[path] = dyn;
  return dyn;
}

static bool haveTool(const char* name) {
  std::string cmd = std::string("command -v ") + name + " >/dev/null 2>&1";
  return system(cmd.c_str()) == 0;
}

// Run one addr2line per module, all at once.
//
// Two things this must not do. It must not pass addresses on argv: a large
// trace has tens of thousands and that hits ARG_MAX. And it must not fork from
// a worker thread -- the first version ran a thread pool here and hung forever,
// because fork() gives the child only the calling thread, so a child that
// inherits a malloc lock held by some other thread deadlocks before it reaches
// exec and the parent waits in waitpid. So: fork every child up front, while
// the process is still single-threaded, then drive all the pipes from one
// poll() loop. The modules are independent and the slowest (a 448 MB
// libtorch_cpu.so, or the interpreter with full debug info) is several times
// the rest put together, so overlapping them is most of the win.
struct A2LJob {
  std::string mod;
  std::vector<uint64_t> addrs;
  std::vector<std::string> lines;
  pid_t pid = -1;
  int inFd = -1, outFd = -1;
  std::string toWrite, out;
  size_t written = 0;
};

static void a2lSpawn(A2LJob& j) {
  int in[2], out[2];
  if (pipe(in)) return;
  if (pipe(out)) { close(in[0]); close(in[1]); return; }
  j.pid = fork();
  if (j.pid < 0) {
    close(in[0]); close(in[1]); close(out[0]); close(out[1]);
    return;
  }
  if (j.pid == 0) {
    dup2(in[0], 0);
    dup2(out[1], 1);
    close(in[0]); close(in[1]); close(out[0]); close(out[1]);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) { dup2(devnull, 2); close(devnull); }
    execlp("addr2line", "addr2line", "-f", "-C", "-e", j.mod.c_str(), (char*)nullptr);
    _exit(127);
  }
  close(in[0]);
  close(out[1]);
  j.inFd = in[1];
  j.outFd = out[0];
  for (uint64_t a : j.addrs) j.toWrite += fmt("0x%lx\n", (unsigned long)a);
  fcntl(j.inFd, F_SETFL, O_NONBLOCK);
  fcntl(j.outFd, F_SETFL, O_NONBLOCK);
}

static void a2lPump(std::vector<A2LJob*>& live) {
  while (true) {
    std::vector<pollfd> pfds;
    std::vector<std::pair<A2LJob*, bool>> owner;  // job, isWrite
    for (A2LJob* j : live) {
      if (j->inFd >= 0) {
        pfds.push_back({j->inFd, POLLOUT, 0});
        owner.push_back({j, true});
      }
      if (j->outFd >= 0) {
        pfds.push_back({j->outFd, POLLIN, 0});
        owner.push_back({j, false});
      }
    }
    if (pfds.empty()) return;
    if (poll(pfds.data(), pfds.size(), -1) < 0) return;
    for (size_t i = 0; i < pfds.size(); i++) {
      A2LJob* j = owner[i].first;
      if (owner[i].second) {
        if (!(pfds[i].revents & (POLLOUT | POLLERR | POLLHUP))) continue;
        ssize_t w = write(j->inFd, j->toWrite.data() + j->written,
                          j->toWrite.size() - j->written);
        if (w > 0) j->written += (size_t)w;
        if (w <= 0 || j->written >= j->toWrite.size()) {
          close(j->inFd);   // EOF tells addr2line to finish and exit
          j->inFd = -1;
        }
      } else {
        if (!(pfds[i].revents & (POLLIN | POLLERR | POLLHUP))) continue;
        char buf[65536];
        ssize_t n = read(j->outFd, buf, sizeof buf);
        if (n > 0) j->out.append(buf, (size_t)n);
        else if (n == 0) { close(j->outFd); j->outFd = -1; }
      }
    }
  }
}

static void addr2lineBatch(std::vector<A2LJob>& jobs) {
  const size_t kWave = 16;   // bounded so a many-module trace cannot exhaust fds
  for (size_t base = 0; base < jobs.size(); base += kWave) {
    size_t end = std::min(base + kWave, jobs.size());
    std::vector<A2LJob*> live;
    for (size_t i = base; i < end; i++) {
      a2lSpawn(jobs[i]);
      if (jobs[i].pid > 0) live.push_back(&jobs[i]);
    }
    a2lPump(live);
    for (A2LJob* j : live) {
      int status = 0;
      waitpid(j->pid, &status, 0);
      size_t i = 0;
      while (i < j->out.size()) {
        size_t k = j->out.find('\n', i);
        if (k == std::string::npos) k = j->out.size();
        j->lines.push_back(j->out.substr(i, k - i));
        i = k + 1;
      }
    }
  }
}

// True for frames build_frames() drops, so symbolize() need not pay for them.
// The cost of addr2line is dominated by loading a module's debug info, not by
// the number of addresses -- 164 addresses across 11 modules took 0.58 s, of
// which two modules were 0.48 s -- so a module that contributes no visible
// frame is pure waste.
static bool skippedModule(const Frame& fr) {
  if (fr.python) return false;   // interpreted frames are labelled either way
  std::string mod = basename_(fr.mod);
  for (const char* m : kSkipModules)
    if (mod.find(m) != std::string::npos) return true;
  return false;
}

static void symbolize(Profile& prof) {
  if (!haveTool("addr2line")) return;
  auto lookupAddr = [](const Frame& fr) -> uint64_t {
    // frames hold return addresses; look up addr-1 to land inside the call
    const std::string& s = elfIsDyn(fr.mod) ? fr.off : fr.ip;
    return strtoull(s.c_str(), nullptr, 16) - 1;
  };
  std::map<std::string, std::set<uint64_t>> want;
  for (const auto& frames : prof.stacks)
    for (const Frame& fr : frames) {
      if (fr.mod.empty() || skippedModule(fr) || !exists(fr.mod)) continue;
      want[fr.mod].insert(lookupAddr(fr));
    }

  std::vector<A2LJob> jobs;
  for (const auto& kv : want)
    jobs.push_back({kv.first, std::vector<uint64_t>(kv.second.begin(), kv.second.end())});
  addr2lineBatch(jobs);

  std::map<std::pair<std::string, uint64_t>, std::pair<std::string, std::string>> resolved;
  for (size_t ji = 0; ji < jobs.size(); ji++) {
    const std::vector<uint64_t>& addrs = jobs[ji].addrs;
    const std::vector<std::string>& out = jobs[ji].lines;
    for (size_t k = 0; k < addrs.size(); k++) {
      size_t i = k * 2;
      if (i >= out.size()) break;
      std::string func = out[i];
      std::string loc = (i + 1 < out.size()) ? out[i + 1] : "??";
      while (!func.empty() && isspace((unsigned char)func.back())) func.pop_back();
      while (!loc.empty() && isspace((unsigned char)loc.back())) loc.pop_back();
      size_t colon = loc.rfind(':');
      std::string path = colon == std::string::npos ? "" : loc.substr(0, colon);
      std::string lineno = colon == std::string::npos ? "" : loc.substr(colon + 1);
      std::string locOut;
      if (!path.empty() && path.rfind("??", 0) != 0 && lineno != "?" &&
          lineno != "0" && !lineno.empty())
        locOut = basename_(path) + ":" + lineno;
      resolved[{jobs[ji].mod, addrs[k]}] = {func == "??" ? "" : func, locOut};
    }
  }
  for (auto& frames : prof.stacks)
    for (Frame& fr : frames) {
      if (fr.mod.empty()) continue;
      auto it = resolved.find({fr.mod, lookupAddr(fr)});
      if (it == resolved.end()) continue;
      if (!it->second.first.empty() && fr.sym.empty()) fr.sym = it->second.first;
      if (!it->second.second.empty()) fr.loc = it->second.second;
    }
}


// ------------------------------------------------------------- frame building

struct OutFrame { std::string l, m, t; };

static std::string frameLabel(const Frame& fr, bool showLoc) {
  std::string label;
  if (!fr.sym.empty()) {
    label = fr.sym;
  } else {
    std::string mod = basename_(fr.mod);
    if (mod.empty()) mod = "?";
    label = mod + "+" + (fr.off.empty() ? "?" : fr.off);
  }
  if (showLoc && !fr.loc.empty()) label += "  (" + fr.loc + ")";
  return label;
}

// A trace has orders of magnitude more records than launch stacks -- 4701
// records over 38 stacks in a typical run -- and every record with the same
// (stack, api) pair produces the same frames above the leaf. Rebuilding that
// prefix per record is ~100x redundant string work; callers that loop over
// records pass a cache. Keyed on showLoc too, since it changes the labels.
struct FrameCache {
  std::unordered_map<uint64_t, std::vector<OutFrame>> prefix;
  bool showLoc = false, primed = false;
};

static std::vector<OutFrame> buildFrames(const Profile& prof, const Record& rec,
                                         bool fullNames, bool showLoc,
                                         FrameCache* cache = nullptr) {
  std::string leafName = prof.names[(size_t)rec.n];
  if (!fullNames && leafName.size() > 120) leafName = leafName.substr(0, 117) + "...";
  OutFrame leaf{(isNpu(rec.d) ? "[NPU] " : "[GPU] ") + leafName, devName(rec.d),
                devTag(rec.d, rec.k == 0 ? "k" : "io")};
  auto it = prof.corr.find({rec.pid, rec.c});
  if (it == prof.corr.end()) return {{"[unknown launch site]", "?", "."}, leaf};

  if (cache) {
    if (!cache->primed) { cache->showLoc = showLoc; cache->primed = true; }
    if (cache->showLoc != showLoc) { cache->prefix.clear(); cache->showLoc = showLoc; }
    uint64_t key = ((uint64_t)it->second.stackId << 32 | (uint32_t)it->second.apiId) ^
                   (isNpu(rec.d) ? 1ULL << 63 : 0);
    auto cit = cache->prefix.find(key);
    if (cit != cache->prefix.end()) {
      std::vector<OutFrame> out = cit->second;
      out.push_back(leaf);
      return out;
    }
  }

  const std::vector<Frame>& frames = prof.stacks[(size_t)it->second.stackId];
  std::vector<OutFrame> out, pyOut;
  for (auto f = frames.rbegin(); f != frames.rend(); ++f) {
    if (f->python) {
      pyOut.push_back({frameLabel(*f, showLoc), "python", "py"});
      continue;
    }
    std::string mod = basename_(f->mod);
    bool skip = false;
    for (const char* m : kSkipModules)
      if (mod.find(m) != std::string::npos) skip = true;
    if (skip) continue;
    out.push_back({frameLabel(*f, showLoc), mod.empty() ? "?" : mod, "."});
  }
  if (!pyOut.empty()) {
    // The native unwind contains CPython's evaluator but cannot describe
    // interpreted frames. Insert the Python chain at the transition from the
    // evaluator to the native operator implementation.
    size_t insertAt = 0;
    for (size_t i = 0; i < out.size(); i++)
      if (out[i].l.find("PyEval_EvalFrame") != std::string::npos ||
          out[i].l.find("_PyFunction_Vectorcall") != std::string::npos ||
          out[i].l.find("PyEval_EvalCode") != std::string::npos)
        insertAt = i + 1;
    out.insert(out.begin() + insertAt, pyOut.begin(), pyOut.end());
  }
  out.push_back({prof.names[(size_t)it->second.apiId], isNpu(rec.d) ? "npu-api" : "cuda-api",
                 "."});
  if (cache) {
    uint64_t key = ((uint64_t)it->second.stackId << 32 | (uint32_t)it->second.apiId) ^
                   (isNpu(rec.d) ? 1ULL << 63 : 0);
    cache->prefix.emplace(key, out);
  }
  out.push_back(leaf);
  return out;
}

static std::vector<std::string> buildStack(const Profile& prof, const Record& rec,
                                           bool fullNames, bool showLoc,
                                           FrameCache* cache = nullptr) {
  std::vector<std::string> out;
  for (const OutFrame& f : buildFrames(prof, rec, fullNames, showLoc, cache))
    out.push_back(f.l);
  return out;
}

// ------------------------------------------------------------------ timeline

struct DevWindow { int64_t wall = 0, busy = 0; };

static std::map<int64_t, DevWindow> deviceWindows(const Profile& prof) {
  std::map<int64_t, std::vector<std::pair<int64_t, int64_t>>> perDev;
  for (const Record& r : prof.records) perDev[r.d].push_back({r.b, r.e});
  std::map<int64_t, DevWindow> out;
  for (auto& kv : perDev) {
    auto& iv = kv.second;
    std::sort(iv.begin(), iv.end());
    int64_t busy = 0, curB = iv[0].first, curE = iv[0].second;
    for (size_t i = 1; i < iv.size(); i++) {
      if (iv[i].first <= curE) {
        curE = std::max(curE, iv[i].second);
      } else {
        busy += curE - curB;
        curB = iv[i].first;
        curE = iv[i].second;
      }
    }
    busy += curE - curB;
    out[kv.first] = {iv.back().second - iv[0].first, busy};
  }
  return out;
}

struct Sample {
  std::vector<std::string> stack;
  double w = 0;
  int64_t dur = 0;
};

static std::vector<Sample> weightedSamples(const Profile& prof, int64_t period,
                                           bool idle, bool fullNames, bool showLoc) {
  std::vector<Sample> out;
  out.reserve(prof.records.size());
  FrameCache cache;
  for (const Record& r : prof.records) {
    int64_t dur = r.e - r.b;
    if (dur <= 0) continue;
    out.push_back({buildStack(prof, r, fullNames, showLoc, &cache),
                   (double)dur / period, dur});
  }
  if (idle)
    for (const auto& kv : deviceWindows(prof)) {
      int64_t gap = kv.second.wall - kv.second.busy;
      if (gap > 0)
        out.push_back({{"[" + devTitle(kv.first) + " idle]"},
                       (double)gap / period, gap});
    }
  return out;
}

#include "xpuperf_cmds.inc"

// ----------------------------------------------------------------------- main

int main(int argc, char** argv) {
  char self[4096];
  ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n > 0) { self[n] = 0; gRepo = dirname_(dirname_(self)); }
  return dispatch(argc, argv);
}
