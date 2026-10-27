// tui: the perf-report-style curses browser. Included by gpuperf_cmds.inc.
#include <clocale>
#include <ncursesw/curses.h>

struct TNode { double ns = 0; std::string tag; OrderedAgg<size_t> kids; };
struct TRoot { std::string name; double ns = 0; long cnt = -1; std::string tag; size_t node = 0; };

struct TuiTree {
  std::vector<TNode> pool;   // pool[0] unused; roots point at their own nodes
  std::vector<TRoot> roots;
};

struct TuiSample { std::vector<OutFrame> frames; int64_t dur = 0; };

static std::vector<TuiSample> tuiSamples(const Profile& prof, const Args& a) {
  std::vector<TuiSample> out;
  FrameCache cache;
  for (const Record& r : prof.records) {
    int64_t dur = r.e - r.b;
    if (dur > 0)
      out.push_back({buildFrames(prof, r, a.fullNames, !a.noLines, &cache), dur});
  }
  if (a.idle)
    for (const auto& kv : deviceWindows(prof)) {
      int64_t gap = kv.second.wall - kv.second.busy;
      if (gap > 0)
        out.push_back({{{"[" + devTitle(kv.first) + " idle]",
                         devName(kv.first), devTag(kv.first, "idle")}}, gap});
    }
  return out;
}

static size_t tnew(TuiTree& t, const std::string& tag) {
  t.pool.push_back({0, tag, {}});
  return t.pool.size() - 1;
}

// kernel-first: GPU symbols on top, expanding walks UP to the callers
static TuiTree kernelRoots(const std::vector<TuiSample>& samples) {
  TuiTree t;
  t.pool.emplace_back();
  std::unordered_map<std::string, size_t> rootIdx;
  for (const TuiSample& s : samples) {
    const OutFrame& leaf = s.frames.back();
    auto it = rootIdx.find(leaf.l);
    size_t ri;
    if (it == rootIdx.end()) {
      ri = t.roots.size();
      rootIdx[leaf.l] = ri;
      t.roots.push_back({leaf.l, 0, 0, leaf.t, tnew(t, leaf.t)});
    } else {
      ri = it->second;
    }
    t.roots[ri].ns += s.dur;
    t.roots[ri].cnt += 1;
    size_t cur = t.roots[ri].node;
    for (size_t i = s.frames.size() - 1; i-- > 0;) {
      const OutFrame& fr = s.frames[i];
      auto kit = t.pool[cur].kids.idx.find(fr.l);
      size_t next;
      if (kit == t.pool[cur].kids.idx.end()) {
        next = tnew(t, fr.t);
        t.pool[cur].kids[fr.l] = next;
      } else {
        next = t.pool[cur].kids.vals[kit->second].second;
      }
      t.pool[next].ns += s.dur;
      cur = next;
    }
  }
  return t;
}

// top-down: entry point on top, following call order down to the kernel
static TuiTree topdownRoots(const std::vector<TuiSample>& samples) {
  TuiTree t;
  t.pool.emplace_back();
  std::unordered_map<std::string, size_t> rootIdx;
  for (const TuiSample& s : samples) {
    size_t cur = SIZE_MAX;
    for (size_t i = 0; i < s.frames.size(); i++) {
      const OutFrame& fr = s.frames[i];
      if (i == 0) {
        auto it = rootIdx.find(fr.l);
        size_t ri;
        if (it == rootIdx.end()) {
          ri = t.roots.size();
          rootIdx[fr.l] = ri;
          t.roots.push_back({fr.l, 0, -1, fr.t, tnew(t, fr.t)});
        } else {
          ri = it->second;
        }
        t.roots[ri].ns += s.dur;
        cur = t.roots[ri].node;
        t.pool[cur].ns = t.roots[ri].ns;
        continue;
      }
      auto kit = t.pool[cur].kids.idx.find(fr.l);
      size_t next;
      if (kit == t.pool[cur].kids.idx.end()) {
        next = tnew(t, fr.t);
        t.pool[cur].kids[fr.l] = next;
      } else {
        next = t.pool[cur].kids.vals[kit->second].second;
      }
      t.pool[next].ns += s.dur;
      cur = next;
    }
  }
  return t;
}

static const char* kSorts[] = {"overhead", "name", "launches"};

static std::string lower_(const std::string& s) {
  std::string o = s;
  for (char& c : o) c = (char)tolower((unsigned char)c);
  return o;
}

struct TuiRow {
  int depth = 0;
  std::string name;
  double ns = 0;
  long cnt = -1;
  bool kids = false;
  std::vector<std::string> path;
  std::string tag;
  int folded = 0;
};

using PathSet = std::set<std::vector<std::string>>;

// Children never carry launch counts (only roots do), so sorting them by
// "launches" compares zero against zero and a stable sort leaves them in
// insertion order -- which is exactly what the Python `-(item[2] or 0)` does.
static void tuiSortEntries(const TuiTree& t,
                           std::vector<std::pair<std::string, size_t>>& v,
                           const std::string& sort) {
  if (sort == "name")
    std::stable_sort(v.begin(), v.end(), [](const auto& x, const auto& y) {
      return lower_(x.first) < lower_(y.first);
    });
  else if (sort != "launches")
    std::stable_sort(v.begin(), v.end(), [&](const auto& x, const auto& y) {
      return t.pool[x.second].ns > t.pool[y.second].ns;
    });
}

static std::vector<TuiRow> tuiRows(const TuiTree& t, const PathSet& expanded,
                                   const std::string& needle, const std::string& sort,
                                   bool fold) {
  std::vector<TuiRow> rows;
  std::function<void(const std::string&, double, long, const std::string&, size_t,
                     int, std::vector<std::string>)> emit;
  std::function<void(size_t, int, const std::vector<std::string>&)> walk;

  emit = [&](const std::string& name, double ns, long cnt, const std::string& tag,
             size_t node, int depth, std::vector<std::string> path) {
    // Collapsing a single-child run must not rename the row: the kernel-first
    // view's top row *is* the GPU kernel, and folding down to its deepest
    // pass-through frame relabelled it as a native symbol 25 levels away.
    int folded = 0;
    while (fold && t.pool[node].kids.vals.size() == 1) {
      const auto& only = t.pool[node].kids.vals[0];
      path.push_back(only.first);
      node = only.second;
      folded++;
    }
    rows.push_back({depth, name, ns, cnt, !t.pool[node].kids.vals.empty(), path, tag,
                    folded});
    if (expanded.count(path)) walk(node, depth + 1, path);
  };

  walk = [&](size_t node, int depth, const std::vector<std::string>& path) {
    auto kids = t.pool[node].kids.vals;
    tuiSortEntries(t, kids, sort);
    for (const auto& kv : kids) {
      std::vector<std::string> p = path;
      p.push_back(kv.first);
      emit(kv.first, t.pool[kv.second].ns, -1, t.pool[kv.second].tag, kv.second,
           depth, p);
    }
  };

  std::vector<std::pair<std::string, size_t>> rootEntries;
  std::vector<long> rootCnts;
  for (const TRoot& r : t.roots) {
    rootEntries.push_back({r.name, r.node});
    rootCnts.push_back(r.cnt < 0 ? 0 : r.cnt);
  }
  std::vector<size_t> order(rootEntries.size());
  for (size_t i = 0; i < order.size(); i++) order[i] = i;
  if (sort == "name")
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
      return lower_(t.roots[x].name) < lower_(t.roots[y].name);
    });
  else if (sort == "launches")
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
      return rootCnts[x] > rootCnts[y];
    });
  else
    std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
      return t.roots[x].ns > t.roots[y].ns;
    });
  for (size_t i : order) {
    const TRoot& r = t.roots[i];
    if (!needle.empty() && lower_(r.name).find(lower_(needle)) == std::string::npos)
      continue;
    emit(r.name, r.ns, r.cnt, r.tag, r.node, 0, {r.name});
  }
  return rows;
}

// children map at `path`, or SIZE_MAX
static size_t subtreeAt(const TuiTree& t, const std::vector<std::string>& path) {
  size_t node = SIZE_MAX;
  for (const TRoot& r : t.roots)
    if (r.name == path[0]) { node = r.node; break; }
  if (node == SIZE_MAX) return SIZE_MAX;
  for (size_t i = 1; i < path.size(); i++) {
    auto it = t.pool[node].kids.idx.find(path[i]);
    if (it == t.pool[node].kids.idx.end()) return SIZE_MAX;
    node = t.pool[node].kids.vals[it->second].second;
  }
  return node;
}

static int cmdTui(Args& a) {
  Profile prof = load(a.input);
  if (!a.request.empty()) filterToRequest(prof, a.request);
  symbolize(prof);
  std::vector<TuiSample> samples = tuiSamples(prof, a);
  if (samples.empty()) {
    fprintf(stderr, "gpuperf: no GPU activity recorded\n");
    return 1;
  }
  int64_t totalNs = 0;
  for (const TuiSample& s : samples) totalNs += s.dur;
  TuiTree kernelT = kernelRoots(samples), topdownT = topdownRoots(samples);
  std::string title = fmt("%zu GPU records, %zu stacks, %.2f ms GPU time",
                          prof.records.size(), prof.stacks.size(), totalNs / 1e6);
  if (!a.request.empty()) title += fmt("  [request %s]", a.request.c_str());
  std::string devs;
  for (const auto& kv : deviceWindows(prof)) {
    if (!devs.empty()) devs += "  ";
    devs += fmt("%s: %.1f%% util", devName(kv.first).c_str(),
                kv.second.wall ? 100.0 * kv.second.busy / kv.second.wall : 0.0);
  }
  if (!isatty(1)) {
    fprintf(stderr, "gpuperf tui: needs a terminal (use `gpuperf report` for "
                    "plain text)\n");
    return 1;
  }

  // Without a locale ncurses writes bytes it does not understand as `?`, and
  // the em-dash in the header comes out as mojibake. The wide-character
  // library plus the environment's locale is what the Python curses module
  // gets for free.
  setlocale(LC_ALL, "");
  initscr();
  noecho();
  cbreak();
  keypad(stdscr, TRUE);
  curs_set(0);
  start_color();
  use_default_colors();
  const short kFg[] = {COLOR_RED, COLOR_YELLOW, COLOR_CYAN, COLOR_GREEN,
                       COLOR_MAGENTA, COLOR_WHITE};
  for (int i = 0; i < 6; i++) init_pair((short)(i + 1), kFg[i], -1);
  const int RED = COLOR_PAIR(1), YELLOW = COLOR_PAIR(2), CYAN = COLOR_PAIR(3),
            GREEN = COLOR_PAIR(4), MAGENTA = COLOR_PAIR(5), WHITE = COLOR_PAIR(6);
  const int HEAD = CYAN;

  PathSet expanded;
  std::string needle;
  int sel = 0, top = 0;
  std::string mode = a.topdown ? "topdown" : "kernel";
  std::string sort = a.sort;
  bool fold = !a.noFold;
  int badkey = -1;

  auto tree = [&]() -> const TuiTree& { return mode == "topdown" ? topdownT : kernelT; };
  auto expandHot = [&](std::vector<std::string> path) {
    for (int i = 0; i < 512; i++) {
      expanded.insert(path);
      size_t node = subtreeAt(tree(), path);
      if (node == SIZE_MAX || tree().pool[node].kids.vals.empty()) return;
      const auto& kids = tree().pool[node].kids.vals;
      size_t best = 0;
      for (size_t k = 1; k < kids.size(); k++)
        if (tree().pool[kids[k].second].ns > tree().pool[kids[best].second].ns) best = k;
      path.push_back(kids[best].first);
    }
  };
  auto openHottest = [&]() {
    std::vector<TuiRow> r = tuiRows(tree(), {}, needle, sort, fold);
    if (r.empty()) return;
    size_t best = 0;
    for (size_t i = 1; i < r.size(); i++) if (r[i].ns > r[best].ns) best = i;
    expandHot(r[best].path);
  };
  if (mode == "topdown") openHottest();

  while (true) {
    std::vector<TuiRow> rows = tuiRows(tree(), expanded, needle, sort, fold);
    int h, w;
    getmaxyx(stdscr, h, w);
    int body = std::max(1, h - 5);
    sel = std::max(0, std::min(sel, (int)rows.size() - 1));
    top = std::max(std::min(top, sel), std::max(sel - body + 1, 0));
    erase();
    std::string l0 = " gpuperf report — " + title;
    if (badkey >= 0) l0 += fmt("   [key %d — 인식 안 됨. 한영 상태 확인]", badkey);
    attrset(HEAD | A_BOLD);
    mvaddnstr(0, 0, l0.c_str(), w - 1);
    std::string l1 = fmt(" %s   period %ld ns   view: %s  sort: %s  fold: %s",
                         devs.c_str(), (long)a.period,
                         mode == "topdown" ? "top-down" : "kernel-first",
                         sort.c_str(), fold ? "on" : "off");
    if (!needle.empty()) l1 += "  search: " + needle;
    attrset(HEAD);
    mvaddnstr(1, 0, l1.c_str(), w - 1);
    attrset(A_BOLD | A_UNDERLINE);
    mvaddnstr(2, 0, fmt("%9s  %9s  %8s  Class   Symbol", "Overhead", "Time(ms)",
                        "Launches").c_str(), w - 1);
    for (int i = top; i < (int)rows.size() && i < top + body; i++) {
      const TuiRow& r = rows[(size_t)i];
      double pct = totalNs ? 100.0 * r.ns / totalNs : 0;
      const char* mark = r.kids ? (expanded.count(r.path) ? "-" : "+") : " ";
      const char* cls = "[.]   ";
      int color = WHITE;
      if (r.tag == "G-k") { cls = "[G-k] "; color = RED; }
      else if (r.tag == "G-io") { cls = "[G-io]"; color = YELLOW; }
      else if (r.tag == "N-k") { cls = "[N-k] "; color = RED; }
      else if (r.tag == "N-io") { cls = "[N-io]"; color = YELLOW; }
      else if (r.tag == "G-idle" || r.tag == "N-idle") { cls = "[idle]"; color = GREEN; }
      else if (r.tag == "py") { cls = "[py]  "; color = CYAN; }
      else if (r.tag == "k") { cls = "[k]   "; color = MAGENTA; }
      std::string label = r.name.rfind("[GPU] ", 0) == 0 || r.name.rfind("[NPU] ", 0) == 0
                              ? r.name.substr(6) : r.name;
      if (r.folded) label += fmt("  ›…%d", r.folded);
      std::string indent((size_t)std::min(r.depth, 12) * 2, ' ');
      std::string text = fmt("%8.2f%%  %9.3f  %8s  %s  %s%s %s", pct, r.ns / 1e6,
                             r.cnt >= 0 ? std::to_string(r.cnt).c_str() : "", cls,
                             indent.c_str(), mark, label.c_str());
      text.resize(std::max(0, w - 1), ' ');
      attrset(i == sel ? (A_REVERSE | A_BOLD)
                       : (color | (pct >= 10 ? A_BOLD : 0)));
      mvaddnstr(3 + i - top, 0, text.c_str(), w - 1);
    }
    std::string status =
        fmt(" %d/%zu  [g] %s  [s] sort:%s  [f] fold:%s  [enter/→] expand  "
            "[←] collapse  [*] hot-path  [/] search%s  [q] quit",
            sel + 1, rows.size(), mode == "topdown" ? "top-down" : "kernel-first",
            sort.c_str(), fold ? "on" : "off",
            needle.empty() ? "" : ("=" + needle).c_str());
    status.resize(std::max(0, w - 1), ' ');
    attrset(A_REVERSE);
    mvaddnstr(h - 1, 0, status.c_str(), w - 1);
    refresh();

    int k = getch();
    if (k == KEY_RESIZE) { clear(); continue; }
    if (k == 'q' || k == 27) break;
    badkey = -1;
    if (k == KEY_DOWN || k == 'j') sel++;
    else if (k == KEY_UP || k == 'k') sel--;
    else if (k == KEY_NPAGE || k == ' ') sel += body;
    else if (k == KEY_PPAGE) sel -= body;
    else if (k == KEY_HOME) sel = 0;
    else if (k == KEY_END) sel = (int)rows.size() - 1;
    else if (k == KEY_RIGHT || k == 10 || k == 13 || k == '+') {
      if (!rows.empty() && rows[(size_t)sel].kids) expanded.insert(rows[(size_t)sel].path);
    } else if (k == KEY_LEFT || k == '-') {
      if (!rows.empty()) {
        std::vector<std::string> path = rows[(size_t)sel].path;
        if (expanded.count(path)) {
          expanded.erase(path);
        } else if (path.size() > 1) {
          std::vector<std::string> parent(path.begin(), path.end() - 1);
          if (expanded.count(parent)) {
            expanded.erase(parent);
            for (size_t i = 0; i < rows.size(); i++)
              if (rows[i].path == parent) { sel = (int)i; break; }
          }
        }
      }
    } else if (k == 'g') {
      mode = mode == "topdown" ? "kernel" : "topdown";
      expanded.clear();
      sel = top = 0;
      if (mode == "topdown") openHottest();
    } else if (k == 's') {
      for (int i = 0; i < 3; i++)
        if (sort == kSorts[i]) { sort = kSorts[(i + 1) % 3]; break; }
    } else if (k == 'f') {
      fold = !fold;
    } else if (k == '*') {
      if (!rows.empty()) expandHot(rows[(size_t)sel].path);
    } else if (k == '/') {
      echo();
      curs_set(1);
      std::string prompt = " search: ";
      prompt.resize(std::max(0, w - 1), ' ');
      attrset(A_NORMAL);
      mvaddnstr(h - 1, 0, prompt.c_str(), w - 1);
      move(h - 1, 9);
      char buf[256] = {0};
      getnstr(buf, sizeof buf - 1);
      noecho();
      curs_set(0);
      needle = buf;
      while (!needle.empty() && isspace((unsigned char)needle.back())) needle.pop_back();
      size_t b = needle.find_first_not_of(" \t");
      needle = b == std::string::npos ? "" : needle.substr(b);
      expanded.clear();
      sel = top = 0;
    } else {
      badkey = k;
    }
  }
  endwin();
  return 0;
}
