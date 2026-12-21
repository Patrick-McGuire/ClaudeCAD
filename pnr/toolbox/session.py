"""pnr/toolbox/session.py - the toolbox server state and commands (ideas100 I097).

A session = one board: the true-rule judge Router (wb.context: relaxed.true_setup of the run's setup, exact KiCad
pad shapes, gridless engine), the current copper (route.json format), an undo stack, named snapshots and a session
log.  Work dir: <PNR_WORK>/runs/toolbox/<session>/ (gitignored): cur.json, snaps/*.json, session.log, kicad/.

Every mutation is judged (board exact count + open connections) and logged; `undo` / `restore` revert it.  Region
work happens in a *window* cut from the current copper (WindowBench format, extract_windows.clip): the WindowBench
solvers (tactic_fu, simple_ripup, candmilp, toporoute2, compact) or the I083 primitives (`w route|path|seg|via|move|
vscan|free|cut|show ...`) change only the window nets inside the window, and the result is spliced back.
"""
import collections, copy, hashlib, json, math, os, re, shutil, subprocess, sys, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PNR = os.path.dirname(HERE)
IDEAS = PNR            # the window helpers (wb, extract_windows, fix, solvers) sit in pnr/
for p in (PNR,):
    if p not in sys.path:
        sys.path.insert(0, p)
import paths  # noqa: E402
WORKROOT = paths.runs("toolbox")
PY = sys.executable

import shapely  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

HELP = """toolbox commands (points x,y mm; boxes x0,y0,x1,y1; layers F.Cu/In1.Cu/B.Cu; c<k> = cluster k of the last list)
 session  load SRC [--name N] [--board B] [--setup F]  SRC = run dir | run_dir:snapshot.json | route.json (+--board/--setup)
          sessions | open NAME (re-open a session's cur.json) | help
 look     status [--kicad]      exact judge (violations by net pair / layer, open nets, necking) [+ KiCad DRC]
          kicad                 KiCad DRC of the current copper (zones refilled; parity): errors grouped by spot
          clusters [--link mm]  group exact violations + KiCad errors + unconnected into regions (c0, c1, ...)
          render [BOX|cK] [--layers F.Cu,B.Cu] [--nets a,b] [--out f]   PNG (Read it): violations marked
          items BOX|cK [--net N]  board copper items in a box with ids (s<idx>, v<idx>)
          net NAME              a net: pads, islands, width(s), copper length, vias
          pour                  fill-model prediction: pour-net islands + starved thermals
          stitch [NET] [--max k] [--margin mm]   stitching vias joining stranded pour islands to the main fill
          vsites NET BOX [--n k]  legal via sites (pnr/viasites medial axis) against the current copper
 region   repair BOX|cK --solver tactic_fu|simple_ripup|candmilp|toporoute2|compact|elastic [--nets a,b] [--budget s]
                                [--grow mm] [--force]   cut a window, run the solver, splice back if the window gets better
          winrepair [--budget s] [--win s]   I096 window-repair pass (residue clusters, growth levels, strictly legal)
          strict on|off         session default of the acceptance rule (I100; default on): a mutation is kept only if
                                the exact violations AND the open signal joins both do not grow and their sum drops
                                (--kverify: or KiCad items strictly drop with no new unconnected); per command
                                --strict / --loose override it (loose = the I097 rule: score drops)
          strict on pour        + pour guard: the fill-model pour unconnected + starved thermals may not grow (or --pour)
          sweep [--solver s] [--grow mm] [--budget s] [--max k]   repair every cluster in turn (keep-best each)
          joins [NET..] [--solver s] [--grow mm] [--budget s]   re-join open signal nets (window = net bbox)
          win BOX|cK [--nets a,b] | win --net NAME   open a window for the I083 primitives (start = current copper)
          w <i083 cmd ...>      in the open window: info check show route path seg via move vscan free cut items
                                rip del prune seq solve undo save restore (python fix.py help for the syntax)
          wclose [--keep|--drop] [--force]   splice the window copper back (keep only if the window improved)
          ripnet NAME [--via x,y ..] [--layer L ..]  rip a whole net and re-route it (gridless, window = its bbox)
          replan NET[,NET..] [--rip auto|none|all|viol|box:x0,y0,x1,y1] [--depth 2] [--pens 4,15,60] [--corr 1.0]
                                [--budget s] [--maxarea mm2] [--strict|--loose] [--kverify] [--force]
                                long-range whole-net re-plan (I100): board-wide coarse raster plan with the other
                                signal nets soft, gridless realisation inside the corridor, blockers ripped locally
                                and re-planned in turn (bounded depth); judged strictly by default
          cplan BOX|cK [--grow mm] [--fix a,b] [--rounds 8] [--budget s] [--seed k]
                                joint cluster re-plan (I102): every signal net in the box ripped there, a pool of
                                exact alternatives per net (layer preference, negotiated, fit-to-selection), exact
                                pairwise conflicts, HiGHS MILP picks a conflict-free set (fewest opens, then length);
                                judged strictly
 via      vshift A,B,C --end x,y [--pad REF-NUM] [--snap mm] [--cuts 0,1,2,3,route] [--kverify|--force]
                                dog-bone via-slot shift (I112, pnr/viashift.py): A's via takes B's slot, B's C's, ..
                                the last net takes the free slot `end` (A may have no via yet: --pad its pad); each
                                moved via's pad stub is re-laid octilinear and its far-side tracks are dragged, cut
                                back k segments and re-joined by a dog-leg, or re-joined by the exact engine
          vshift --move NET[@ox,oy]:x,y [--move ..]   explicit moves in the given order (no @: the net gets a new via;
                                --from-nearest: move the net's via nearest the target); --snap mm snaps each target to
                                the nearest exactly legal via centre
          corridor A,B,C --layer L --spine "x,y x,y .." [--start SPEC] [--end SPEC] [--order given|auto|A,B,..]
                                [--cross-at start|end] [--rip layer|all|none] [--grow mm] [--shift mm[,mm..]] [--fit]
                                [--margin mm] [--via-start] [--via-end] [--dry] [--kverify|--force]
          corridor --plan plan.json [--dry]   bundle corridor (I116, pnr/corridor.py): the nets as parallel lanes at
                                the exact minimum pitch (w/2 + w/2 + clearance, own widths) offset from the octilinear
                                spine; per spine segment the gap capacity and slack (--dry: report only); lane order
                                with the fewest end crossings (auto), crossing nets hop by a via (pair) at the cheapest
                                legal site; the nets' copper in the corridor is cut out; lane ends fan into the anchors
                                (SPEC copper | none | pads:REF | pad:REF-NUM,..); then pruned + re-joined; judged
                                (plan spec `viarow: "end"|"start"|true`: that end by the joint via-row solver, I118)
          viarow A,B,C --zone x0,y0,x1,y1 [--via d/drill] [--step mm] [--dry] [--change A,B --to L] [--force]
                                joint via-row solver for bundle layer changes (I118, pnr/viarow.py): the nets' copper
                                in the zone is cut; each net's two cut ends are re-joined jointly (a via where the ends
                                are on different layers), staggered echelon / two-row / split-sides / corner patterns,
                                exact per-candidate and pairwise checks, branch and bound (least length + bends),
                                exact judge; --dry reports the rule staggers and the zone length the change needs
                                (--change/--to with --dry: plan a layer change of a one-layer bundle)
          splan TOPO.json [--top 3] [--dry] [--nokicad] [--save f.json]   coupled multi-net spine search (I124,
                                pnr/spineplan.py): enumerate the topology file's bundle layer / waypoint alternatives
                                (and lay orders), rip the group in the region, A* spine per bundle on the lane-capacity
                                map of the coupled board (earlier bundles' lanes are obstacles), exact corridor dry run
                                per spine (over capacity = infeasible), realise the best --top (corridor lanes + fans,
                                exact re-joins, cplan fan-in boxes with the bundles fixed), gate (exact never grows,
                                KiCad errors never grow, items strictly drop); --dry: score only
          splan --probe A,B --layer L --pts "x,y x,y .." [--rip a,b --region box] [--box search box]   one spine
 board    compact [--budget s] [--cluster s]  I021 LP compaction of every exact-violation cluster (keep-best)
          stage FROM [TO] [--set k=json ..] [--budget-min m] [--force]   flow post-stages from the current copper in a
                                subprocess (checkpoint.py): exact_fix cross_fix pour_fix replan unrouted_fix
                                spoke_exact cleanup pair_ribbon compact_post pour_movable
                                --bg: detached; `jobs` lists, `take TAG [--force]` judges + keeps it
          delete ID ..          delete board items (ids from `items`)
          addseg NET L x0,y0 x1,y1 [--w w] | addvia NET x,y | movevia vK x,y (drags the net's track ends)
          setw W sK ..          set the width of segments (keep one width per net)
 keep     undo | snap NAME | restore NAME | snaps | export FILE (route.json) | log [n]
 server   mem (memory now / last peak / caps) | memcap MB (soft cap per command) | busy  - mem, busy, log, snaps,
          jobs, help, sessions answer at once, also while a long command runs
"""


def P(s):
    x, y = s.split(",")
    return (float(x), float(y))


def fmt(p):
    return "(%.3f,%.3f)" % (p[0], p[1])


def md5(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def opts(a, multi=("--via", "--layer", "--set", "--nets", "--layers"),
         flags=("--from-nearest", "--fit", "--dry", "--via-start", "--via-end", "--kicad", "--force", "--keep", "--drop", "--bg", "--strict", "--loose", "--kverify", "--pour")):
    pos, o = [], collections.defaultdict(list)
    k = 0
    while k < len(a):
        x = a[k]
        if x in flags:
            o[x] = True; k += 1
        elif x.startswith("--"):
            o[x].append(a[k + 1]); k += 2
        else:
            pos.append(x); k += 1
    return pos, o


NETRE = re.compile(r"\[([^\]]*)\]")


class Session:
    def __init__(self):
        self.name = None
        self.cur = None
        self.undo = []
        self.clusters = []
        self.win = None
        self._judge_cache = None
        self._isl = {}
        self.strict = True
        self.pourguard = False

    # ------------------------------------------------------------------ basics
    def wdir(self, *p):
        d = os.path.join(WORKROOT, self.name, *p)
        os.makedirs(d if not os.path.splitext(d)[1] else os.path.dirname(d), exist_ok=True)
        return d

    def log(self, line):
        with open(os.path.join(self.wdir(), "session.log"), "a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")

    def save_cur(self):
        json.dump(self.cur, open(os.path.join(self.wdir(), "cur.json"), "w"))
        json.dump(dict(board=self.board, setup=self.setup_fn, src=self.src, seed=self.seed),
                  open(os.path.join(self.wdir(), "meta.json"), "w"))

    def push(self):
        self.undo.append(copy.deepcopy(self.cur))
        self.undo = self.undo[-20:]

    def set_cur(self, new):
        self.push()
        self.cur = dict(self.cur, segments=new["segments"], vias=new["vias"])
        self.save_cur()

    # ------------------------------------------------------------------ load
    def load(self, src, name=None, board=None, setup=None):
        import wb
        rd, fn = src, "route.json"
        if os.path.isfile(src):
            rd, fn = os.path.dirname(src), os.path.basename(src)
        elif ":" in src[2:]:
            k = src.rindex(":")
            rd, fn = src[:k], src[k + 1:]
        route = json.load(open(os.path.join(rd, fn)))
        meta = os.path.join(rd, "pnr_run.json")     # a `python -m pnr route` run: its workspace and setup
        if os.path.exists(meta):
            m = json.load(open(meta))
            os.environ["PNR_WORK"] = m["work"]
            global WORKROOT
            WORKROOT = paths.runs("toolbox")
            board = board or m.get("board")
            setup = setup or m.get("setup")
        setup = setup or os.path.join(rd, "setup_used.json")
        su = json.load(open(setup))
        if board is None:
            sm = os.path.join(rd, "summary.json")
            board = json.load(open(sm))["board"] if os.path.exists(sm) else os.path.basename(os.path.dirname(os.path.abspath(rd)))
        self.board = board
        self.su = su
        self.setup_fn = os.path.abspath(setup)
        self.src = os.path.abspath(os.path.join(rd, fn))
        b = os.path.basename(os.path.abspath(rd))
        self.seed = int(b[1:].split(".")[0]) if re.match(r"s\d+", b) else 0
        self.name = name or "%s_%s" % (board, time.strftime("%m%d%H%M"))
        self._init_router()
        self.cur = dict(segments=route["segments"], vias=route["vias"])
        self.undo = []
        self.save_cur()
        self.snap(["start"], quiet=True)
        return "session %s: board %s, %d segments %d vias, from %s (router %.0fs)\n%s" % (
            self.name, board, len(self.cur["segments"]), len(self.cur["vias"]), self.src, self._rt, self.status([]))

    def open(self, name):
        self.name = name
        m = json.load(open(os.path.join(self.wdir(), "meta.json")))
        self.board, self.setup_fn, self.src, self.seed = m["board"], m["setup"], m["src"], m.get("seed", 0)
        self.su = json.load(open(self.setup_fn))
        self._init_router()
        self.cur = json.load(open(os.path.join(self.wdir(), "cur.json")))
        self.undo = []
        return "session %s re-opened (%d segments %d vias)\n%s" % (name, len(self.cur["segments"]), len(self.cur["vias"]),
                                                                  self.status([]))

    def _init_router(self):
        import wb, dupfix
        dupfix.patch_wb()            # footprints with a duplicated reference (test board S STITCH1) become real pads
        t = time.time()
        self.R = wb.context(self.board, self.su)
        self._rt = time.time() - t
        g = self.R.g
        import pourfix, exactroute as X
        self.zone = pourfix.zone_nets(self.su)
        self.pads_of = collections.defaultdict(list)
        for p in g.pads:
            if p["net"] and p["kind"] != "npth" and p["layers"]:
                self.pads_of[p["net"]].append(p)
        hfn = paths.human_drc(self.board)
        self.human = json.load(open(hfn)) if os.path.exists(hfn) else None
        self._isl = {}
        self._judge_cache = None

    # ------------------------------------------------------------------ judge
    def judge(self, route=None):
        """board exact judge: geomcheck violations, open nets (pull.net_islands - 1 per net with >= 2 pads; zone nets
        apart: their copper islands may be joined by the pour), necking (nets with more than one track width)."""
        import geomcheck, pull
        route = route or self.cur
        key = md5([len(route["segments"]), len(route["vias"]), route["segments"][:3], route["vias"][:3],
                   sum(s["a"][0] + 3 * s["b"][1] for s in route["segments"]), sum(v["x"] for v in route["vias"]),
                   round(sum(s["w"] * (1 + (k % 7)) for k, s in enumerate(route["segments"])), 6)])
        if self._judge_cache and self._judge_cache[0] == key:
            return self._judge_cache[1]
        t = time.time()
        viol = geomcheck.check(self.R, route)
        bys = collections.defaultdict(lambda: ([], []))
        for s in route["segments"]:
            bys[s["net"]][0].append(s)
        for v in route["vias"]:
            bys[v["net"]][1].append(v)
        opens, zopen = {}, {}
        for n, pads in self.pads_of.items():
            if len(pads) < 2:
                continue
            ss, vv = bys.get(n, ([], []))
            k = md5([ss, vv])
            if self._isl.get(n, (None,))[0] != k:
                self._isl[n] = (k, pull.net_islands(self.R, n, ss, vv))
            isl = self._isl[n][1]
            if isl > 1:
                (zopen if n in self.zone else opens)[n] = isl - 1
        widths = {}
        for n, (ss, vv) in bys.items():
            ws = sorted({round(s["w"], 4) for s in ss})
            if len(ws) > 1:
                widths[n] = ws
        res = dict(viol=viol, opens=opens, zopen=zopen, neck=widths, t=time.time() - t)
        res["score"] = len(viol) + sum(opens.values())
        res["n"] = len(route["segments"]) + len(route["vias"])
        self._judge_cache = (key, res)
        return res

    def line(self, j):
        n_items = j.get("n", len(self.cur["segments"]) + len(self.cur["vias"]))
        return "EXACT viol %d | open signal %d (%d nets) | zone-net islands %d | multi-width nets %d | items %d" % (
            len(j["viol"]), sum(j["opens"].values()), len(j["opens"]), sum(j["zopen"].values()), len(j["neck"]),
            n_items)

    def net_w(self, n):
        """the net's dominant track width (by length); the rule width if it has no tracks."""
        byw = collections.Counter()
        for s_ in self.cur["segments"]:
            if s_["net"] == n:
                byw[round(s_["w"], 6)] += math.dist(s_["a"], s_["b"])
        if byw:
            return max(sorted(byw), key=lambda w_: byw[w_])
        return round(self.R.real_w(n) if n in self.R.width else self.R.DEFAULT_W, 6)

    def accept(self, j0, j1, o, cand=None):
        """board acceptance (I100).  loose (I097): the exact score (violations + open signal joins) drops.  strict
        (session default): violations and opens both do not grow and their sum drops; with --kverify a candidate
        that fails that is still kept if KiCad items strictly drop with no new unconnected.  -> (ok, why)"""
        if o.get("--force"):
            return True, "forced"
        v0, v1 = len(j0["viol"]), len(j1["viol"])
        u0, u1 = sum(j0["opens"].values()), sum(j1["opens"].values())
        strict = (self.strict or o.get("--strict")) and not o.get("--loose")
        if not strict:
            return j1["score"] < j0["score"], "loose: score %d -> %d" % (j0["score"], j1["score"])
        why = "strict: viol %d -> %d, opens %d -> %d" % (v0, v1, u0, u1)
        if v1 <= v0 and u1 <= u0 and v1 + u1 < v0 + u0:
            if (self.pourguard or o.get("--pour")) and cand is not None:
                p0, p1 = self.pour_score(self.cur), self.pour_score(cand)
                why += ", pour %d -> %d" % (p0, p1)
                if p1 > p0:
                    return False, why + " (pour guard)"
            return True, why
        if o.get("--kverify") and cand is not None:
            k0 = self.kicad_eval(self.cur)
            k1 = self.kicad_eval(cand)
            ok = k1[0] + k1[1] < k0[0] + k0[1] and k1[1] <= k0[1]
            return ok, why + "; KiCad %d+%d -> %d+%d" % (k0[0], k0[1], k1[0], k1[1])
        return False, why

    def kicad_eval(self, route):
        """(errors, unconnected + parity_new) of KiCad DRC on any copper (cached by copper hash; no state change)."""
        import checkpoint
        route = dict(segments=route["segments"], vias=route["vias"])
        key = md5(route)
        fn = os.path.join(self.wdir(), "kicad_cache.json")
        c = json.load(open(fn)) if os.path.exists(fn) else {}
        if key in c:
            return c[key]["errors"], c[key]["unconnected"]
        od = self.wdir("kicad_eval")
        rj = os.path.join(od, "route.json")
        json.dump(route, open(rj, "w"))
        drc, sd = checkpoint.kicad_judge(self.board, rj, od, self.human, lambda s: None)
        line = "KiCad errors %d %s | unconnected %d | parity_new %d | legal %s | human-identical %d" % (
            sd["errors"], sd["errors_by_type"], sd["unconnected"], sd["parity_new"], sd["legal"], sd["errors_preexisting"])
        c[key] = dict(line=line, errors=sd["errors"], unconnected=sd["unconnected"] + sd["parity_new"], legal=sd["legal"],
                      by=sd["errors_by_type"], time=time.strftime("%H:%M"), errs=[], unc=[])
        json.dump(c, open(fn, "w"))
        return c[key]["errors"], c[key]["unconnected"]

    def pour_score(self, route):
        """fill-model prediction: pour-net unconnected + starved thermals (cached by copper hash)."""
        import pourfix
        key = md5(dict(segments=route["segments"], vias=route["vias"]))
        if not hasattr(self, "_pcache"):
            self._pcache = {}
        if key not in self._pcache:
            if getattr(self, "_pmodel", None) is None:
                self._pmodel = pourfix.make_model(self.R, self.su)
            fr = pourfix.predict(self.R, self.su, route, self._pmodel)
            self._pcache[key] = sum(r.unconnected for r in fr.nets.values()) + len(fr.starved)
        return self._pcache[key]

    def strict_cmd(self, a):
        if a:
            self.strict = a[0] in ("on", "1", "true", "yes")
        if len(a) > 1 and a[1].startswith("pour"):
            self.pourguard = a[1] == "pour"
        return "acceptance: %s%s" % ("strict (violations and opens may not grow)" if self.strict else "loose (score drops)",
                                     ", pour guard on (fill-model pour unconnected + starved may not grow)"
                                     if getattr(self, "pourguard", False) else "")

    def status(self, a):
        pos, o = opts(a)
        j = self.judge()
        out = [self.line(j) + "  (%.1fs)" % j["t"]]
        if j["viol"]:
            by = collections.Counter((v[0], v[1], v[2]) for v in j["viol"])
            out.append("violations by (net a, net b, layer): " + "; ".join(
                "%s|%s|%s x%d" % (a_, b_, l_, c) for (a_, b_, l_, c) in
                [(k[0], k[1], k[2], c) for k, c in by.most_common(25)]))
            for v in j["viol"][:12]:
                out.append("  %s x %s %s %s gap %.4f" % (v[0], v[1], v[2], fmt(v[3:5]), v[5]))
        if j["opens"]:
            out.append("open signal nets: " + ", ".join("%s(+%d)" % kv for kv in sorted(j["opens"].items())[:30]))
        if j["zopen"]:
            out.append("zone nets with separate copper islands (pour may join): " +
                       ", ".join("%s(+%d)" % kv for kv in sorted(j["zopen"].items())[:10]))
        if j["neck"]:
            out.append("multi-width nets: " + ", ".join("%s %s" % kv for kv in sorted(j["neck"].items())[:10]))
        if o["--kicad"]:
            out.append(self.kicad([]))
        else:
            k = self.kicad_cached()
            if k:
                out.append("KiCad (cached for this copper): " + k)
        return "\n".join(out)

    # ------------------------------------------------------------------ KiCad
    def kicad_cached(self):
        fn = os.path.join(self.wdir(), "kicad_cache.json")
        if not os.path.exists(fn):
            return None
        c = json.load(open(fn)).get(md5(self.cur))
        return c and c["line"]

    def kicad(self, a):
        import checkpoint
        pos, o = opts(a)
        od = self.wdir("kicad")
        rj = os.path.join(od, "route.json")
        json.dump(self.cur, open(rj, "w"))
        t = time.time()
        logs = []
        drc, sd = checkpoint.kicad_judge(self.board, rj, od, self.human, logs.append)
        import flow
        hv = collections.Counter(flow.vkey(v) for v in (self.human or {}).get("violations", []) if v["severity"] == "error")
        errs = []
        for v in drc["violations"]:
            if v["severity"] != "error":
                continue
            k = flow.vkey(v)
            if hv[k] > 0:
                hv[k] -= 1
            else:
                errs.append(v)
        self.kerr = errs
        self.kunc = drc["unconnected_items"]
        line = "KiCad errors %d %s | unconnected %d | parity_new %d | legal %s | human-identical %d" % (
            sd["errors"], sd["errors_by_type"], sd["unconnected"], sd["parity_new"], sd["legal"], sd["errors_preexisting"])
        fn = os.path.join(self.wdir(), "kicad_cache.json")
        c = json.load(open(fn)) if os.path.exists(fn) else {}
        c[md5(self.cur)] = dict(line=line, errors=sd["errors"], unconnected=sd["unconnected"], legal=sd["legal"],
                                by=sd["errors_by_type"], time=time.strftime("%H:%M"),
                                errs=[[v["type"]] + [(i["description"], i["pos"]["x"], i["pos"]["y"]) for i in v["items"]] for v in errs],
                                unc=[[(i["description"], i["pos"]["x"], i["pos"]["y"]) for i in u["items"]] for u in self.kunc])
        json.dump(c, open(fn, "w"))
        out = [line + "  (%.0fs)" % (time.time() - t)]
        for v in errs[:25]:
            its = v["items"]
            out.append("  %s @ %s: %s" % (v["type"], fmt((its[0]["pos"]["x"], its[0]["pos"]["y"])),
                                           " / ".join(i["description"][:60] for i in its)))
        for u in self.kunc[:15]:
            its = u["items"]
            out.append("  unconnected: %s" % " -- ".join("%s %s" % (i["description"][:50], fmt((i["pos"]["x"], i["pos"]["y"]))) for i in its))
        if sd["parity_new"]:
            out.append("  parity: %s" % sd["parity_new_items"][:5])
        # keep the best KiCad-verified copper
        b = os.path.join(self.wdir("snaps"), "kicad_best.json")
        bi = os.path.join(self.wdir("snaps"), "kicad_best.info.json")
        tot = sd["errors"] + sd["unconnected"] + sd["parity_new"]
        if not os.path.exists(bi) or json.load(open(bi))["items"] > tot:
            json.dump(self.cur, open(b, "w"))
            json.dump(dict(items=tot, line=line), open(bi, "w"))
            out.append("  -> new KiCad best (%d items) saved as snapshot kicad_best" % tot)
        return "\n".join(out)

    def kicad_points(self):
        c = json.load(open(os.path.join(self.wdir(), "kicad_cache.json"))) if os.path.exists(
            os.path.join(self.wdir(), "kicad_cache.json")) else {}
        e = c.get(md5(self.cur))
        if not e:
            return [], []
        return e.get("errs", []), e.get("unc", [])

    # ------------------------------------------------------------------ clusters
    def clusters_cmd(self, a):
        pos, o = opts(a)
        link = float(o["--link"][0]) if o["--link"] else 1.5
        j = self.judge()
        pts = []  # (x, y, kind, nets)
        for v in j["viol"]:
            pts.append((v[3], v[4], "exact", {v[0] or "", v[1] or ""}))
        errs, unc = self.kicad_points()
        for e in errs:
            nets = set()
            for it in e[1:]:
                nets |= set(NETRE.findall(it[0]))
            pts.append((e[1][1], e[1][2], "k:" + e[0], nets))
        for u in unc:
            for it in u:
                pts.append((it[1], it[2], "unconn", set(NETRE.findall(it[0]))))
        for n in j["opens"]:
            for p in self.pads_of[n][:1]:
                pass
        if not pts:
            self.clusters = []
            return "no problems (exact 0, no KiCad points cached)"
        par = list(range(len(pts)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for i in range(len(pts)):
            for k in range(i + 1, len(pts)):
                if math.dist(pts[i][:2], pts[k][:2]) <= link:
                    par[f(i)] = f(k)
        grp = collections.defaultdict(list)
        for i in range(len(pts)):
            grp[f(i)].append(pts[i])
        cl = []
        for g_ in grp.values():
            xs = [p[0] for p in g_]; ys = [p[1] for p in g_]
            box = [round(min(xs) - 0.6, 3), round(min(ys) - 0.6, 3), round(max(xs) + 0.6, 3), round(max(ys) + 0.6, 3)]
            kinds = collections.Counter(p[2] for p in g_)
            nets = sorted(set().union(*[p[3] for p in g_]) - {""})
            cl.append(dict(box=box, kinds=dict(kinds), nets=nets, n=len(g_)))
        cl.sort(key=lambda c: (-c["n"], c["box"]))
        self.clusters = cl
        json.dump(cl, open(os.path.join(self.wdir(), "clusters.json"), "w"))
        out = ["%d clusters (link %.1f mm):" % (len(cl), link)]
        for k, c in enumerate(cl):
            out.append("  c%d box %s %s nets %s" % (k, ",".join("%.2f" % v for v in c["box"]), c["kinds"], ",".join(c["nets"][:8])))
        return "\n".join(out)

    def box(self, s, grow=0.0):
        if s.startswith("c") and s[1:].isdigit():
            if not self.clusters and os.path.exists(os.path.join(self.wdir(), "clusters.json")):
                self.clusters = json.load(open(os.path.join(self.wdir(), "clusters.json")))
            b = self.clusters[int(s[1:])]["box"]
        else:
            b = [float(v) for v in s.split(",")]
        return [b[0] - grow, b[1] - grow, b[2] + grow, b[3] + grow]

    def cluster_nets(self, s, box):
        if s.startswith("c") and s[1:].isdigit():
            nets = set(self.clusters[int(s[1:])]["nets"])
        else:
            B = shapely.box(*box)
            nets = {n for v in self.judge()["viol"] for n in v[:2] if B.contains(Point(v[3], v[4]))}
        nets = {n for n in nets if n and any(s_["net"] == n for s_ in self.cur["segments"]) or
                any(v["net"] == n for v in self.cur["vias"])}
        return sorted(n for n in nets if n)

    # ------------------------------------------------------------------ render
    def render(self, a):
        import boardview, importlib
        importlib.reload(boardview)
        pos, o = opts(a)
        box = self.box(pos[0]) if pos else None
        if box and pos[0].startswith("c"):
            box = [box[0] - 1.0, box[1] - 1.0, box[2] + 1.0, box[3] + 1.0]
        layers = o["--layers"][0].split(",") if o["--layers"] else None
        nets = set(o["--nets"][0].split(",")) if o["--nets"] else set()
        out = o["--out"][0] if o["--out"] else os.path.join(self.wdir(), "render.png")
        errs, unc = self.kicad_points()
        boardview.render(self, out, box, layers, nets, self.judge()["viol"], errs, unc)
        return os.path.abspath(out)

    # ------------------------------------------------------------------ look
    def items(self, a):
        pos, o = opts(a)
        B = shapely.box(*self.box(pos[0]))
        nf = o["--net"][0] if o["--net"] else None
        out = []
        for k, s in enumerate(self.cur["segments"]):
            if (nf is None or s["net"] == nf) and B.intersects(LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])):
                out.append("  s%d %s %s w%.3f %s-%s" % (k, s["net"], s["layer"], s["w"], fmt(s["a"]), fmt(s["b"])))
        for k, v in enumerate(self.cur["vias"]):
            if (nf is None or v["net"] == nf) and B.contains(Point(v["x"], v["y"])):
                out.append("  v%d %s via %s d%.3f drill %.3f" % (k, v["net"], fmt((v["x"], v["y"])), v["d"], v["drill"]))
        g = self.R.g
        for p in g.pads:
            if p["poly"].intersects(B) and (nf is None or p["net"] == nf):
                out.append("  pad %s-%s %s %s %s" % (p["ref"], p["num"], p["net"] or "-", "/".join(g.layers[l] for l in sorted(p["layers"])),
                                                   fmt((p["X"], p["Y"]))))
        return "%d items\n%s" % (len(out), "\n".join(out[:120]))

    def net(self, a):
        import exactroute as X
        n = a[0]
        ss = [s for s in self.cur["segments"] if s["net"] == n]
        vv = [v for v in self.cur["vias"] if v["net"] == n]
        isl = X.islands(self.R, n, ss, vv)
        out = ["net %s: %d segs %d vias len %.2f widths %s zone %s; pads %s" % (
            n, len(ss), len(vv), sum(math.dist(s["a"], s["b"]) for s in ss), sorted({s["w"] for s in ss}), n in self.zone,
            " ".join("%s-%s" % (p["ref"], p["num"]) for p in self.pads_of[n][:20]))]
        out.append("smallest pad min-dimension: %.3f" % min([min(p["poly"].bounds[2] - p["poly"].bounds[0], p["poly"].bounds[3] - p["poly"].bounds[1])
                                                            for p in self.pads_of[n]] or [0]))
        for k, I in enumerate(isl):
            pts = [fmt(s["a"]) for s in I.segs[:2]]
            out.append("  island %d: pads %s vias %d segs %d %s" % (k, " ".join("%s-%s" % (p["ref"], p["num"]) for p in I.pads[:8]),
                                                                    len(I.vias), len(I.segs), " ".join(pts)))
        return "\n".join(out)

    def pour(self, a):
        import pourfix
        t = time.time()
        M = pourfix.make_model(self.R, self.su)
        fr = pourfix.predict(self.R, self.su, self.cur, M)
        out = ["fill model (%.0fs): pour nets %s" % (time.time() - t, sorted(self.zone))]
        for n, r in sorted(fr.nets.items()):
            if r.unconnected:
                out.append("  %s: %d unconnected (predicted)" % (n, r.unconnected))
        out.append("  starved thermals predicted: %d %s" % (len(fr.starved), [str(s)[:60] for s in list(fr.starved)[:8]]))
        return "\n".join(out)

    def vsites(self, a):
        import viasites
        import numpy as np
        pos, o = opts(a)
        n = pos[0]
        box = self.box(pos[1])
        if not hasattr(self, "_vf"):
            self._vf = viasites.Fixed(self.R.g.bd, self.su)
        F = self._vf
        F.extra = []
        B = shapely.box(*box).buffer(1.0)
        for s in self.cur["segments"]:
            if s["net"] != n and B.intersects(LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"])):
                F.add_track([tuple(s["a"]), tuple(s["b"])], s["w"], s["layer"], s["net"])
        for v in self.cur["vias"]:
            if v["net"] != n and B.contains(Point(v["x"], v["y"])):
                F.add_via(v["x"], v["y"], v["d"], v["drill"], v["net"])
        S = F.sites(F.probe_via(self.R.VIA_D, self.R.VIA_DRILL), net=n, box=tuple(box))
        k = int(o["--n"][0]) if o["--n"] else 30
        S = S[np.argsort(-S[:, 2])] if len(S) else S
        F.extra = []
        return "%d legal via sites for %s (d %.3f drill %.3f) in %s (best slack first): %s" % (
            len(S), n, self.R.VIA_D, self.R.VIA_DRILL, box, " ".join("%s:%.3f" % (fmt(r[:2]), r[2]) for r in S[:k]))

    # ------------------------------------------------------------------ windows
    def make_window(self, rect, nets, wid="tbwin"):
        import wb, extract_windows as EW
        rect = [round(v, 4) for v in rect]
        fixed, ref, ports = EW.clip(self.cur, nets, rect, wb.FIXED_PAD)
        # the net's dominant width (by length): a window never adds a second width to a net
        widths = {n: self.net_w(n) for n in nets}
        d = dict(id=wid, board=self.board, kind="toolbox", source=dict(type="toolbox"), rect=rect, margin_mm=wb.MARGIN,
                 nets=list(nets), widths=widths, ports=ports, setup=self.su, fixed=fixed, ref=ref)
        win = wb.Window(d)
        win.ref_score = wb.judge(win, ref)
        return win

    def splice(self, win, cop):
        import extract_windows as EW
        fixed_all, _, _ = EW.clip(self.cur, win.nets, list(win.rect), 1e6)
        Sn = set(win.nets)
        return dict(segments=fixed_all["segments"] + [s for s in cop["segments"] if s["net"] in Sn],
                    vias=fixed_all["vias"] + [v for v in cop["vias"] if v["net"] in Sn])

    @staticmethod
    def wscore(sc):
        return (sc["viol"] + sc["unconn"] + (1 if sc["out_mm"] > 0 else 0) + sc.get("foreign", 0), sc["unconn"])

    def wline(self, sc):
        return "viol %d unconn %d out %.3f len %.2f vias %d" % (sc["viol"], sc["unconn"], sc["out_mm"], sc["length"], sc["vias"])

    def repair(self, a):
        import wb, solvers
        pos, o = opts(a)
        box = self.box(pos[0], float(o["--grow"][0]) if o["--grow"] else 0.0)
        nets = o["--nets"][0].split(",") if o["--nets"] else self.cluster_nets(pos[0], box)
        nets = [n for n in nets if n not in self.zone or o["--nets"]]
        if not nets:
            return "no window nets (give --nets)"
        solver = o["--solver"][0] if o["--solver"] else "tactic_fu"
        budget = float(o["--budget"][0]) if o["--budget"] else 120.0
        if (box[2] - box[0]) * (box[3] - box[1]) > float(o["--maxarea"][0] if o["--maxarea"] else 150.0):
            return "window %s too big (> --maxarea mm2, default 150: memory); split it" % [round(v, 2) for v in box]
        win = self.make_window(box, nets)
        j0 = self.judge()
        t = time.time()
        if solver in ("compact", "elastic", "compact_free"):
            fn = solvers.get(os.path.join(PNR, "legal_solvers.py") + ":" + solver)
        else:
            fn = solvers.get(solver)
        r = fn(win, budget)
        cop = r[0] if isinstance(r, tuple) else r
        sc = wb.judge(win, cop)
        better = self.wscore(sc) < self.wscore(win.ref_score)
        head = "repair %s nets %s box %s: window %s -> %s (%.0fs)" % (solver, ",".join(nets), [round(v, 2) for v in box],
                                                                   self.wline(win.ref_score), self.wline(sc), time.time() - t)
        if not better and not o["--force"]:
            json.dump(cop, open(os.path.join(self.wdir(), "last_rejected.json"), "w"))
            return head + "\nREJECTED (not better; --force to take it)"
        new = self.splice(win, cop)
        j1 = self.judge(new)
        ok, why = self.accept(j0, j1, o, new)
        if not ok:
            return head + "\nREJECTED on the board (%s: %s)" % (why, self.line(j1))
        self.set_cur(new)
        return head + "\nKEPT (%s)\n" % why + "before " + self.line(j0) + "\nafter  " + self.line(j1)

    def win_open(self, a):
        import fix
        pos, o = opts(a)
        if o["--net"]:
            n = o["--net"][0]
            import exactroute as X
            gs = [LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"]) for s in self.cur["segments"] if s["net"] == n]
            gs += [Point(v["x"], v["y"]) for v in self.cur["vias"] if v["net"] == n] + [p["poly"] for p in self.pads_of[n]]
            b = shapely.union_all(gs).bounds
            box = [b[0] - 1.0, b[1] - 1.0, b[2] + 1.0, b[3] + 1.0]
            nets = [n] + (o["--nets"][0].split(",") if o["--nets"] else [])
            mx = float(o["--maxarea"][0]) if o["--maxarea"] else 150.0
            if (box[2] - box[0]) * (box[3] - box[1]) > mx:
                raise ValueError("net window %.1f x %.1f mm > --maxarea %g mm2 (memory): use `replan %s` (corridor-"
                                 "confined, board-wide) or a box" % (box[2] - box[0], box[3] - box[1], mx, n))
        else:
            box = self.box(pos[0], float(o["--grow"][0]) if o["--grow"] else 0.0)
            nets = o["--nets"][0].split(",") if o["--nets"] else self.cluster_nets(pos[0], box)
            mx = float(o["--maxarea"][0]) if o["--maxarea"] else 150.0
            if (box[2] - box[0]) * (box[3] - box[1]) > mx:
                raise ValueError("window %.1f x %.1f mm > --maxarea %g mm2 (memory); split it" % (box[2] - box[0], box[3] - box[1], mx))
        win = self.make_window(box, nets, wid="%s_w" % self.name)
        fix.WORK = self.wdir("windows")
        ST = fix.ST
        ST.win = win
        ST.cop = copy.deepcopy(win.ref)
        ST.alias = {"N%d" % k: n for k, n in enumerate(win.nets)}
        ST.rev = {n: "N%d" % k for k, n in enumerate(win.nets)}
        ST.undo = []
        ST.t0 = time.time()
        self.win = win
        self.win_sc0 = win.ref_score
        return "window open: nets %s rect %s (region +0.5)\nstart: %s\n%s" % (
            " ".join("%s=%s" % (ST.rev[n], n) for n in win.nets), [round(v, 3) for v in box], self.wline(win.ref_score),
            fix.c_info([]))

    def w(self, a):
        import fix
        if self.win is None:
            return "no window open (win BOX|cK)"
        return fix.handle(a)

    def win_close(self, a):
        import fix, wb
        pos, o = opts(a)
        if self.win is None:
            return "no window open"
        win = self.win
        cop = fix.ST.cop
        sc = wb.judge(win, cop)
        better = self.wscore(sc) < self.wscore(self.win_sc0)
        same = self.wscore(sc) == self.wscore(self.win_sc0)
        self.win = None
        if o["--drop"] or (not better and not o["--force"]):
            return "window closed, DROPPED (window %s -> %s)" % (self.wline(self.win_sc0), self.wline(sc))
        j0 = self.judge()
        new = self.splice(win, cop)
        j1 = self.judge(new)
        strict = (self.strict or o["--strict"]) and not o["--loose"]
        if strict and not o["--force"] and (len(j1["viol"]) > len(j0["viol"]) or
                                            sum(j1["opens"].values()) > sum(j0["opens"].values())):
            return "window closed, DROPPED on the board (strict: viol %d -> %d, opens %d -> %d; --force / --loose)\nwindow %s -> %s" % (
                len(j0["viol"]), len(j1["viol"]), sum(j0["opens"].values()), sum(j1["opens"].values()),
                self.wline(self.win_sc0), self.wline(sc))
        self.set_cur(new)
        return "window closed, KEPT (window %s -> %s)\nbefore %s\nafter  %s" % (self.wline(self.win_sc0), self.wline(sc),
                                                                              self.line(j0), self.line(j1))

    def ripnet(self, a):
        import fix
        pos, o = opts(a)
        n = pos[0]
        r = self.win_open(["--net", n] + (["--maxarea", o["--maxarea"][0]] if o["--maxarea"] else []))
        fix.handle(["rip", n])
        ra = ["route", n]
        for v in o["--via"]:
            ra += ["--via", v]
        for L in o["--layer"]:
            ra += ["--layer", L]
        r2 = fix.handle(ra)
        r3 = self.win_close([])
        return "%s\n%s\n%s" % (r.splitlines()[0], r2, r3)

    # ------------------------------------------------------------------ board tools
    def compact(self, a):
        import compact
        pos, o = opts(a)
        b = float(o["--budget"][0]) if o["--budget"] else 600.0
        c = float(o["--cluster"][0]) if o["--cluster"] else 120.0
        j0 = self.judge()
        t = time.time()
        new, info = compact.post_stage(self.R, dict(self.cur), budget_s=b, cluster_s=c, log=lambda s: None)
        cand = dict(segments=new["segments"], vias=new["vias"])
        j1 = self.judge(cand)
        head = "compact (%.0fs): clusters %d accepted %d; exact %s -> %s" % (
            time.time() - t, len(info.get("clusters", [])), sum(1 for x in info.get("clusters", []) if x.get("accepted")),
            info.get("viol_before"), info.get("viol_after"))
        ok, why = self.accept(j0, j1, dict(o, **{"--force": False}), cand)
        if ok or (o["--force"] and j1["score"] <= j0["score"]):
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore " % why + self.line(j0) + "\nafter  " + self.line(self.judge())
        return head + "\nnot kept (%s): " % why + self.line(j1)

    def stage(self, a):
        import checkpoint
        pos, o = opts(a)
        frm = pos[0]
        to = pos[1] if len(pos) > 1 else frm
        snapf = dict((c[0], c[2]) for c in checkpoint.CHAIN)
        if frm == "cross_fix":       # no own snapshot: start at exact_fix with exact_fix off
            frm_ = "exact_fix"
            o["--set"] = ["exact_fix=false", "cross_fix=true"] + o["--set"]
        else:
            frm_ = frm
        tag = "stage_%s_%s" % (frm, time.strftime("%H%M%S"))
        rd = self.wdir("stages", tag, "run")
        od = self.wdir("stages", tag, "out")
        su = dict(self.su)
        json.dump(su, open(os.path.join(rd, "setup_used.json"), "w"))
        json.dump(self.cur, open(os.path.join(rd, snapf[frm_]), "w"))
        sets = list(o["--set"])
        for name in (frm, to):
            if name != "cross_fix" and not any(s.startswith(name + "=") for s in sets) and not su.get(dict(
                    (c[0], c[1]) for c in checkpoint.CHAIN)[name]):
                sets.append("%s=true" % dict((c[0], c[1]) for c in checkpoint.CHAIN)[name])
        boot = ("import sys; sys.path[:0] = [%r, %r]; import dupfix, checkpoint; dupfix.patch_wb(); "
                "sys.argv = ['checkpoint.py'] + sys.argv[1:]; checkpoint.main()") % (HERE, IDEAS)
        cmd = [PY, "-c", boot, "resume", rd, od, "--from", frm_, "--to", to, "--board", self.board,
               "--seed", str(self.seed)]
        for s in sets:
            cmd += ["--set", s]
        if o["--bg"]:                       # detached: `jobs` shows it, `take TAG` judges and keeps it
            if not hasattr(self, "jobs"):
                self.jobs = {}
            lf = open(os.path.join(self.wdir("stages", tag), "stdout.txt"), "w")
            pr = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONHASHSEED="0"))
            self.jobs[tag] = dict(p=pr, od=od, desc="%s..%s %s" % (frm, to, sets), t=time.time(), force=bool(o["--force"]))
            return "started job %s (%s..%s, sets %s); `jobs`, then `take %s`" % (tag, frm, to, sets, tag)
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED="0"))
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:])
        return self._take(tag, od, r.returncode, "stage %s..%s (%.0fs, sets %s)\n%s" % (frm, to, time.time() - t, sets, tail),
                          bool(o["--force"]))

    def _take(self, tag, od, rc, head, force):
        rj = os.path.join(od, "route.json")
        if rc or not os.path.exists(rj):
            return head + "\nFAILED"
        new = json.load(open(rj))
        cand = dict(segments=new["segments"], vias=new["vias"])
        j0 = self.judge(); j1 = self.judge(cand)
        shutil.copy(rj, os.path.join(self.wdir("snaps"), tag + ".json"))
        shutil.rmtree(os.path.join(self.wdir("stages"), tag), ignore_errors=True)
        if j1["score"] < j0["score"] or force:
            self.set_cur(cand)
            return head + "\nKEPT\nbefore " + self.line(j0) + "\nafter  " + self.line(self.judge())
        return head + "\nnot better (snapshot %s kept): %s" % (tag, self.line(j1))

    def jobs_cmd(self, a):
        out = []
        for tag, j in sorted(getattr(self, "jobs", {}).items()):
            rc = j["p"].poll()
            lg = os.path.join(j["od"], "log.txt")
            last = open(lg).read().strip().splitlines()[-1:] if os.path.exists(lg) else []
            out.append("%s %s %s %.0fs | %s" % (tag, "running" if rc is None else "done rc=%d" % rc, j["desc"], time.time() - j["t"],
                                               last[0][:150] if last else ""))
        return "\n".join(out) or "no jobs"

    def take(self, a):
        pos, o = opts(a)
        j = self.jobs[pos[0]]
        if j["p"].poll() is None:
            return "job %s still running" % pos[0]
        del self.jobs[pos[0]]
        lg = os.path.join(j["od"], "log.txt")
        tail = "\n".join(open(lg).read().strip().splitlines()[-6:]) if os.path.exists(lg) else ""
        return self._take(pos[0], j["od"], j["p"].returncode, "job %s %s\n%s" % (pos[0], j["desc"], tail), j["force"] or bool(o["--force"]))

    def sweep(self, a):
        """repair every current cluster in turn (largest first), each kept only if its window improves."""
        pos, o = opts(a)
        solver = o["--solver"][0] if o["--solver"] else "tactic_fu"
        grow = o["--grow"][0] if o["--grow"] else "1.0"
        budget = o["--budget"][0] if o["--budget"] else "60"
        mx = int(o["--max"][0]) if o["--max"] else 1000
        j0 = self.judge()
        self.clusters_cmd(["--link", o["--link"][0]] if o["--link"] else [])
        boxes = [c for c in self.clusters if any(k == "exact" or k.startswith("k:") for k in c["kinds"])][:mx]
        kept = 0
        lines = []
        for k, c in enumerate(boxes):
            self.clusters = boxes
            r = self.repair(["c%d" % k, "--solver", solver, "--grow", grow, "--budget", budget] +
                            [f for f in ("--strict", "--loose", "--kverify") if o[f]])
            ok = "\nKEPT" in r
            kept += ok
            lines.append("  c%d %s: %s" % (k, "KEPT" if ok else "-", r.splitlines()[0].split(": window ")[-1][:110]))
        j1 = self.judge()
        return "sweep %s over %d clusters: %d kept\n%s\nbefore %s\nafter  %s" % (solver, len(boxes), kept, "\n".join(lines[:80]),
                                                                            self.line(j0), self.line(j1))

    def winrepair(self, a):
        """I096 window-repair pass (pnr/winrepair.py): residue clusters -> tactic_fu windows with growth levels,
        strictly legal acceptance; passes until nothing is accepted or the budget is spent.  Kept if the exact
        score improves."""
        import winrepair as WR
        pos, o = opts(a)
        budget = float(o["--budget"][0]) if o["--budget"] else 1800.0
        if o["--win"]:
            WR.WIN_BUDGET = float(o["--win"][0])
        strict = (self.strict or o["--strict"]) and not o["--loose"]
        WR.STRICT = strict                 # per window: the missing joins of its nets may not grow
        j0 = self.judge()
        t = time.time()
        lines = []
        try:
            new, info = WR.repair(self.board, self.su, dict(self.cur), budget, log=lines.append)
        finally:
            WR.STRICT = False
        cand = dict(segments=new["segments"], vias=new["vias"])
        j1 = self.judge(cand)
        head = "winrepair%s (%.0fs): %s" % (" strict" if strict else "", time.time() - t,
                                           " | ".join(l for l in lines if "pass" in l)[-300:])
        ok, why = self.accept(j0, j1, dict(o, **{"--force": False}), cand)
        if ok or (o["--force"] and j1["score"] <= j0["score"]):
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore " % why + self.line(j0) + "\nafter  " + self.line(self.judge())
        return head + "\nnot kept (%s): " % why + self.line(j1)

    def replan(self, a):
        """long-range whole-net re-plan (pnr/toolbox/netplan.py)."""
        import netplan as RP
        import importlib
        importlib.reload(RP)
        pos, o = opts(a)
        nets = [n for p in pos for n in p.split(",") if n]
        if not nets:
            return "replan NET[,NET..] (see help)"
        for n in nets:
            if n not in self.pads_of:
                return "unknown net %r" % n
        j0 = self.judge()
        t = time.time()
        cand, lines, j1, pen = RP.replan(
            self, nets, rip_mode=o["--rip"][0] if o["--rip"] else "auto",
            depth=int(o["--depth"][0]) if o["--depth"] else 2,
            pens=[float(x) for x in o["--pens"][0].split(",")] if o["--pens"] else (4.0, 15.0, 60.0),
            corr_w=float(o["--corr"][0]) if o["--corr"] else 1.0,
            cells=int(o["--cells"][0]) if o["--cells"] else 300000,
            maxarea=float(o["--maxarea"][0]) if o["--maxarea"] else 400.0,
            budget=float(o["--budget"][0]) if o["--budget"] else 600.0,
            tries=int(o["--tries"][0]) if o["--tries"] else 3)
        ok, why = self.accept(j0, j1, o, cand)
        head = "replan %s (%.0fs, best pen %g)\n%s" % (",".join(nets), time.time() - t, pen, "\n".join(lines[:60]))
        json.dump(cand, open(os.path.join(self.wdir(), "last_replan.json"), "w"))
        if ok:
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore %s\nafter  %s" % (why, self.line(j0), self.line(j1))
        return head + "\nREJECTED (%s): %s\n(candidate in last_replan.json; --force or --loose to take it)" % (why, self.line(j1))

    def vshift(self, a):
        """dog-bone via-slot shift (I112, pnr/viashift.py)."""
        import viashift as VS
        import importlib
        importlib.reload(VS)
        pos, o = opts(a)
        moves = []
        if pos:
            nets = [n for n in pos[0].split(",") if n]
            for n in nets:
                if n not in self.pads_of:
                    return "unknown net %r" % n
            if not o["--end"]:
                return "vshift A,B,..  needs --end x,y (the free slot the last net takes)"
            head = None
            if o["--pad"]:
                ref, num = o["--pad"][0].rsplit("-", 1)
                head = [p for p in self.R.g.pads if p.get("ref") == ref and str(p.get("num")) == num]
                head = head[0] if head else None
            moves = VS.slot_moves(self.R, self.cur, nets, P(o["--end"][0]), head_pad=head)
        for m in o["--move"]:
            n, rest = m.rsplit(":", 1)
            old = None
            if "@" in n:
                n, ov = n.rsplit("@", 1)
                old = P(ov)
            if n not in self.pads_of:
                return "unknown net %r" % n
            if old is None and VS.net_vias(self.cur, n):
                k = VS.nearest_via(self.cur, n, P(rest), tol=1e9)
                old = (self.cur["vias"][k]["x"], self.cur["vias"][k]["y"]) if o["--from-nearest"] else None
            moves.append(dict(net=n, old=old, new=P(rest)))
        if not moves:
            return "vshift A,B,.. --end x,y | vshift --move NET[@ox,oy]:x,y .. [--snap mm] [--cuts 0,1,2,3,route]"
        cuts = tuple(c if c == "route" else int(c) for c in o["--cuts"][0].split(",")) if o["--cuts"] else (0, 1, 2, 3, "route")
        j0 = self.judge()
        t = time.time()
        cand, rep, bad = VS.shift(self.R, self.cur, moves, snap=float(o["--snap"][0]) if o["--snap"] else 0.0, cuts=cuts)
        j1 = self.judge(cand)
        json.dump(cand, open(os.path.join(self.wdir(), "last_vshift.json"), "w"))
        head = "vshift %d moves (%.0fs)\n%s" % (len(moves), time.time() - t, "\n".join("  " + r for r in rep))
        ok, why = self.accept(j0, j1, o, cand)
        if ok:
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore %s\nafter  %s" % (why, self.line(j0), self.line(j1))
        return head + "\nREJECTED (%s): %s\n(candidate in last_vshift.json)" % (why, self.line(j1))

    def corridor(self, a):
        """bundle corridor (I116, pnr/corridor.py)."""
        import corridor as CO
        import importlib
        importlib.reload(CO)
        pos, o = opts(a)
        if o["--plan"]:
            steps = json.load(open(o["--plan"][0]))
            steps = steps.get("steps", steps) if isinstance(steps, dict) else steps
        else:
            if not pos or not o["--spine"] or not o["--layer"]:
                return "corridor A,B,.. --layer L --spine \"x,y x,y ..\" [options] | corridor --plan plan.json"
            st = dict(kind="corridor", nets=[n for n in pos[0].split(",") if n], layer=o["--layer"][0],
                      spine=CO.parse_pts(" ".join(o["--spine"])))
            for k in ("start", "end", "order", "rip"):
                if o["--" + k]:
                    st[k] = o["--" + k][0]
            if o["--cross-at"]:
                st["cross_at"] = o["--cross-at"][0]
            for k in ("grow", "margin"):
                if o["--" + k]:
                    st[k] = float(o["--" + k][0])
            if o["--shift"]:
                st["shift"] = [float(x) for x in o["--shift"][0].split(",")]
            st["fit"] = bool(o["--fit"])
            st["via_start"] = bool(o["--via-start"]); st["via_end"] = bool(o["--via-end"])
            steps = [st]
        for st in steps:
            for n in st.get("nets", []):
                if n not in self.pads_of:
                    return "unknown net %r" % n
            if isinstance(st.get("spine"), str):
                st["spine"] = CO.parse_pts(st["spine"])
        j0 = self.judge()
        t = time.time()
        dry = bool(o["--dry"])
        cand, rep, plans = CO.run_plan(self.R, self.cur, steps, dry=dry)
        head = "corridor plan, %d steps (%.0fs)\n%s" % (len(steps), time.time() - t, "\n".join(rep))
        if dry:
            return head + "\n(dry run: no copper change)"
        j1 = self.judge(cand)
        json.dump(cand, open(os.path.join(self.wdir(), "last_corridor.json"), "w"))
        ok, why = self.accept(j0, j1, o, cand)
        if ok:
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore %s\nafter  %s" % (why, self.line(j0), self.line(j1))
        return head + "\nREJECTED (%s): %s\n(candidate in last_corridor.json)" % (why, self.line(j1))

    def viarow(self, a):
        """joint via-row solver for bundle layer changes (I118, pnr/viarow.py)."""
        import viarow as VR
        import importlib
        importlib.reload(VR)
        pos, o = opts(a)
        if not pos or not o["--zone"]:
            return ("viarow A,B,.. --zone x0,y0,x1,y1 [--via d/drill] [--step mm] [--dry] [--change A,B --to L (with "
                    "--dry: planning)] [--kverify|--force]")
        nets = [n for n in pos[0].split(",") if n]
        for n in nets:
            if n not in self.pads_of:
                return "unknown net %r" % n
        box = tuple(float(x) for x in o["--zone"][0].split(","))
        dry = bool(o["--dry"])
        change = [n for n in o["--change"][0].split(",") if n] if o["--change"] else None
        if change and (not dry or not o["--to"]):
            return "--change A,B --to L is a planning option (what a layer change of a bundle on one layer needs): add --dry"
        vd = vdr = None
        if o["--via"]:
            vd, vdr = (float(x) for x in o["--via"][0].split("/"))
        t = time.time()
        r0, tasks = VR.zone_tasks(self.R, self.cur, nets, box, change, o["--to"][0] if o["--to"] else None)
        cand, rep, info = VR.solve(self.R, r0, tasks, vd=vd, vdr=vdr,
                                   step=float(o["--step"][0]) if o["--step"] else 0.05,
                                   budget=float(o["--budget"][0]) if o["--budget"] else 120.0)
        head = "viarow %d nets, zone %s (%.0fs)\n%s" % (len(nets), box, time.time() - t, "\n".join(rep))
        if cand is None:
            return head + "\nFAILED: no legal via row in the zone (grow the zone or move the lane ends)"
        if dry:
            return head + "\n(dry run: no copper change)"
        j0 = self.judge()
        j1 = self.judge(cand)
        json.dump(cand, open(os.path.join(self.wdir(), "last_viarow.json"), "w"))
        ok, why = self.accept(j0, j1, o, cand)
        if not ok and not o["--kverify"]:
            # a re-lay of a zone is kept when nothing gets worse (the exact judge's violations and opens do not grow)
            v0, v1 = len(j0["viol"]), len(j1["viol"])
            u0, u1 = sum(j0["opens"].values()), sum(j1["opens"].values())
            ok, why = v1 <= v0 and u1 <= u0, "re-lay: viol %d -> %d, opens %d -> %d" % (v0, v1, u0, u1)
        if ok:
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore %s\nafter  %s" % (why, self.line(j0), self.line(j1))
        return head + "\nREJECTED (%s): %s\n(candidate in last_viarow.json)" % (why, self.line(j1))

    def splan(self, a):
        """coupled multi-net spine search (I124, pnr/spineplan.py)."""
        import spineplan as SP
        import importlib
        import corridor as CO
        importlib.reload(CO); importlib.reload(SP)
        pos, o = opts(a, flags=("--dry", "--nokicad", "--force"))
        if o["--probe"]:
            nets = o["--probe"][0].split(",")
            pts = CO.parse_pts(o["--pts"][0])
            bx = tuple(float(x) for x in o["--box"][0].split(",")) if o["--box"] else (
                min(p[0] for p in pts) - 2, min(p[1] for p in pts) - 2, max(p[0] for p in pts) + 2, max(p[1] for p in pts) + 2)
            rip = o["--rip"][0].split(",") if o["--rip"] else None
            reg = tuple(float(x) for x in o["--region"][0].split(",")) if o["--region"] else None
            if o["--png"]:
                SP.probe_png(self.R, self.cur, nets, o["--layer"][0], bx, o["--png"][0], pts=pts, rip=rip, region=reg)
            return "\n".join(SP.probe(self.R, self.cur, nets, o["--layer"][0], pts, bx,
                                       float(o["--step"][0]) if o["--step"] else 0.05, rip, reg))
        if not pos:
            return "splan TOPO.json [--top k] [--dry] [--nokicad] [--save f] | splan --probe A,B --layer L --pts ..."
        T = json.load(open(pos[0]))
        out = []
        t = time.time()
        ranked, base = SP.plan(self.R, self.cur, T, log=out.append)
        feas = [r for r in ranked if r[1]]
        out.append("%d topologies, %d feasible (%.0fs)" % (len(ranked), len(feas), time.time() - t))
        if o["--dry"] or not feas:
            return "\n".join(out + ([] if feas else ["no feasible topology (see the over-capacity segments above)"]))
        top = int(o["--top"][0]) if o["--top"] else 3
        best = None
        for sc, ok, topo, plans, rep, i in feas[:top]:
            t1 = time.time()
            cand, rrep = SP.realise(self, copy.deepcopy(plans), T, base, log=out.append)
            ok2, why, (j1, k1) = SP.gate(self, cand, kicad=not o["--nokicad"])
            out += ["realise topology %d (%.0fs): %s" % (i, time.time() - t1, " ; ".join(rrep[-12:])),
                    "  %s -> %s | %s" % ("PASS" if ok2 else "reject", why, self.line(j1))]
            fn = os.path.join(self.wdir(), "splan_t%d.json" % i)
            json.dump(cand, open(fn, "w"))
            if ok2 and best is None:
                best = (i, cand, why)
        if best is None and not o["--force"]:
            return "\n".join(out + ["REJECTED: no realised topology passed the gate (candidates splan_t*.json)"])
        if best is None:
            return "\n".join(out)
        if o["--save"]:
            json.dump(best[1], open(o["--save"][0], "w"))
        self.set_cur(best[1])
        return "\n".join(out + ["KEPT topology %d (%s)" % (best[0], best[2])])

    def cplan(self, a):
        """joint layer / topology re-plan of every signal net in a box (pnr/clusterplan.py, I102)."""
        import clusterplan as CP
        import importlib
        importlib.reload(CP)
        pos, o = opts(a)
        if not pos:
            return "cplan BOX|cK [--grow mm] [--fix a,b] [--rounds 8] [--budget s] [--seed k] (see help)"
        box = tuple(self.box(pos[0], float(o["--grow"][0]) if o["--grow"] else 0.0))
        keep = [n for x in o["--fix"] for n in x.split(",")] if o["--fix"] else None
        j0 = self.judge()
        t = time.time()
        cand, lines, info = CP.plan(self, box, rounds=int(o["--rounds"][0]) if o["--rounds"] else 8,
                                    budget=float(o["--budget"][0]) if o["--budget"] else 1800.0,
                                    seed=int(o["--seed"][0]) if o["--seed"] else 0, keep=keep, log=lambda s: None)
        j1 = self.judge(cand)
        ok, why = self.accept(j0, j1, o, cand)
        head = "cplan %s (%.0fs)\n%s" % (",".join("%g" % x for x in box), time.time() - t, "\n".join(lines[-12:]))
        json.dump(cand, open(os.path.join(self.wdir(), "last_cplan.json"), "w"))
        if ok:
            self.set_cur(cand)
            return head + "\nKEPT (%s)\nbefore %s\nafter  %s" % (why, self.line(j0), self.line(j1))
        return head + "\nREJECTED (%s): %s\n(candidate in last_cplan.json; --force or --loose to take it)" % (why, self.line(j1))

    def stitch(self, a):
        """pour islands: for each stranded fill group of a pour net (fill model), a stitching via of the net where
        that group's fill (eroded by the via radius + margin) lies over the main group's fill on another layer; each
        via is checked with the exact judge (no new violation) before it is kept."""
        import numpy as np
        from scipy import ndimage
        import pourfix, geomcheck
        pos, o = opts(a)
        net = pos[0] if pos else sorted(self.zone)[0]
        mx = int(o["--max"][0]) if o["--max"] else 50
        margin = float(o["--margin"][0]) if o["--margin"] else 0.05
        M = pourfix.make_model(self.R, self.su)
        fr = pourfix.predict(self.R, self.su, self.cur, M)
        r = fr.nets.get(net)
        if r is None or not r.stranded:
            return "no stranded %s fill groups predicted" % net
        s = fr.raster.step
        k = max(1, int(math.ceil((self.R.VIA_D / 2 + margin) / s)))

        def glob_mask(G):
            out = {}
            for layer, cs in G.cells.items():
                if (net, layer) not in fr.labels or not len(cs):
                    continue
                i0, j0, lab = fr.labels[(net, layer)]
                m = ndimage.binary_erosion(np.isin(lab, list(cs)), iterations=k, border_value=0)
                if m.any():
                    out[layer] = (i0, j0, m)
            return out
        groups = r.groups
        masks = [glob_mask(G) for G in groups]
        par = list(range(len(groups)))

        def f(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        new = copy.deepcopy(self.cur)
        j0 = self.judge()
        lines = []
        added = 0
        pairs = [(a_, b_) for a_ in range(len(groups)) for b_ in range(len(groups)) if a_ != b_]
        # bigger groups first: join each group to anything already joined to the main group, else to any other
        pairs.sort(key=lambda p: (f(p[0]) == f(p[1]), -(groups[p[0]].area + groups[p[1]].area)))
        for gA, gB in pairs:
            if added >= mx or f(gA) == f(gB):
                continue
            gm, main, G = masks[gA], masks[gB], groups[gA]
            cands = []
            for la, (ia, ja, ma) in gm.items():
                for lb, (ib, jb, mb) in main.items():
                    if lb == la:
                        continue
                    # overlap on the global raster
                    I0, J0 = max(ia, ib), max(ja, jb)
                    I1, J1 = min(ia + ma.shape[0], ib + mb.shape[0]), min(ja + ma.shape[1], jb + mb.shape[1])
                    if I1 <= I0 or J1 <= J0:
                        continue
                    ov = ma[I0 - ia:I1 - ia, J0 - ja:J1 - ja] & mb[I0 - ib:I1 - ib, J0 - jb:J1 - jb]
                    if not ov.any():
                        continue
                    dt = ndimage.distance_transform_edt(ov)
                    order = np.argsort(-dt, axis=None)[:40]
                    for idx in order:
                        ii, jj = np.unravel_index(idx, ov.shape)
                        if not ov[ii, jj]:
                            break
                        x = fr.raster.x0 + (J0 + jj + 0.5) * s
                        y = fr.raster.y0 + (I0 + ii + 0.5) * s
                        cands.append((float(dt[ii, jj]), round(x, 3), round(y, 3)))
            cands.sort(key=lambda c: -c[0])
            ok = None
            for _, x, y in cands[:40]:
                v = dict(net=net, x=x, y=y, d=self.R.VIA_D, drill=self.R.VIA_DRILL)
                trial = dict(segments=new["segments"], vias=new["vias"] + [v])
                import exactroute as X
                bad = X.local_check(self.R, trial, {net}, (x - 1, y - 1, x + 1, y + 1))
                bad = [b for b in bad if math.dist((b[3], b[4]), (x, y)) < self.R.VIA_D / 2 + 0.5]
                if not bad:
                    ok = v
                    break
            if ok:
                new["vias"].append(ok); added += 1
                par[f(gA)] = f(gB)
                lines.append("  groups %d+%d (%s / %s): via at %s" % (gA, gB, G.pads[:2], groups[gB].pads[:2], fmt((ok["x"], ok["y"]))))
        comps = collections.defaultdict(list)
        for k in range(len(groups)):
            comps[f(k)].append(k)
        for c in comps.values():
            if f(0) != f(c[0]):
                lines.append("  still apart: groups %s (%s, %.1f mm2, at %s)" % (c, groups[c[0]].pads[:3], sum(groups[k].area for k in c),
                                                                       groups[c[0]].pt))
        if added:
            self.set_cur(new)
        j1 = self.judge()
        fr2 = pourfix.predict(self.R, self.su, self.cur, M)
        return "stitch %s: %d stranded groups, %d vias added; predicted unconnected %d -> %d\n%s\nbefore %s\nafter  %s" % (
            net, len(r.stranded), added, r.unconnected, fr2.nets[net].unconnected, "\n".join(lines), self.line(j0), self.line(j1))

    def net_box(self, n, grow=1.0):
        gs = [LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"]) for s in self.cur["segments"] if s["net"] == n]
        gs += [Point(v["x"], v["y"]) for v in self.cur["vias"] if v["net"] == n] + [p["poly"] for p in self.pads_of[n]]
        b = shapely.union_all(gs).bounds
        return [b[0] - grow, b[1] - grow, b[2] + grow, b[3] + grow]

    def gap_box(self, n, grow=1.5, cap=10.0):
        """the box around the closest gap between two islands of net n (+grow), at most cap mm a side (memory: a
        whole-net window on a big board took > 2 GB)."""
        import exactroute as X
        from shapely.ops import nearest_points
        ss = [s for s in self.cur["segments"] if s["net"] == n]
        vv = [v for v in self.cur["vias"] if v["net"] == n]
        isl = [I for I in X.islands(self.R, n, ss, vv) if I.pads or I.vias]
        geo = []
        for I in isl:
            gs = [LineString([s["a"], s["b"]]) if s["a"] != s["b"] else Point(s["a"]) for s in I.segs]
            gs += [Point(v["x"], v["y"]) for v in I.vias] + [p["poly"] for p in I.pads]
            geo.append(shapely.union_all(gs))
        best = None
        for i in range(len(geo)):
            for k in range(i + 1, len(geo)):
                d = geo[i].distance(geo[k])
                if best is None or d < best[0]:
                    best = (d, i, k)
        if best is None:
            return self.net_box(n, grow)
        p, q = nearest_points(geo[best[1]], geo[best[2]])
        b = [min(p.x, q.x) - grow, min(p.y, q.y) - grow, max(p.x, q.x) + grow, max(p.y, q.y) + grow]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hw, hh = min(cap, b[2] - b[0]) / 2, min(cap, b[3] - b[1]) / 2
        return [cx - hw, cy - hh, cx + hw, cy + hh]

    def joins(self, a):
        """for every open signal net: a window over the net's bbox (+grow), the solver re-joins it (keep-best)."""
        pos, o = opts(a)
        solver = o["--solver"][0] if o["--solver"] else "tactic_fu"
        grow = float(o["--grow"][0]) if o["--grow"] else 1.0
        budget = o["--budget"][0] if o["--budget"] else "90"
        j0 = self.judge()
        nets = pos or sorted(j0["opens"])
        lines = []
        for n in nets:
            if n not in self.judge()["opens"]:
                continue
            b = self.gap_box(n, grow)
            ns = [n]
            if o["--others"]:          # let the neighbours move too: other signal nets with copper in the box
                B = shapely.box(*b)
                ln = collections.Counter()
                for s in self.cur["segments"]:
                    if s["net"] != n and s["net"] not in self.zone and s["a"] != s["b"]:
                        G = LineString([s["a"], s["b"]])
                        if G.intersects(B):
                            ln[s["net"]] += G.intersection(B).length
                ns += [m for m, _ in ln.most_common(int(o["--others"][0]))]
            r = self.repair([",".join("%.3f" % v for v in b), "--nets", ",".join(ns), "--solver", solver, "--budget", budget] +
                            [f for f in ("--strict", "--loose", "--kverify") if o[f]])
            lines.append("  %s %s: %s" % (n, "KEPT" if "\nKEPT" in r else "-", r.splitlines()[0].split(": window ")[-1][:110]))
        j1 = self.judge()
        return "joins %s over %d nets\n%s\nbefore %s\nafter  %s" % (solver, len(lines), "\n".join(lines), self.line(j0), self.line(j1))

    def edit(self, cmd, a):
        pos, o = opts(a)
        new = copy.deepcopy(self.cur)
        j0 = self.judge()
        if cmd == "delete":
            ds = sorted({int(x[1:]) for x in pos if x[0] == "s"}, reverse=True)
            dv = sorted({int(x[1:]) for x in pos if x[0] == "v"}, reverse=True)
            for k in ds:
                del new["segments"][k]
            for k in dv:
                del new["vias"][k]
        elif cmd == "addseg":
            n, L = pos[0], pos[1]
            w = float(o["--w"][0]) if o["--w"] else min([s["w"] for s in self.cur["segments"] if s["net"] == n] or [self.R.DEFAULT_W])
            pa, pb = P(pos[2]), P(pos[3])
            new["segments"].append(dict(net=n, layer=L, w=w, a=[round(pa[0], 6), round(pa[1], 6)], b=[round(pb[0], 6), round(pb[1], 6)]))
        elif cmd == "addvia":
            n = pos[0]; p = P(pos[1])
            new["vias"].append(dict(net=n, x=p[0], y=p[1], d=self.R.VIA_D, drill=self.R.VIA_DRILL))
        elif cmd == "setw":
            w = float(pos[0])
            for x in pos[1:]:
                new["segments"][int(x[1:])]["w"] = w
        elif cmd == "movevia":
            k = int(pos[0][1:]); p = P(pos[1])
            v = new["vias"][k]
            old = (v["x"], v["y"])
            v["x"], v["y"] = p
            for s in new["segments"]:
                if s["net"] == v["net"]:
                    for e in ("a", "b"):
                        if math.dist(s[e], old) < 1e-4:
                            s[e] = [p[0], p[1]]
        self.set_cur(new)
        j1 = self.judge()
        return "%s done\nbefore %s\nafter  %s%s" % (cmd, self.line(j0), self.line(j1),
                                                   "" if j1["score"] <= j0["score"] else "\n(worse: `undo` to revert)")

    # ------------------------------------------------------------------ keep
    def snap(self, a, quiet=False):
        name = a[0]
        json.dump(self.cur, open(os.path.join(self.wdir("snaps"), name + ".json"), "w"))
        j = self.judge()
        idx = os.path.join(self.wdir("snaps"), "index.json")
        d = json.load(open(idx)) if os.path.exists(idx) else {}
        d[name] = dict(line=self.line(j), score=j["score"], time=time.strftime("%H:%M:%S"), kicad=self.kicad_cached())
        json.dump(d, open(idx, "w"), indent=1)
        return "snapshot %s: %s" % (name, self.line(j))

    def restore(self, a):
        self.set_cur(json.load(open(os.path.join(self.wdir("snaps"), a[0] + ".json"))))
        return "restored %s: %s" % (a[0], self.line(self.judge()))

    def snaps(self, a):
        idx = os.path.join(self.wdir("snaps"), "index.json")
        d = json.load(open(idx)) if os.path.exists(idx) else {}
        out = ["%s %s %s | KiCad %s" % (k, v["time"], v["line"], v.get("kicad")) for k, v in d.items()]
        for f in sorted(os.listdir(self.wdir("snaps"))):
            if f.endswith(".json") and f[:-5] not in d and f != "index.json" and not f.endswith(".info.json"):
                out.append("%s (file only)" % f[:-5])
        return "\n".join(out)

    def do_undo(self, a):
        if not self.undo:
            return "nothing to undo"
        self.cur = self.undo.pop()
        self.save_cur()
        return "undone: " + self.line(self.judge())

    def export(self, a):
        json.dump(self.cur, open(a[0], "w"))
        return "wrote %s (%d segments %d vias)" % (a[0], len(self.cur["segments"]), len(self.cur["vias"]))

    def showlog(self, a):
        n = int(a[0]) if a else 20
        return "".join(open(os.path.join(self.wdir(), "session.log"), encoding="utf-8").readlines()[-n:])


S = Session()
MUTATE = {"vshift", "splan", "corridor", "viarow", "replan", "stitch", "winrepair", "joins", "sweep", "take", "setw", "repair", "wclose", "ripnet", "compact", "stage", "delete", "addseg", "addvia", "movevia", "undo", "restore"}


def handle(argv, readonly=False):
    if not argv or argv[0] == "help":
        return HELP
    if readonly:                     # answered by the server's listener thread while a command may run: no state change
        try:
            if argv[0] == "sessions":
                return "\n".join(sorted(os.listdir(WORKROOT))) if os.path.isdir(WORKROOT) else "none"
            if S.name is None:
                return "no session"
            return dict(log=S.showlog, snaps=S.snaps, jobs=S.jobs_cmd)[argv[0]](argv[1:])
        except Exception:
            return "ERROR " + traceback.format_exc().strip().splitlines()[-1]
    cmd, a = argv[0], argv[1:]
    t = time.time()
    try:
        if cmd == "load":
            pos, o = opts(a)
            res = S.load(pos[0], (o["--name"] or [None])[0], (o["--board"] or [None])[0], (o["--setup"] or [None])[0])
        elif cmd == "open":
            res = S.open(a[0])
        elif cmd == "sessions":
            res = "\n".join(sorted(os.listdir(WORKROOT))) if os.path.isdir(WORKROOT) else "none"
        elif S.name is None:
            return "no session (load SRC or open NAME)"
        else:
            f = dict(status=S.status, kicad=S.kicad, clusters=S.clusters_cmd, render=S.render, items=S.items, net=S.net,
                     pour=S.pour, vsites=S.vsites, repair=S.repair, win=S.win_open, w=S.w, wclose=S.win_close,
                     ripnet=S.ripnet, compact=S.compact, stage=S.stage, snap=S.snap, restore=S.restore, snaps=S.snaps,
                     undo=S.do_undo, export=S.export, log=S.showlog, jobs=S.jobs_cmd, take=S.take, sweep=S.sweep, joins=S.joins, winrepair=S.winrepair, stitch=S.stitch,
                     replan=S.replan, cplan=S.cplan, vshift=S.vshift, corridor=S.corridor, viarow=S.viarow, splan=S.splan, strict=S.strict_cmd).get(cmd)
            if cmd in ("delete", "addseg", "addvia", "movevia", "setw"):
                res = S.edit(cmd, a)
            elif cmd == "pyx":
                # (I105) run a research script inside the session: globals S (the session), ARGS, OUT (list of lines
                # to return); the script must change S.cur only through S.set_cur(...) after its own acceptance test
                import io, contextlib
                g_ = dict(S=S, ARGS=a[1:], OUT=[], __name__="__pyx__", __file__=os.path.abspath(a[0]))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(open(a[0], encoding="utf-8").read(), a[0], "exec"), g_)
                res = buf.getvalue() + "\n".join(g_["OUT"])
            elif f is None:
                return "unknown command %r\n%s" % (cmd, HELP)
            else:
                res = f(a)
    except Exception:
        res = "ERROR " + traceback.format_exc().strip().splitlines()[-1]
        traceback.print_exc()
    if S.name and cmd not in ("log", "help"):
        last = [l for l in res.strip().splitlines() if l.strip()]
        summ = " || ".join(last[:1] + last[-2:]) if len(last) > 1 else (last[0] if last else "")
        S.log("%s %5.0fs | %s | %s" % (time.strftime("%H:%M:%S"), time.time() - t, " ".join(argv)[:300], summ[:400]))
    return res
