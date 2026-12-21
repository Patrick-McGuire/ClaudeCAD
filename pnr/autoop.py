"""autoop.py - I122: the auto-operator.  A diagnosis-driven dispatcher that finishes a nearly legal board unattended.

Given a board's copper (route.json) and its remaining KiCad items, it
  1. CLASSIFIES each item (KiCad drc.json + the exact judge + the fill model):
       crossing      tracks_crossing / shorting_items
       clearance     clearance and the other copper-geometry errors
       starved       starved_thermal (a pad spoke that does not reach the zone fill)
       pour_island   an unconnected item of a pour / plane net (zone-zone, a pad or copper the fill misses)
       budget_open   a signal open with a legal own-net path right now
       sealed_open   a signal open whose one side is a bare pad (no copper) that cannot get out
       channel_open  a signal open blocked by >= 3 other signal nets (a corridor short of lanes)
       long_open     a signal open whose gap is long (> LONG_MM) or that has no cheaper class
       other         anything else (still tried with the generic window / re-plan attempts)
  2. dispatches a PLAYBOOK (class -> ordered tool attempts, every parameter derived from the geometry: boxes from
     the item and the net's islands, net lists from the copper in the box, via-slot chains from the pad row, spines
     from the gap) over the toolbox tools (pnr/toolbox/session.py, in-process): repair (compact / tactic_fu windows),
     closeopens' exact join / unrouted oracle / kspoke / padvia / kstitch / kbridge, replan (depth 3-5, --rip),
     cplan (escape box), vshift (slot shift, via-into-own-pad moves), corridor (dry-run capacity -> bundle re-lay),
     stitch, unwall (the signal track that walls a pour island re-routed);
  3. COMPOUND attempts: a tool's candidate is first followed up (nets it opened re-joined by the exact engine /
     unrouted oracle; new exact violations repaired by small windows; after its KiCad run the pour pieces it split are
     stitched / bridged from KiCad's own fill) and only then gated - operators kept steps like "replan + re-join the
     net it cut + two pour straps" (I112) that no single tool call passes;
  4. GATES every attempt: exact violations and exact signal opens never grow, KiCad errors never grow, parity_new
     never grows, KiCad items strictly drop (human-identical errors excused);
  5. BUDGETS: wall seconds per item and overall; every attempt (tool, parameters, exact / pour / KiCad numbers,
     verdict, reason, time) is logged to attempts.jsonl so a failure says what was tried and why it lost.

  python pnr/autoop.py BOARD ROUTE.json --setup SETUP.json [--out DIR] [--budget S] [--item-budget S]
                       [--save FILE] [--only CLASS,..] [--skip TOOL,..] [--kicad-timeout S]

Out (default <PNR_WORK>/runs/autoop/<board>): best.json (kept copper), drc_best.json, attempts.jsonl, log.txt,
summary.json, toolbox/ (the in-process session's work dir).  Read only for everything else; flow.py is untouched.
"""
import argparse, collections, copy, hashlib, importlib.util, json, math, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "toolbox")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import paths  # noqa: E402

import shapely  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

LONG_MM = 6.0          # gap length above which an open is a long open
CHANNEL_K = 3          # blocker nets from which a blocked open is a channel-capacity open
KFILLS_S = 300         # s: KiCad fill dump timeout
CROSS = {"tracks_crossing", "shorting_items"}
CLEAR = {"clearance", "hole_clearance", "copper_edge_clearance", "hole_to_hole", "track_dangling", "via_dangling",
         "annular_width", "solder_mask_bridge"}


def md5(o):
    return hashlib.md5(json.dumps(o, sort_keys=True).encode()).hexdigest()


def cu(rt):
    return dict(segments=rt["segments"], vias=rt["vias"])


_NET = re.compile(r"\[([^\]]*)\]")


def nets_of(desc):
    return _NET.findall(desc)


# ============================================================================================ KiCad judge (timeouts)
class KJudge:
    """checkpoint.kicad_judge (stripped board copy + apply + zone refill + DRC with parity), with a timeout on every
    KiCad call (fill dumps and DRC have hung), cached by copper hash; optional KiCad fill dump of the pour nets."""

    def __init__(self, board, out, human, pour_nets, timeout=900.0, log=print):
        self.board, self.out, self.human, self.pour_nets = board, out, human, sorted(pour_nets)
        self.timeout, self.log = timeout, log
        self.cache = {}
        self.n = 0
        self.t = 0.0
        man = paths.manifest_entry(board)
        self.pcb_name = man["pcb"]
        spec = importlib.util.spec_from_file_location("kstrip", os.path.join(HERE, "kicad", "strip.py"))
        self.ks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ks)

    def __call__(self, rt, fills=False):
        import flow
        key = md5(cu(rt))
        c = self.cache.get(key)
        if c is not None and (c.get("_fills") is not None or not fills or not self.pour_nets):
            return c
        d = os.path.join(self.out, "kj")
        bdir = os.path.join(d, "board")
        shutil.rmtree(bdir, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        t = time.time()
        shutil.copytree(paths.board_dir(self.board), bdir)
        pcb = os.path.join(bdir, self.pcb_name)
        res, _, _ = self.ks.strip(open(pcb, "rb").read())
        open(pcb, "wb").write(res)
        fn = os.path.join(d, "route.json")
        json.dump(cu(rt), open(fn, "w"))
        kp = paths.kicad_python()
        try:
            r = subprocess.run([kp, os.path.join(HERE, "kicad", "apply.py"), pcb, fn, pcb], capture_output=True,
                               text=True, timeout=self.timeout)
            if r.returncode:
                raise RuntimeError("apply.py failed: %s" % (r.stdout + r.stderr)[-300:])
            dj = os.path.join(d, "drc.json")
            if os.path.exists(dj):
                os.remove(dj)
            subprocess.run([paths.kicad_cli(), "pcb", "drc", "--schematic-parity", "--format",
                            "json", "--severity-error", "--severity-warning", "-o", dj, pcb], capture_output=True,
                           text=True, timeout=self.timeout)
            drc = json.load(open(dj))
        except subprocess.TimeoutExpired:
            self.log("  KiCad judge TIMEOUT (%ds)" % self.timeout)
            shutil.rmtree(bdir, ignore_errors=True)
            return None
        sd = flow.summarize_drc(drc, self.human)
        sd["_drc"] = drc
        sd["_fills"] = c.get("_fills") if c else None
        if fills and self.pour_nets and sd["_fills"] is None:
            ff = os.path.join(d, "fills.json")
            try:
                if os.path.exists(ff):
                    os.remove(ff)
                subprocess.run([kp, os.path.join(HERE, "kicad", "kfills_nets.py"), pcb, ff] + self.pour_nets,
                               capture_output=True, timeout=KFILLS_S)
                sd["_fills"] = json.load(open(ff))
            except Exception as e:      # noqa: BLE001
                self.log("  kfills failed: %r" % (e,))
                sd["_fills"] = {}
        shutil.rmtree(bdir, ignore_errors=True)
        self.n += 1
        self.t += time.time() - t
        self.cache[key] = sd
        return sd


def kitems(sd):
    return sd["errors"] + sd["unconnected"] + sd.get("parity_new", 0)


def kline(sd):
    return "%d/%d%s" % (sd["errors"], sd["unconnected"], "+p%d" % sd["parity_new"] if sd.get("parity_new") else "")


# ============================================================================================ items + classes
def kicad_items(drc, human):
    """the KiCad items that count (non-human errors, every unconnected item): [dict(kind, type, nets, pts, descs, key)]"""
    import flow
    hv = collections.Counter(flow.vkey(v) for v in (human or {}).get("violations", []) if v["severity"] == "error")
    out = []
    for v in drc.get("violations", []):
        if v["severity"] != "error":
            continue
        k = flow.vkey(v)
        if hv[k] > 0:
            hv[k] -= 1
            continue
        its = v["items"]
        out.append(dict(kind="error", type=v["type"], nets=sorted({n for i in its for n in nets_of(i["description"])}),
                        pts=[(i["pos"]["x"], i["pos"]["y"]) for i in its], descs=[i["description"] for i in its],
                        key=k, description=v.get("description", "")))
    for u in drc.get("unconnected_items", []):
        its = u["items"]
        out.append(dict(kind="unconnected", type="unconnected", nets=sorted({n for i in its for n in nets_of(i["description"])}),
                        pts=[(i["pos"]["x"], i["pos"]["y"]) for i in its], descs=[i["description"] for i in its],
                        key=("unconnected", tuple(sorted(i["description"] for i in its)))))
    return out


def ikey(it):
    return json.dumps(it["key"], default=str)


# ============================================================================================ the operator
class AutoOp:
    def __init__(self, a):
        import session as TS
        import pourfix, exactroute as X
        self.a = a
        self.board = a.board
        self.out = a.out or paths.runs("autoop", a.board)
        os.makedirs(self.out, exist_ok=True)
        self.logf = open(os.path.join(self.out, "log.txt"), "a", buffering=1, encoding="utf-8")
        self.attf = open(os.path.join(self.out, "attempts.jsonl"), "a", buffering=1, encoding="utf-8")
        TS.WORKROOT = os.path.join(self.out, "toolbox")
        self.S = S = TS.Session()
        self.t0 = time.time()
        r = S.load(os.path.abspath(a.route), name="autoop", board=a.board, setup=os.path.abspath(a.setup))
        self.log(r.splitlines()[0])
        self.R = S.R
        self.X = X
        self.sig = X.signal_nets(self.R)
        self.zone = pourfix.zone_nets(S.su)
        pn = set(S.su.get("pour_nets", {}) or {}) | set(S.su.get("planes", {}) or {}) | set(self.zone)
        self.kj = KJudge(a.board, self.out, S.human, pn, timeout=a.kicad_timeout, log=self.log)
        self.skip = set(a.skip.split(",")) if a.skip else set()
        self.only = set(a.only.split(",")) if a.only else None
        self.records = []
        self.closed = []          # (item desc, class, tool, time)
        self.gave_up = {}
        self.done_attempts = set()

    # ------------------------------------------------------------------ util
    def log(self, s):
        line = "[%6.0fs] %s" % (time.time() - self.t0, s)
        print(line, flush=True)
        self.logf.write(line + "\n")

    def left(self):
        return self.a.budget - (time.time() - self.t0)

    def ex(self, rt):
        j = self.S.judge(cu(rt))
        return dict(viol=len(j["viol"]), opens=sum(j["opens"].values()), open_nets=dict(j["opens"]),
                    neck=len(j["neck"]), vset={(v[0], v[1], v[2], round(v[3], 2), round(v[4], 2)) for v in j["viol"]})

    def pour(self, rt):
        try:
            return self.S.pour_score(cu(rt))
        except Exception:     # noqa: BLE001
            return None

    def keep(self, rt, sd, rec):
        self.cur, self.sd = cu(copy.deepcopy(rt)), sd
        self.S.cur = dict(self.cur)
        self.S.save_cur()
        self.S._judge_cache = None
        json.dump(self.cur, open(os.path.join(self.out, "best.json"), "w"))
        json.dump(sd["_drc"], open(os.path.join(self.out, "drc_best.json"), "w"))
        if self.a.save:
            json.dump(self.cur, open(self.a.save, "w"))

    def record(self, **kw):
        kw["t"] = round(time.time() - self.t0, 1)
        self.records.append(kw)
        self.attf.write(json.dumps(kw, default=str) + "\n")

    # ------------------------------------------------------------------ tool wrapper: a toolbox command as a
    # candidate generator (the command runs with --force on the current copper; the copper it leaves is the candidate;
    # the session copper is restored)
    def tool(self, args, base=None):
        S = self.S
        base = cu(base or self.cur)
        S.cur = copy.deepcopy(base)
        S._judge_cache = None
        f = dict(repair=S.repair, replan=S.replan, cplan=S.cplan, vshift=S.vshift, corridor=S.corridor,
                 viarow=S.viarow, stitch=S.stitch, compact=S.compact, joins=S.joins)[args[0]]
        try:
            out = f(args[1:] + ([] if args[0] in ("stitch",) else ["--force"]))
        except Exception as e:      # noqa: BLE001
            import traceback
            out = "ERROR %r\n%s" % (e, traceback.format_exc()[-600:])
        cand = cu(S.cur)
        S.cur = copy.deepcopy(base)
        S._judge_cache = None
        return cand, out

    # ------------------------------------------------------------------ geometry helpers
    def islands(self, rt, n):
        import unrouted
        return unrouted._isl(self.R, rt, n)

    def isl_geom(self, I):
        X = self.X
        return shapely.union_all([p["poly"] for p in I.pads] + [X._geom(s).buffer(s["w"] / 2) for s in I.segs] +
                                 [Point(v["x"], v["y"]).buffer(v["d"] / 2) for v in I.vias])

    def gap(self, rt, n):
        """nearest points between the net's two closest islands -> (dist, p, q, iA, iB, islands)"""
        isl = self.islands(rt, n)
        if len(isl) < 2:
            return None
        geo = [self.isl_geom(I) for I in isl]
        best = None
        for i in range(len(geo)):
            for k in range(i + 1, len(geo)):
                d = geo[i].distance(geo[k])
                if best is None or d < best[0]:
                    best = (d, i, k)
        p, q = shapely.ops.nearest_points(geo[best[1]], geo[best[2]])
        return best[0], (p.x, p.y), (q.x, q.y), best[1], best[2], isl

    def box_str(self, b):
        return ",".join("%.3f" % v for v in b)

    def sig_nets_in(self, rt, box, exclude=()):
        B = shapely.box(*box)
        ln = collections.Counter()
        for s in rt["segments"]:
            n = s["net"]
            if n in exclude or not n or not self.sig(n):
                continue
            g = self.X._geom(s)
            if g.intersects(B):
                ln[n] += max(g.intersection(B).length, 0.05)
        for v in rt["vias"]:
            if v["net"] not in exclude and v["net"] and self.sig(v["net"]) and B.contains(Point(v["x"], v["y"])):
                ln[v["net"]] += 0.3
        return [n for n, _ in ln.most_common()]

    def bare_pad(self, I):
        """an island that is a lone pad (no own copper, or a stub shorter than 0.3 mm)"""
        if len(I.pads) != 1 or I.vias:
            return None
        if sum(math.dist(s["a"], s["b"]) for s in I.segs) > 0.3:
            return None
        return I.pads[0]

    # ------------------------------------------------------------------ classify
    def classify(self, it):
        import closeopens as C
        rt = self.cur
        if it["kind"] == "error":
            if it["type"] in CROSS:
                cls = "crossing"
            elif it["type"] == "starved_thermal":
                cls = "starved"
            elif it["type"] in CLEAR:
                cls = "clearance"
            else:
                cls = "other"
            xs = [p[0] for p in it["pts"]]; ys = [p[1] for p in it["pts"]]
            return dict(cls=cls, box=[min(xs), min(ys), max(xs), max(ys)],
                        nets=[n for n in it["nets"] if n and self.sig(n)], detail=it["type"])
        n = it["nets"][0] if it["nets"] else None
        xs = [p[0] for p in it["pts"]]; ys = [p[1] for p in it["pts"]]
        box = [min(xs), min(ys), max(xs), max(ys)]
        if n is None or not self.sig(n):
            zz = sum(1 for d in it["descs"] if d.startswith("Zone"))
            return dict(cls="pour_island", net=n, box=box, detail="%d zone items" % zz)
        g = self.gap(rt, n)
        if g is None:
            return dict(cls="other", net=n, box=box, detail="exact model: one island (KiCad join rule differs)")
        d, p, q, ia, ib, isl = g
        dcls, det = C._diag_signal(self.R, rt, n, self.sig, lambda s: None)
        blockers = re.findall(r"'([^']+)'", det)
        bare = [self.bare_pad(isl[ia]), self.bare_pad(isl[ib])]
        info = dict(net=n, box=[min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])], gap=round(d, 3),
                    p=p, q=q, diag=dcls, detail=det, blockers=blockers,
                    bare=[(b["ref"], str(b["num"]), b["X"], b["Y"]) for b in bare if b is not None])
        if dcls == "budget":
            info["cls"] = "budget_open"
        elif info["bare"] and d <= LONG_MM * 2:
            info["cls"] = "sealed_open"
        elif len(blockers) >= CHANNEL_K:
            info["cls"] = "channel_open"
        else:
            info["cls"] = "long_open"
        return info

    # ------------------------------------------------------------------ follow-ups (compound attempts)
    def rejoin(self, rt, nets, budget_s=900.0, deep=True):
        """re-join nets that are open in rt (exact engine, everything else fixed; then the unrouted replan oracle)"""
        import closeopens as C
        X = self.X
        t = time.time()
        rt = cu(copy.deepcopy(rt))
        done = []
        for n in nets:
            if time.time() - t > budget_s:
                break
            w = X.net_width(self.R, rt, n)
            try:
                ok = X.connect(self.R, rt, n, w, None, X.Work(), lambda s: None)
            except Exception:      # noqa: BLE001
                ok = False
            if not ok:
                try:
                    rt2 = C._unrouted_one(self.R, self.S.su, rt, n, lambda s: None, budget_min=max(0.5, min(3.0 if deep else 1.0, (budget_s - (time.time() - t)) / 60)))
                    ok = rt2 is not rt
                    if ok:
                        rt = cu(rt2)
                except Exception:      # noqa: BLE001
                    ok = False
            if not ok and deep and time.time() - t < budget_s - 60:
                # cascade: the opened net re-planned one level (its blockers re-joined in turn), kept only when the
                # net closes and no other net opens
                e0 = self.ex(rt)
                c, out = self.tool(["replan", n, "--depth", "2", "--rip", "auto", "--budget",
                                    str(int(min(400, budget_s - (time.time() - t))))], base=rt)
                e1 = self.ex(c)
                if (e1["open_nets"].get(n, 0) < e0["open_nets"].get(n, 0) and e1["opens"] < e0["opens"]
                        and e1["viol"] <= e0["viol"]):
                    rt, ok = c, True
            if ok:
                done.append(n)
        return rt, done

    def fix_viol(self, rt, e0, budget_s=180.0):
        """new exact violations (not in e0's set): small tactic_fu / compact windows around them"""
        t = time.time()
        e = self.ex(rt)
        new = [v for v in e["vset"] if v not in e0["vset"]]
        if not new:
            return rt, 0
        pts = [(v[3], v[4]) for v in new]
        # group points within 1.5 mm
        groups = []
        for p in pts:
            for g in groups:
                if any(math.dist(p, r) < 1.5 for r in g):
                    g.append(p); break
            else:
                groups.append([p])
        fixed = 0
        for g in groups[:6]:
            if time.time() - t > budget_s:
                break
            xs = [p[0] for p in g]; ys = [p[1] for p in g]
            for solver, grow in (("compact", 0.6), ("tactic_fu", 1.0), ("tactic_fu", 2.0)):
                b = [min(xs) - grow, min(ys) - grow, max(xs) + grow, max(ys) + grow]
                c, out = self.tool(["repair", self.box_str(b), "--solver", solver, "--budget", "45"], base=rt)
                e1 = self.ex(c)
                if e1["viol"] < self.ex(rt)["viol"] and e1["opens"] <= self.ex(rt)["opens"]:
                    rt = c; fixed += 1
                    break
        return rt, fixed

    def followup(self, cand, e0, tag, target=None):
        """exact follow-ups of a candidate: nets it opened (and the target net, when the tool only made room for it)
        are re-joined, new violations get small windows"""
        notes = []
        e1 = self.ex(cand)
        opened = [n for n, k in e1["open_nets"].items() if k > e0["open_nets"].get(n, 0)]
        if target and e1["open_nets"].get(target, 0) >= e0["open_nets"].get(target, 0) and target not in opened:
            # the tool only made room: one cheap exact join of the target (no cascade: that is the playbook's job)
            cand, done = self.rejoin(cand, [target], budget_s=90.0, deep=False)
            notes.append("target join -> %s" % bool(done))
            e1 = self.ex(cand)
            opened = [n for n in opened if n != target]
        if opened:
            # the replan cascade only when the candidate closed its target (else a cheap exact re-join)
            hit = target is None or e1["open_nets"].get(target, 0) < e0["open_nets"].get(target, 0)
            cand, done = self.rejoin(cand, opened, budget_s=900.0 if hit else 120.0, deep=hit)
            notes.append("rejoin %s -> %s" % (opened, done))
        e1 = self.ex(cand)
        if e1["viol"] > e0["viol"]:
            cand, k = self.fix_viol(cand, e0)
            notes.append("viol windows fixed %d" % k)
        return cand, notes

    def pour_followup(self, cand, sd, budget_s=1800.0, max_tries=14):
        """KiCad-driven pour repair of a candidate whose KiCad report has more pour items than the kept copper:
        kspoke / padvia / kstitch / kbridge from KiCad's own fill, each step KiCad-judged on the candidate.
        -> (cand, sd)"""
        import closeopens as C
        t = time.time()
        base_pour = self.pour_items(self.sd)
        tries = 0
        while time.time() - t < budget_s and tries < max_tries:
            cur_pour = self.pour_items(sd)
            if cur_pour <= base_pour:
                break
            if sd.get("_fills") is None and self.kj.pour_nets:
                sd = self.kj(cand, fills=True) or sd
            cands = []
            try:
                cands += [(lab, segs, vias) for lab, segs, vias, g in C.kfill_cands(self.R, self.S.su, cand, sd.get("_fills") or {}, lambda s: None)][:4]
            except Exception:      # noqa: BLE001
                pass
            try:
                cands += [(lab, segs, vias) for lab, rank, segs, vias, g in C.pad_via_cands(self.R, self.S.su, cand, lambda s: None)][:4]
            except Exception:      # noqa: BLE001
                pass
            try:
                cands += [(lab, segs, vias) for lab, segs, vias, g in C.kbridge_cands(self.R, self.S.su, cand, sd.get("_fills") or {}, lambda s: None)][:6]
            except Exception:      # noqa: BLE001
                pass
            improved = False
            e0 = self.ex(cand)
            for lab, segs, vias in cands:
                if time.time() - t > budget_s or tries >= max_tries:
                    break
                if segs is None:
                    c2 = cu(vias)
                else:
                    c2 = dict(segments=cand["segments"] + segs, vias=cand["vias"] + vias)
                e2 = self.ex(c2)
                if e2["viol"] > e0["viol"] or e2["opens"] > e0["opens"]:
                    continue
                tries += 1
                sd2 = self.kj(c2, fills=True)
                if sd2 is None:
                    continue
                if kitems(sd2) < kitems(sd) and sd2["errors"] <= sd["errors"]:
                    self.log("    pour follow-up %s: KiCad %s -> %s" % (lab, kline(sd), kline(sd2)))
                    cand, sd = c2, sd2
                    improved = True
                    break
            if not improved:
                break
        return cand, sd

    def pour_items(self, sd):
        n = 0
        for u in sd["_drc"].get("unconnected_items", []):
            ns = {x for i in u["items"] for x in nets_of(i["description"])}
            if any(not self.sig(x) for x in ns if x):
                n += 1
        n += sum(1 for v in sd["_drc"].get("violations", []) if v["severity"] == "error" and v["type"] == "starved_thermal")
        return n

    # ------------------------------------------------------------------ the gate
    def attempt(self, item, info, tool, label, gen, target_net=None, follow=True, pour_follow=True):
        """gen() -> candidate copper (or None / list of candidates).  Follow-ups, pre-gate (exact), KiCad gate."""
        t = time.time()
        e0 = self.ex(self.cur)
        p0 = self.pour(self.cur)
        rec = dict(item=item["descs"][:2], type=item["type"], cls=info["cls"], tool=tool, label=label)
        try:
            cands = gen()
        except Exception as e:      # noqa: BLE001
            import traceback
            rec.update(verdict="error", why=repr(e), tb=traceback.format_exc()[-400:], time_s=round(time.time() - t, 1))
            self.record(**rec); self.log("  %s %s: ERROR %r" % (tool, label, e))
            return False
        if cands is None:
            cands = []
        if isinstance(cands, dict):
            cands = [cands]
        if not cands:
            rec.update(verdict="no candidate", time_s=round(time.time() - t, 1))
            self.record(**rec); self.log("  %s %s: no candidate" % (tool, label))
            return False
        best_rej = None
        for ci, cand in enumerate(cands):
            if self.left() < 0:
                break
            cand = cu(cand)
            if md5(cand) == md5(self.cur):
                best_rej = best_rej or "no change"
                self.record(**dict(rec, cand=ci, verdict="no change", time_s=round(time.time() - t, 1)))
                self.log("  %s %s#%d: no change (the tool found nothing it could take)" % (tool, label, ci))
                continue
            notes = []
            if follow:
                cand, notes = self.followup(cand, e0, label, target_net)
            e1 = self.ex(cand)
            r = dict(rec, cand=ci, exact="%d/%d -> %d/%d" % (e0["viol"], e0["opens"], e1["viol"], e1["opens"]),
                     follow=notes)
            if target_net and e1["open_nets"].get(target_net, 0) >= e0["open_nets"].get(target_net, 0):
                r.update(verdict="pre-reject", why="target %s still open (exact)" % target_net, time_s=round(time.time() - t, 1))
                self.record(**r); best_rej = r["why"]
                self.log("  %s %s#%d: target still open, exact %s %s" % (tool, label, ci, r["exact"], notes))
                continue
            if e1["viol"] > e0["viol"] or e1["opens"] > e0["opens"] or e1["neck"] > e0["neck"]:
                r.update(verdict="pre-reject", why="exact grows (viol/opens/neck %d/%d/%d -> %d/%d/%d)" % (
                    e0["viol"], e0["opens"], e0["neck"], e1["viol"], e1["opens"], e1["neck"]), time_s=round(time.time() - t, 1))
                self.record(**r); best_rej = r["why"]
                self.log("  %s %s#%d: %s %s" % (tool, label, ci, r["why"], notes))
                continue
            p1 = self.pour(cand)
            r["pour"] = "%s -> %s" % (p0, p1)
            sd = self.kj(cand, fills=False)
            if sd is None:
                r.update(verdict="kicad timeout", time_s=round(time.time() - t, 1)); self.record(**r); continue
            kl = kline(sd)
            if pour_follow and kitems(sd) >= kitems(self.sd) and self.pour_items(sd) > self.pour_items(self.sd):
                cand2, sd2 = self.pour_followup(cand, sd)
                if sd2 is not sd:
                    r["follow"] = notes + ["pour %s -> %s" % (kl, kline(sd2))]
                    cand, sd = cand2, sd2
            ok = (kitems(sd) < kitems(self.sd) and sd["errors"] <= self.sd["errors"]
                  and sd.get("parity_new", 0) <= self.sd.get("parity_new", 0))
            r.update(kicad="%s -> %s" % (kline(self.sd), kline(sd)), verdict="KEPT" if ok else "kicad-reject",
                     time_s=round(time.time() - t, 1))
            self.record(**r)
            self.log("  %s %s#%d: exact %s, pour %s, KiCad %s -> %s: %s %s" % (
                tool, label, ci, r["exact"], r["pour"], kline(self.sd), kline(sd), "KEPT" if ok else "reject", r["follow"]))
            if ok:
                self.keep(cand, sd, r)
                return True
            best_rej = "KiCad %s" % kline(sd)
        return False

    # ------------------------------------------------------------------ playbook
    def playbook(self, item, info):
        """-> [(tool, label, gen, target_net, follow)] in order"""
        c = info["cls"]
        P = []
        if c in ("crossing", "clearance", "other") and item["kind"] == "error":
            b = info["box"]
            nets = info["nets"]
            if c == "clearance":
                for g in (0.6, 1.2):
                    bb = [b[0] - g, b[1] - g, b[2] + g, b[3] + g]
                    P.append(("repair", "compact g%.1f" % g, self._repair(bb, "compact", nets, 60), None, False))
            for g, bud in ((0.8, 90), (1.6, 150), (3.0, 240)):
                bb = [b[0] - g, b[1] - g, b[2] + g, b[3] + g]
                P.append(("repair", "tactic_fu g%.1f" % g, self._repair(bb, "tactic_fu", None, bud), None, True))
            for n in nets[:2]:
                for depth in (3, 4):
                    P.append(("replan", "%s d%d viol" % (n, depth), self._replan([n], depth, "viol", 900), None, True))
            bb = [b[0] - 1.5, b[1] - 1.5, b[2] + 1.5, b[3] + 1.5]
            P.append(("cplan", "box g1.5", self._cplan(bb, 900), None, True))
        elif c == "starved":
            P.append(("kspoke", "spokes", self._kspoke(item), None, False))
            P.append(("padvia", "pad vias", self._padvia(), None, False))
            P.append(("kbridge", "bridges", self._kbridge(0), None, False))
        elif c == "pour_island":
            P.append(("padvia", "pad vias", self._padvia(), None, False))
            P.append(("kstitch", "KiCad-fill stitch", self._kstitch(), None, False))
            P.append(("stitch", "fill-model stitch", self._stitch(info), None, False))
            P.append(("kbridge", "bridges", self._kbridge(0), None, False))
            P.append(("kbridge", "push bridges", self._kbridge(2), None, False))
            P.append(("unwall", "walling nets windows", self._unwall(item, info), None, True))
            P.append(("unwall", "walling nets replan", self._unwall_replan(item, info), None, True))
        else:
            n = info["net"]
            gb = info["box"]
            if c == "budget_open":
                P.append(("join", "exact join", self._join(n), n, False))
            P.append(("join", "unrouted oracle", self._oracle(n, 3.0), n, True))
            if c == "sealed_open":
                P.append(("pocket", "via into own pad (neighbours)", self._pocket(n, info), n, True))
                P.append(("vshift", "via-slot shift", self._vshift(n, info), n, True))
                P.append(("vshift+replan", "slot shift, then re-plan the head net's far side",
                          self._then_replan(n, self._vshift(n, info), 900), n, True))
            for g, bud in ((1.5, 120), (3.0, 240)):
                if info["gap"] > LONG_MM:
                    break         # a long gap does not fit a window (I096-I113: always rejected, 6-18 min each)
                bb = [gb[0] - g, gb[1] - g, gb[2] + g, gb[3] + g]
                P.append(("repair", "tactic_fu gap g%.1f" % g, self._repair(bb, "tactic_fu", [n] + info["blockers"][:4], bud), n, True))
            if c in ("channel_open", "long_open", "sealed_open"):
                P.append(("corridor", "auto spine", self._corridor(n, info), n, True))
            P.append(("replan", "%s d3" % n, self._replan([n], 3, "auto", 900), n, True))
            P.append(("replan", "%s d5 rip all" % n, self._replan([n], 5, "all", 2400), n, True))
            P.append(("replan", "%s+blockers d3" % n, self._replan([n] + info["blockers"][:2], 3, "auto", 1200), n, True))
            if info.get("bare"):
                ref, num, x, y = info["bare"][0]
                for g in (1.2, 2.0):
                    bb = [x - g, y - g, x + g, y + g]
                    P.append(("cplan", "escape box g%.1f" % g, self._cplan_escape(n, info, bb, 1200), n, True))
            else:
                bb = [gb[0] - 1.5, gb[1] - 1.5, gb[2] + 1.5, gb[3] + 1.5]
                P.append(("cplan", "gap box g1.5", self._cplan(bb, 1200), n, True))
        return P

    # ------------------------------------------------------------------ attempt generators
    def _repair(self, box, solver, nets, budget):
        def g():
            if (box[2] - box[0]) * (box[3] - box[1]) > 150:
                return None
            args = ["repair", self.box_str(box), "--solver", solver, "--budget", str(budget)]
            if nets:
                args += ["--nets", ",".join(nets)]
            c, out = self.tool(args)
            return c if "\nKEPT" in out else None
        return g

    def _replan(self, nets, depth, rip, budget):
        def g():
            c, out = self.tool(["replan", ",".join(nets), "--depth", str(depth), "--rip", rip,
                                "--budget", str(int(min(budget, max(60, self.item_left())))), "--pour"])
            if out.startswith("ERROR"):
                raise RuntimeError(out[:300])
            return c
        return g

    def _then_replan(self, n, gen0, budget):
        """compound: a room-making tool (slot shift / pocket) whose candidates stay exactly clean, then a re-plan of
        the head net on that copper (the exact engine alone cannot lay a long far side through a full corridor)"""
        def g():
            e0 = self.ex(self.cur)
            base = []
            for c in (gen0() or [])[:4]:
                c, _ = self.fix_viol(c, e0, budget_s=120.0)
                if self.ex(c)["viol"] <= e0["viol"]:
                    base.append(c)
                if len(base) >= 2:
                    break
            out = []
            for c in base:
                r, o = self.tool(["replan", n, "--depth", "3", "--rip", "auto", "--budget",
                                  str(int(min(budget, max(60, self.item_left() / 2)))), "--pour"], base=c)
                out.append(r)
            return out
        return g

    def _cplan(self, box, budget):
        def g():
            if (box[2] - box[0]) * (box[3] - box[1]) > 150:
                return None
            c, out = self.tool(["cplan", self.box_str(box), "--rounds", "4", "--budget",
                                str(int(min(budget, max(60, self.item_left()))))])
            if out.startswith("ERROR"):
                raise RuntimeError(out[:300])
            return c
        return g

    def _cplan_escape(self, n, info, box, budget):
        """I113 lesson: route the long stub first, then plan only the escape box.  The stub: the net's far island
        joined (exact engine, other signal nets soft) to the escape box border; then cplan on the box."""
        def g():
            rt = self.stub_first(n, info, box)
            if rt is None:
                rt = self.cur
            c, out = self.tool(["cplan", self.box_str(box), "--rounds", "4", "--budget",
                                str(int(min(budget, max(60, self.item_left()))))], base=rt)
            return c
        return g

    def stub_first(self, n, info, box):
        """route a dangling stub of n from its far island to just outside the escape box (an exact route to a
        temporary pad-less target: a short own-net track at the box border nearest the far island, re-joined by the
        exact engine), so the escape plan only has to join it inside the box.  -> route or None"""
        X = self.X
        rt = cu(copy.deepcopy(self.cur))
        g = self.gap(rt, n)
        if g is None:
            return None
        d, p, q, ia, ib, isl = g
        if d < 2.0:
            return None
        bx = shapely.box(*box)
        # which end is inside the box: the bare pad's side
        inside, outside = (p, q) if bx.buffer(0.2).contains(Point(p)) else (q, p)
        # target: a point on the box border along inside->outside, on a layer the far island has
        line = LineString([inside, outside])
        hit = line.intersection(bx.exterior)
        if hit.is_empty:
            return None
        tp = hit if hit.geom_type == "Point" else list(hit.geoms)[0]
        far = isl[ib] if math.dist(q, outside) < 1e-6 else isl[ia]
        lay = sorted({s["layer"] for s in far.segs}) or [self.R.g.layers[0]]
        w = X.net_width(self.R, rt, n)
        for L in lay:
            stub = dict(net=n, layer=L, w=w, a=[round(tp.x, 4), round(tp.y, 4)], b=[round(tp.x + 0.001, 4), round(tp.y, 4)])
            # legality of the stub point itself
            trial = dict(segments=rt["segments"] + [stub], vias=rt["vias"])
            if X.local_check(self.R, trial, {n}, (tp.x - 0.5, tp.y - 0.5, tp.x + 0.5, tp.y + 0.5)):
                continue
            return trial          # cplan's rip_box keeps the copper outside the box; the stub end is its port
        return None

    def _join(self, n):
        def g():
            rt = cu(copy.deepcopy(self.cur))
            X = self.X
            if X.connect(self.R, rt, n, X.net_width(self.R, rt, n), None, X.Work(), lambda s: None):
                return rt
            return None
        return g

    def _oracle(self, n, mins):
        def g():
            import closeopens as C
            rt = C._unrouted_one(self.R, self.S.su, self.cur, n, lambda s: None, budget_min=mins)
            return None if rt is self.cur else rt
        return g

    def _kspoke(self, item):
        def g():
            import closeopens as C, fillmodel
            st = C.starved_items(self.sd["_drc"], self.S.human)
            model = fillmodel.FillModel(self.R.g.bd, pair_len="kicad")
            out = []
            for s in st:
                if any(abs(s[2] - p[0]) < 0.05 and abs(s[3] - p[1]) < 0.05 for p in item["pts"]) or len(st) == 1:
                    out += C.spoke_cands(self.R, self.S.su, self.cur, s, model)[:3]
            return out
        return g

    def _padvia(self):
        def g():
            import closeopens as C
            cs = C.pad_via_cands(self.R, self.S.su, self.cur, lambda s: None)
            return [dict(segments=self.cur["segments"] + segs, vias=self.cur["vias"] + vias) for lab, rank, segs, vias, _ in cs][:6]
        return g

    def _fills(self):
        sd = self.sd
        if sd.get("_fills") is None:
            sd2 = self.kj(self.cur, fills=True)
            if sd2 is not None:
                sd["_fills"] = sd2.get("_fills")
        return sd.get("_fills") or {}

    def _kstitch(self):
        def g():
            import closeopens as C
            cs = C.kfill_cands(self.R, self.S.su, self.cur, self._fills(), lambda s: None)
            return [dict(segments=self.cur["segments"] + segs, vias=self.cur["vias"] + vias) for lab, segs, vias, _ in cs][:6]
        return g

    def _kbridge(self, push):
        def g():
            import closeopens as C
            cs = C.kbridge_cands(self.R, self.S.su, self.cur, self._fills(), lambda s: None, push=push)
            out = []
            for lab, segs, vias, _ in cs[:6]:
                out.append(cu(vias) if segs is None else dict(segments=self.cur["segments"] + segs, vias=self.cur["vias"] + vias))
            return out
        return g

    def _stitch(self, info):
        def g():
            n = info.get("net")
            if not n or n not in self.zone:
                return None
            c, out = self.tool(["stitch", n, "--max", "3"])
            return c
        return g

    def walling_nets(self, item, r=0.8):
        pts = item["pts"]
        ln = collections.Counter()
        for s in self.cur["segments"]:
            if not s["net"] or not self.sig(s["net"]):
                continue
            g = self.X._geom(s)
            for p in pts:
                d = g.distance(Point(p))
                if d < r + 1.5:
                    ln[s["net"]] += 1.0 / (0.1 + d)
        return [n for n, _ in ln.most_common(4)]

    def _unwall(self, item, info):
        """a pour island walled by signal copper: windows around the item points with the walling nets movable,
        the KiCad gate (with the pour guard of the follow-up) decides"""
        def g():
            nets = self.walling_nets(item)
            if not nets:
                return None
            out = []
            for p in item["pts"][:2]:
                for gr in (1.0, 2.0):
                    bb = [p[0] - gr, p[1] - gr, p[0] + gr, p[1] + gr]
                    c, o = self.tool(["repair", self.box_str(bb), "--solver", "tactic_fu", "--budget", "90",
                                      "--nets", ",".join(nets[:3])])
                    if md5(c) != md5(self.cur):
                        out.append(c)
            return out
        return g

    def _unwall_replan(self, item, info):
        def g():
            nets = self.walling_nets(item)
            out = []
            for n in nets[:2]:
                p = item["pts"][0]
                c, o = self.tool(["replan", n, "--rip", "box:%s" % self.box_str([p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1]),
                                  "--depth", "2", "--budget", "600", "--pour"])
                if md5(c) != md5(self.cur):
                    out.append(c)
            return out
        return g

    def row_pads(self, pad):
        """the pads of the same footprint in the same row as pad (same X or same Y within 0.05), sorted, with axis"""
        R = self.R
        fp = [p for p in R.g.pads if p.get("ref") == pad["ref"] and p["kind"] == "smd" and p["layers"]]
        rows = []
        for ax in (0, 1):
            k = "Y" if ax == 0 else "X"
            row = [p for p in fp if abs(p[k] - pad[k]) < 0.05]
            if len(row) >= 3:
                row.sort(key=lambda p: p["X" if ax == 0 else "Y"])
                rows.append((ax, row))
        return rows

    def via_of_pad(self, rt, p, rmax=1.6):
        best = None
        for v in rt["vias"]:
            if v["net"] == p["net"]:
                d = math.hypot(v["x"] - p["X"], v["y"] - p["Y"])
                if d <= rmax and (best is None or d < best[0]):
                    best = (d, (v["x"], v["y"]))
        return best and best[1]

    def _pocket(self, n, info):
        """via into own pad: a neighbour net's dog-bone via near the sealed pad moved into its own pad (legal site
        snap), freeing the sealed pad's exit; the open net is then joined by the follow-up / an exact join.  Singles
        first, then the two nearest together."""
        def g():
            import viashift as VS
            ref, num, x, y = info["bare"][0]
            out = []
            near = []
            for v in self.cur["vias"]:
                m = v["net"]
                if m == n or not m or not self.sig(m):
                    continue
                d = math.hypot(v["x"] - x, v["y"] - y)
                if d > 1.6:
                    continue
                pads = [p for p in VS.smd_pads(self.R, m) if math.hypot(p["X"] - v["x"], p["Y"] - v["y"]) < 1.5]
                if pads:
                    p = min(pads, key=lambda p: math.hypot(p["X"] - v["x"], p["Y"] - v["y"]))
                    near.append((d, m, (v["x"], v["y"]), (p["X"], p["Y"])))
            near.sort()
            sets = [[a] for a in near[:4]] + ([near[:2]] if len(near) >= 2 else [])
            for st in sets:
                args = ["vshift"]
                for d, m, o, pc in st:
                    args += ["--move", "%s@%.4f,%.4f:%.4f,%.4f" % (m, o[0], o[1], pc[0], pc[1])]
                args += ["--snap", "0.35"]
                c, o_ = self.tool(args)
                if md5(c) == md5(self.cur):
                    continue
                rt = cu(copy.deepcopy(c))
                X = self.X
                try:
                    X.connect(self.R, rt, n, X.net_width(self.R, rt, n), None, X.Work(), lambda s: None)
                except Exception:      # noqa: BLE001
                    pass
                out.append(rt)
            return out
        return g

    def _vshift(self, n, info):
        """via-slot shift along the sealed pad's row: [n, n1, .., nk] (k = 1..3, both directions), the last net's via
        takes the next slot along the row (snapped to a legal site); the sealed pad gets n1's old slot."""
        def g():
            import viashift as VS
            ref, num, x, y = info["bare"][0]
            pad = [p for p in self.R.g.pads if p.get("ref") == ref and str(p.get("num")) == num][0]
            out = []
            for ax, row in self.row_pads(pad):
                i0 = row.index(pad)
                for sgn in (1, -1):
                    chain, vias = [n], []
                    k = i0
                    while len(chain) < 4:
                        k += sgn
                        if k < 0 or k >= len(row):
                            break
                        q = row[k]
                        if not q["net"] or not self.sig(q["net"]):
                            break
                        v = self.via_of_pad(self.cur, q)
                        if v is None:
                            break
                        chain.append(q["net"]); vias.append((v, q))
                        # end slot: the last via shifted by one pad pitch along the row
                        pitch = (row[k]["X"] - row[k - sgn]["X"], row[k]["Y"] - row[k - sgn]["Y"])
                        end = (v[0] + pitch[0], v[1] + pitch[1])
                        c, o_ = self.tool(["vshift", ",".join(chain), "--end", "%.4f,%.4f" % end, "--pad",
                                           "%s-%s" % (ref, num), "--snap", "0.4"])
                        if md5(c) != md5(self.cur):
                            out.append(c)
                        if len(out) >= 6:
                            return out
            return out
        return g

    def _corridor(self, n, info):
        """auto spine between the gap ends (two octilinear legs, both bend orders), on each layer the blockers use
        there; nets = the open net + the blockers whose copper runs along the spine; dry run first (capacity), the
        lay only when the dry run says the lanes fit"""
        def g():
            p, q = info["p"], info["q"]
            dx, dy = q[0] - p[0], q[1] - p[1]
            m = min(abs(dx), abs(dy))
            sx, sy = math.copysign(1, dx), math.copysign(1, dy)
            spines = []
            if abs(dx) >= abs(dy):
                spines.append([p, (p[0] + sx * m, p[1] + sy * m), q])
                spines.append([p, (q[0] - sx * m, p[1]), q])
            else:
                spines.append([p, (p[0] + sx * m, p[1] + sy * m), q])
                spines.append([p, (p[0], q[1] - sy * m), q])
            out = []
            for sp in spines:
                sp = [pt for k, pt in enumerate(sp) if k == 0 or math.dist(pt, sp[k - 1]) > 0.05]
                if len(sp) < 2:
                    continue
                band = LineString(sp).buffer(1.0)
                bylayer = collections.defaultdict(collections.Counter)
                for s in self.cur["segments"]:
                    if s["net"] and s["net"] != n and self.sig(s["net"]):
                        G = self.X._geom(s)
                        if G.intersects(band):
                            bylayer[s["layer"]][s["net"]] += G.intersection(band).length
                for L, cnt in sorted(bylayer.items(), key=lambda kv: -sum(kv[1].values()))[:2]:
                    nets = [n] + [m for m, l in cnt.most_common(4) if l > 0.5]
                    spine = " ".join("%.4f,%.4f" % pt for pt in sp)
                    S = self.S
                    S.cur = copy.deepcopy(self.cur); S._judge_cache = None
                    try:
                        dry = S.corridor([",".join(nets), "--layer", L, "--spine", spine, "--order", "auto", "--dry"])
                    except Exception as e:      # noqa: BLE001
                        dry = "ERROR %r" % e
                    S.cur = copy.deepcopy(self.cur); S._judge_cache = None
                    self.log("    corridor dry %s on %s: %s" % (nets, L, " | ".join(l for l in dry.splitlines() if "holds" in l or "INTRUDES" in l or "ERROR" in l)[:300]))
                    if "too many" in dry or "ERROR" in dry:
                        continue
                    c, o_ = self.tool(["corridor", ",".join(nets), "--layer", L, "--spine", spine, "--order", "auto", "--fit"])
                    if md5(c) != md5(self.cur):
                        out.append(c)
            return out
        return g

    # ------------------------------------------------------------------ the loop
    def item_left(self):
        return min(self.left(), self.item_deadline - time.time())

    def run(self):
        a = self.a
        self.cur = cu(self.S.cur)
        sd = self.kj(self.cur, fills=False)
        if sd is None:
            raise SystemExit("KiCad judge timed out on the start copper")
        self.sd = sd
        self.keep(self.cur, sd, None)
        self.start = dict(kicad=kline(sd), items=kitems(sd), exact=self.ex(self.cur))
        self.log("start: KiCad %s (%d items); exact viol %d opens %d" % (kline(sd), kitems(sd), self.start["exact"]["viol"],
                                                                     self.start["exact"]["opens"]))
        if a.classify:
            for it in kicad_items(self.sd["_drc"], self.S.human):
                info = self.classify(it)
                self.log("ITEM %s %s | %s" % (it["type"], " / ".join(it["descs"][:2]), {x: info[x] for x in info if x not in ("p", "q")}))
                for tool, label, gen, tnet, follow in self.playbook(it, info):
                    self.log("   playbook: %s %s" % (tool, label))
            return self.sd
        tried = collections.Counter()
        while kitems(self.sd) > 0 and self.left() > 0:
            items = kicad_items(self.sd["_drc"], self.S.human)
            # classify; skip items whose class was given up on (same key)
            infos = []
            for it in items:
                k = ikey(it)
                if self.gave_up.get(k, (None, 0))[1] >= (2 if self.a.pass2 else 1):
                    continue
                try:
                    info = self.classify(it)
                except Exception as e:      # noqa: BLE001
                    info = dict(cls="other", box=[p for p in it["pts"][0]] * 2, nets=it["nets"], detail="classify error %r" % e)
                if self.only and info["cls"] not in self.only:
                    continue
                infos.append((it, info))
            if not infos:
                self.log("no item left to try (all given up)")
                break
            order = {"crossing": 0, "clearance": 1, "starved": 2, "other": 3, "pour_island": 4, "budget_open": 5,
                     "sealed_open": 6, "channel_open": 7, "long_open": 8}
            infos.sort(key=lambda x: (tried[ikey(x[0])], order.get(x[1]["cls"], 9)))
            it, info = infos[0]
            k = ikey(it)
            tried[k] += 1
            self.log("ITEM %s %s | class %s | %s" % (it["type"], " / ".join(d[:60] for d in it["descs"][:2]), info["cls"],
                                                   {x: info[x] for x in ("net", "gap", "diag", "blockers", "bare", "detail") if x in info}))
            self.record(event="item", item=it["descs"][:2], type=it["type"], info={x: info[x] for x in info if x not in ("p", "q")})
            self.item_deadline = time.time() + a.item_budget
            n0 = kitems(self.sd)
            closed = False
            pb = self.playbook(it, info)
            if k in self.gave_up:
                # pass 2: only the long-range tools (deepest re-plan first), each with the whole item budget
                pb = sorted([x for x in pb if x[0] in ("replan", "cplan")],
                            key=lambda x: (0 if "d5" in x[1] else 1 if "blockers" in x[1] else 2 if x[0] == "cplan" else 3))
                self.log(" pass 2: %s" % [x[1] for x in pb])
            for tool, label, gen, tnet, follow in pb:
                if tool in self.skip or self.item_left() <= 0:
                    continue
                # the same attempt on the same copper is not run twice (item-independent tools: padvia, kstitch,
                # kbridge, stitch; the others carry their net / item points)
                ak = (md5(self.cur), tool, label, k in self.gave_up, tnet or "" if tool not in ("unwall", "kspoke") else
                      json.dumps([[round(c, 2) for c in p] for p in it["pts"]]))
                if ak in self.done_attempts:
                    self.log(" skip %s: %s (already tried on this copper)" % (tool, label))
                    continue
                self.done_attempts.add(ak)
                self.log(" try %s: %s" % (tool, label))
                if self.attempt(it, info, tool, label, gen, target_net=tnet, follow=follow):
                    still = any(ikey(x) == k for x in kicad_items(self.sd["_drc"], self.S.human))
                    self.closed.append(dict(item=it["descs"][:2], cls=info["cls"], tool=tool, label=label,
                                            closed_target=not still, kicad=kline(self.sd), t=round(time.time() - self.t0)))
                    self.log(" -> KEPT by %s (%s); KiCad now %s; target %s" % (tool, label, kline(self.sd),
                                                                              "closed" if not still else "still there"))
                    closed = True
                    break
            if not closed:
                self.gave_up[k] = (info["cls"], self.gave_up.get(k, (None, 0))[1] + 1)
                self.log(" -> item not closed (%s); giving up on it" % info["cls"])
            self.dump()
        self.dump(final=True)
        return self.sd

    def dump(self, final=False):
        d = dict(board=self.board, start=dict(kicad=self.start["kicad"], items=self.start["items"]),
                 now=dict(kicad=kline(self.sd), items=kitems(self.sd), legal=self.sd.get("legal")),
                 closed=self.closed, gave_up=[list(v) for v in self.gave_up.values()], wall_s=round(time.time() - self.t0),
                 kicad_judges=self.kj.n, kicad_s=round(self.kj.t), final=final,
                 attempts=collections.Counter("%s:%s" % (r.get("tool"), r.get("verdict")) for r in self.records if "tool" in r))
        json.dump(d, open(os.path.join(self.out, "summary.json"), "w"), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("board")
    ap.add_argument("route")
    ap.add_argument("--setup", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget", type=float, default=4 * 3600.0, help="overall wall seconds")
    ap.add_argument("--item-budget", type=float, default=5400.0, help="wall seconds per item")
    ap.add_argument("--kicad-timeout", type=float, default=900.0)
    ap.add_argument("--save", default=None, help="write the kept copper here after every keep")
    ap.add_argument("--only", default=None, help="only these classes")
    ap.add_argument("--skip", default=None, help="skip these tools")
    ap.add_argument("--pass2", action="store_true", help="a second pass over given-up items with the long-range tools")
    ap.add_argument("--classify", action="store_true", help="judge + classify + print the playbooks, no attempt")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, PYTHONHASHSEED="0")))
    op = AutoOp(a)
    sd = op.run()
    op.log("DONE: KiCad %s -> %s (%d -> %d items) in %.0fs; closed %s" % (
        op.start["kicad"], kline(sd), op.start["items"], kitems(sd), time.time() - op.t0,
        [(c["cls"], c["tool"], c["label"]) for c in op.closed]))


if __name__ == "__main__":
    main()
