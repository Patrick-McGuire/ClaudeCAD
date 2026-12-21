"""ClaudeCAD: talk to the PCB editor that is open right now, through KiCad's IPC API.

Run with KiCad 10's Python (it has the right protobuf/pynng wheels):
    "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe" kb.py <command> [args]

All coordinates are in mm, angles in degrees. Every edit is one undo step in KiCad ("Claude: ...").
Commands print JSON. Nothing here saves the board; the user saves.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))

from kipy import KiCad  # noqa: E402
from kipy.board_types import FootprintInstance, Pad, Track, Via, Zone, ArcTrack, BoardShape, BoardText  # noqa: E402
from kipy.geometry import Angle, Vector2  # noqa: E402
from kipy.proto.board.board_types_pb2 import BoardLayer  # noqa: E402
from kipy.proto.common.types import KIID  # noqa: E402
from kipy.util.units import from_mm, to_mm  # noqa: E402

KICAD_CLI = r"C:\Program Files\KiCad\10.0\bin\kicad-cli.exe"


# ---------------------------------------------------------------- connection
class WrongBoard(RuntimeError):
    pass


def check_board(b):
    """inside a Claude pane, refuse to act on any board but the pane's own. With two KiCads open only the first one
    serves the API, so a pane in the second would otherwise edit the first one's board."""
    want = os.environ.get("KICAD_CLAUDE_BOARD")
    if not want:
        return
    d = b.document
    got = os.path.join(d.project.path, d.board_filename)
    if os.path.normcase(os.path.normpath(got)) != os.path.normcase(os.path.normpath(want)):
        raise WrongBoard("KiCad's API serves %s, not this pane's board %s (another KiCad instance owns the API; "
                         "close it or use the main KiCad)" % (got, want))


def wait_flag(on):
    """tell the pane (yellow 'EDIT' box) that Claude is waiting for KiCad to stop being busy"""
    want = os.environ.get("KICAD_CLAUDE_BOARD")
    if not want:
        return
    p = os.path.join(os.path.dirname(want), ".claude_kicad", "claude_waiting")
    try:
        if on:
            with open(p, "w") as f:
                f.write(str(time.time()))
        elif os.path.exists(p):
            os.remove(p)
    except OSError:
        pass


def connect(wait_s=30):
    """KiCad refuses board requests while the user is mid-action or has an interactive tool (e.g. routing) active.
    Wait up to wait_s for it, showing the pane's yellow EDIT box meanwhile."""
    from kipy.proto.common.types import KiCadObjectType
    last = None
    t0 = time.time()
    waiting = False
    try:
        while True:
            try:
                k = KiCad()
                b = k.get_board()
                check_board(b)
                b.get_items(types=[KiCadObjectType.KOT_PCB_GROUP])  # gated like edits; get_board is not
                return k, b
            except WrongBoard:
                raise
            except Exception as e:  # ApiError / connection errors
                last = e
                msg = str(e).lower()
                if ("busy" in msg or "timed out" in msg) and time.time() - t0 < wait_s:
                    if not waiting:
                        waiting = True
                        wait_flag(True)
                    time.sleep(0.3)
                    continue
                if "busy" in msg:
                    raise RuntimeError("KiCad stayed busy for %d s (an interactive tool is probably active: the user "
                                       "can press Esc twice): %s" % (wait_s, last))
                raise
    finally:
        if waiting:
            wait_flag(False)


def retry(fn, *a, **kw):
    for i in range(30):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if "busy" in str(e).lower() and i < 29:
                time.sleep(0.3)
                continue
            raise


# ---------------------------------------------------------------- helpers
def layer_name(l):
    try:
        return BoardLayer.Name(l)[3:].replace("_", ".")
    except ValueError:
        return str(l)


def layer_id(name):
    n = name.strip()
    if not n.startswith("BL_"):
        n = "BL_" + n.replace(".", "_")
    return BoardLayer.Value(n)


def v2(x, y):
    return Vector2.from_xy(from_mm(x), from_mm(y))


def xy(v):
    return [round(to_mm(v.x), 4), round(to_mm(v.y), 4)]


def ref_of(fp):
    return fp.reference_field.text.value


def footprints(b):
    return {ref_of(f): f for f in b.get_footprints()}


def find_fp(b, ref):
    fps = footprints(b)
    if ref not in fps:
        raise SystemExit(json.dumps({"error": "no footprint %s" % ref}))
    return fps[ref]


def find_pad(b, spec):
    """'J4.1' -> pad"""
    ref, num = spec.rsplit(".", 1)
    fp = find_fp(b, ref)
    for p in fp.definition.pads:
        if p.number == num:
            return p
    raise SystemExit(json.dumps({"error": "no pad %s" % spec}))


def point(b, spec):
    """'x,y' in mm or 'REF.PAD'"""
    if "," in spec:
        x, y = (float(s) for s in spec.split(","))
        return v2(x, y), None
    p = find_pad(b, spec)
    return p.position, p.net


def describe(item, b=None):
    d = {"id": item.id.value, "type": type(item).__name__}
    if isinstance(item, FootprintInstance):
        d.update(ref=ref_of(item), value=item.value_field.text.value, pos=xy(item.position),
                 rot=round(item.orientation.degrees, 3), side="back" if item.layer == BoardLayer.BL_B_Cu else "front",
                 locked=item.locked)
    elif isinstance(item, Pad):
        d.update(pad=item.number, net=item.net.name, pos=xy(item.position))
        try:
            d["ref"] = ref_of(item.parent) if item.parent else None
        except Exception:
            pass
    elif isinstance(item, (Track, ArcTrack)):
        d.update(net=item.net.name, layer=layer_name(item.layer), start=xy(item.start), end=xy(item.end),
                 width=round(to_mm(item.width), 4))
    elif isinstance(item, Via):
        d.update(net=item.net.name, pos=xy(item.position), dia=round(to_mm(item.diameter), 4),
                 drill=round(to_mm(item.drill_diameter), 4))
    elif isinstance(item, Zone):
        d.update(net=item.net.name if item.net else "", name=item.name,
                 layers=[layer_name(l) for l in item.layers], priority=item.priority)
    elif isinstance(item, BoardShape):
        d.update(layer=layer_name(item.layer))
    elif isinstance(item, BoardText):
        d.update(text=item.value, layer=layer_name(item.layer), pos=xy(item.position))
    return d


def commit(b, label, fn):
    c = retry(b.begin_commit)
    try:
        out = fn()
    except Exception:
        b.drop_commit(c)
        raise
    retry(b.push_commit, c, "Claude: " + label)
    return out


# ---------------------------------------------------------------- commands
def cmd_status(a):
    k, b = connect()
    return {"kicad": str(k.get_version()), "board": b.name, "footprints": len(b.get_footprints()),
            "tracks": len(b.get_tracks()), "vias": len(b.get_vias()), "zones": len(b.get_zones()),
            "copper_layers": b.get_copper_layer_count(), "active_layer": layer_name(b.get_active_layer())}


def cmd_sel(a):
    k, b = connect()
    return [describe(i) for i in b.get_selection()]


def cmd_fp(a):
    k, b = connect()
    fp = find_fp(b, a.ref)
    d = describe(fp)
    d["pads"] = [{"pad": p.number, "net": p.net.name, "pos": xy(p.position)} for p in fp.definition.pads]
    d["footprint"] = str(fp.definition.id.name) if hasattr(fp.definition, "id") else ""
    return d


def cmd_list(a):
    k, b = connect()
    out = []
    for f in b.get_footprints():
        if a.match and a.match.lower() not in ref_of(f).lower() and a.match.lower() not in f.value_field.text.value.lower():
            continue
        out.append(describe(f))
    return sorted(out, key=lambda d: d["ref"])


def cmd_net(a):
    k, b = connect()
    nets = [n for n in b.get_nets() if n.name == a.name]
    if not nets:
        return {"error": "no net %s" % a.name}
    items = b.get_items_by_net(nets[0])
    return [describe(i) for i in items]


def cmd_nets(a):
    k, b = connect()
    return sorted(n.name for n in b.get_nets())


def cmd_move(a):
    k, b = connect()
    fp = find_fp(b, a.ref)
    if fp.locked and not a.force:
        return {"error": "%s is locked in KiCad; pass --force to move it anyway" % a.ref}
    if a.to:
        x, y = (float(s) for s in a.to.split(","))
        fp.position = v2(x, y)
    else:
        fp.position = Vector2.from_xy(fp.position.x + from_mm(a.dx), fp.position.y + from_mm(a.dy))
    if a.rot is not None:
        fp.orientation = Angle.from_degrees(a.rot)
    if a.drot:
        fp.orientation = Angle.from_degrees(fp.orientation.degrees + a.drot)
    commit(b, "move %s" % a.ref, lambda: b.update_items([fp]))
    return describe(find_fp(b, a.ref))


def cmd_flip(a):
    k, b = connect()
    fp = find_fp(b, a.ref)
    commit(b, "flip %s" % a.ref, lambda: b.flip_items([fp]))
    return describe(find_fp(b, a.ref))


def cmd_track(a):
    """polyline track: --path 'J4.1' '141,130' 'U9.2' ..."""
    k, b = connect()
    pts, net = [], None
    for s in a.path:
        p, n = point(b, s)
        pts.append(p)
        net = net or n
    if a.net:
        nn = [n for n in b.get_nets() if n.name == a.net]
        net = nn[0] if nn else net
    items = []
    for p0, p1 in zip(pts, pts[1:]):
        t = Track()
        t.start, t.end = p0, p1
        t.width = from_mm(a.width)
        t.layer = layer_id(a.layer)
        if net is not None:
            t.net = net
        items.append(t)
    made = commit(b, "track %s" % (net.name if net else ""), lambda: b.create_items(items))
    return [describe(i) for i in made]


def cmd_via(a):
    k, b = connect()
    p, net = point(b, a.at)
    if a.net:
        nn = [n for n in b.get_nets() if n.name == a.net]
        net = nn[0] if nn else net
    v = Via()
    v.position = p
    v.diameter = from_mm(a.dia)
    v.drill_diameter = from_mm(a.drill)
    if net is not None:
        v.net = net
    made = commit(b, "via", lambda: b.create_items([v]))
    return [describe(i) for i in made]


def cmd_delete(a):
    k, b = connect()
    ids = [KIID(value=i) for i in a.ids]
    found = b.get_items_by_id(ids)
    commit(b, "delete %d items" % len(found), lambda: b.remove_items_by_id(ids))
    return {"deleted": [describe(i) for i in found]}


def cmd_select(a):
    k, b = connect()
    items = []
    for r in a.refs:
        if "." in r and not r.replace(".", "").isdigit():
            items.append(find_pad(b, r))
        else:
            items.append(find_fp(b, r))
    retry(b.clear_selection)
    retry(b.add_to_selection, items)
    return [describe(i) for i in items]


def cmd_clear(a):
    k, b = connect()
    retry(b.clear_selection)
    return {"ok": True}


def cmd_refill(a):
    k, b = connect()
    retry(b.refill_zones)
    return {"ok": True, "zones": len(b.get_zones())}


def cmd_action(a):
    k, b = connect()
    return {"result": str(retry(k.run_action, a.name))}


def live_copy(b):
    """write the live (unsaved) board to a temp project next to copies of the real project files"""
    proj = b.get_project()
    src_dir = getattr(proj, "path", "") or ""
    tmp = tempfile.mkdtemp(prefix="kb_live_")
    name = os.path.splitext(b.name)[0]
    for ext in (".kicad_pro", ".kicad_dru"):
        s = os.path.join(src_dir, name + ext)
        if os.path.exists(s):
            shutil.copy(s, os.path.join(tmp, name + ext))
    for f in ("fp-lib-table", "sym-lib-table"):
        if os.path.exists(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), tmp)
    pcb = os.path.join(tmp, b.name)
    with open(pcb, "w", encoding="utf8") as f:
        f.write(b.get_as_string())
    return tmp, pcb, src_dir


def live_project_copy(b):
    """whole project (schematics, libs) in a temp dir with the live board written over the saved one"""
    proj = b.get_project()
    src = getattr(proj, "path", "") or ""
    tmp = tempfile.mkdtemp(prefix="kb_parity_")
    dst = os.path.join(tmp, os.path.basename(src))
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*-backups", ".claude_kicad", "jlcpcb", "*.lck",
                                                            "_autosave-*", ".git"))
    pcb = os.path.join(dst, b.name)
    with open(pcb, "w", encoding="utf8") as f:
        f.write(b.get_as_string())
    return dst, pcb, src


def cmd_drc(a):
    k, b = connect()
    tmp, pcb, src = live_project_copy(b) if a.parity else live_copy(b)
    rpt = os.path.join(tmp, "drc.json")
    env = dict(os.environ, KIPRJMOD=src)
    cmd = [KICAD_CLI, "pcb", "drc", "--format", "json", "--severity-all", "-o", rpt, pcb]
    if a.parity:
        cmd.insert(3, "--schematic-parity")
    subprocess.run(cmd, capture_output=True, text=True, env=env)
    d = json.load(open(rpt, encoding="utf8"))
    vio = d.get("violations", []) + d.get("unconnected_items", [])
    summary = {}
    for v in vio:
        summary[v.get("type")] = summary.get(v.get("type"), 0) + 1
    out = {"total": len(vio), "by_type": summary, "report": rpt}
    if a.full:
        out["violations"] = [{"type": v.get("type"), "severity": v.get("severity"), "desc": v.get("description"),
                              "items": [i.get("description") for i in v.get("items", [])],
                              "pos": [i.get("pos") for i in v.get("items", [])]} for v in vio]
    return out


def cmd_svg(a):
    """clean vector render of the live board (selected layers) -> svg path"""
    k, b = connect()
    tmp, pcb, src = live_copy(b)
    out = a.out or os.path.join(tmp, "board.svg")
    layers = a.layers or "F.Cu,B.Cu,F.Silkscreen,Edge.Cuts"
    env = dict(os.environ, KIPRJMOD=src)
    subprocess.run([KICAD_CLI, "pcb", "export", "svg", "--layers", layers, "--mode-single", "--fit-page-to-board",
                    "--exclude-drawing-sheet", "-o", out, pcb], capture_output=True, text=True, env=env)
    return {"svg": out}


def cmd_render(a):
    """3D render of the live board -> png path"""
    k, b = connect()
    tmp, pcb, src = live_copy(b)
    out = a.out or os.path.join(tmp, "render_%s.png" % a.side)
    env = dict(os.environ, KIPRJMOD=src)
    subprocess.run([KICAD_CLI, "pcb", "render", "--side", a.side, "-w", str(a.w), "-h", str(a.h),
                    "--zoom", str(a.zoom), "-o", out, pcb], capture_output=True, text=True, env=env)
    return {"png": out}


def cmd_py(a):
    """run a kipy snippet against the live board. Pre-bound: k (KiCad), b (Board), fps (ref->footprint),
    commit(label, fn), find_fp, find_pad, v2(x_mm, y_mm), xy(vec), from_mm, to_mm, Angle, Vector2, BoardLayer, KIID,
    describe(item), and the kipy board_types module as bt. Set `result` to return a value."""
    import io
    import kipy.board_types as bt
    from contextlib import redirect_stdout
    k, b = connect()
    g = dict(k=k, b=b, fps=footprints(b), commit=lambda label, fn: commit(b, label, fn), find_fp=lambda r: find_fp(b, r),
             find_pad=lambda s: find_pad(b, s), v2=v2, xy=xy, from_mm=from_mm, to_mm=to_mm, Angle=Angle,
             Vector2=Vector2, BoardLayer=BoardLayer, KIID=KIID, describe=describe, bt=bt, layer_id=layer_id,
             layer_name=layer_name, result=None)
    code = a.code if a.code else sys.stdin.read()
    out = io.StringIO()
    with redirect_stdout(out):
        exec(compile(code, "<kicad_python>", "exec"), g)
    return {"stdout": out.getvalue(), "result": g.get("result")}


def cmd_shot(a):
    import shot
    return {"png": shot.capture(a.out, a.title)}


# ---------------------------------------------------------------- autorouter (offline engine in pnr/)
def cmd_autoroute(a):
    """start the PnR engine on a copy of a board: the live board (written with its project to a temp folder; the
    user's files are not touched) or --board FILE.  Runs detached; poll with autoroute-status."""
    import autoroute
    if a.board:
        pcb = a.board
    else:
        k, b = connect()
        tmp, pcb, src = live_project_copy(b)
    job = autoroute.start(pcb, a.out, finish_min=a.finish_min, seed=a.seed, iters=a.iters, sets=a.set)
    return {"started": True, "out": job["out"], "pid": job["pid"], "board_copy": pcb,
            "next": "autoroute-status %s (kicad_autoroute_status); the routed board copy lands in <out>/board" % job["out"]}


def cmd_autoroute_status(a):
    import autoroute
    return autoroute.status(a.out)


def cmd_autoroute_apply(a):
    """add a finished job's tracks and vias to the LIVE board as one undo step (EXPERIMENTAL; nothing is saved).
    The engine routes from scratch, so a board that still has tracks / vias needs replace=true (deletes them in the
    same undo step).  dry_run (default) only reports what would change.  Refill zones afterwards."""
    import autoroute
    r = autoroute.load_route(a.out)
    k, b = connect()
    nets = {n.name: n for n in b.get_nets()}
    missing = sorted({x["net"] for x in r["segments"] + r["vias"] if x["net"] not in nets})
    old = [t for t in b.get_tracks()] + [v for v in b.get_vias()]
    rep = {"segments": len(r["segments"]), "vias": len(r["vias"]), "existing_copper_items": len(old),
           "unknown_nets": missing[:20]}
    if missing:
        rep["error"] = "route.json has nets this board does not have: wrong board or the netlist changed"
        return rep
    if old and not a.replace:
        rep["error"] = "the board still has %d tracks / vias: pass replace=true to swap them for the routed copper" % len(old)
        return rep
    if a.dry_run:
        rep["dry_run"] = True
        return rep
    items = []
    for s in r["segments"]:
        t = Track()
        t.start, t.end = v2(*s["a"]), v2(*s["b"])
        t.width = from_mm(s["w"])
        t.layer = layer_id(s["layer"])
        t.net = nets[s["net"]]
        items.append(t)
    for v in r["vias"]:
        t = Via()
        t.position = v2(v["x"], v["y"])
        t.diameter = from_mm(v["d"])
        t.drill_diameter = from_mm(v["drill"])
        t.net = nets[v["net"]]
        items.append(t)

    def do():
        if old:
            b.remove_items(old)
        return b.create_items(items)
    made = commit(b, "autoroute (%d tracks, %d vias)" % (len(r["segments"]), len(r["vias"])), do)
    rep.update(applied=len(made), removed=len(old), next="refill zones (kicad_refill_zones), then kicad_drc")
    return rep


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(prog="kb", description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("status").set_defaults(fn=cmd_status)
    s.add_parser("sel", help="current selection").set_defaults(fn=cmd_sel)
    q = s.add_parser("fp", help="footprint details incl. pads"); q.add_argument("ref"); q.set_defaults(fn=cmd_fp)
    q = s.add_parser("list", help="footprints"); q.add_argument("match", nargs="?"); q.set_defaults(fn=cmd_list)
    q = s.add_parser("net", help="items on a net"); q.add_argument("name"); q.set_defaults(fn=cmd_net)
    s.add_parser("nets").set_defaults(fn=cmd_nets)
    q = s.add_parser("move", help="move/rotate a footprint")
    q.add_argument("ref"); q.add_argument("--dx", type=float, default=0); q.add_argument("--dy", type=float, default=0)
    q.add_argument("--to", help="x,y mm"); q.add_argument("--rot", type=float, help="absolute deg")
    q.add_argument("--drot", type=float, help="relative deg"); q.add_argument("--force", action="store_true")
    q.set_defaults(fn=cmd_move)
    q = s.add_parser("flip"); q.add_argument("ref"); q.set_defaults(fn=cmd_flip)
    q = s.add_parser("track", help="track through points: REF.PAD or x,y")
    q.add_argument("path", nargs="+"); q.add_argument("--width", type=float, default=0.25)
    q.add_argument("--layer", default="F.Cu"); q.add_argument("--net"); q.set_defaults(fn=cmd_track)
    q = s.add_parser("via"); q.add_argument("at", help="x,y or REF.PAD"); q.add_argument("--dia", type=float, default=0.6)
    q.add_argument("--drill", type=float, default=0.3); q.add_argument("--net"); q.set_defaults(fn=cmd_via)
    q = s.add_parser("delete", help="delete items by id"); q.add_argument("ids", nargs="+"); q.set_defaults(fn=cmd_delete)
    q = s.add_parser("select", help="select footprints/pads for the user"); q.add_argument("refs", nargs="+")
    q.set_defaults(fn=cmd_select)
    s.add_parser("clear", help="clear selection").set_defaults(fn=cmd_clear)
    s.add_parser("refill", help="refill all zones").set_defaults(fn=cmd_refill)
    q = s.add_parser("action", help="run a KiCad tool action by name"); q.add_argument("name"); q.set_defaults(fn=cmd_action)
    q = s.add_parser("drc", help="DRC of the live (unsaved) board"); q.add_argument("--full", action="store_true")
    q.add_argument("--parity", action="store_true"); q.set_defaults(fn=cmd_drc)
    q = s.add_parser("svg", help="vector export of the live board"); q.add_argument("--layers"); q.add_argument("--out")
    q.set_defaults(fn=cmd_svg)
    q = s.add_parser("render", help="3D render of the live board"); q.add_argument("--side", default="top")
    q.add_argument("--width", dest="w", type=int, default=1600); q.add_argument("--height", dest="h", type=int, default=1200)
    q.add_argument("--zoom", type=float, default=1.0); q.add_argument("--out"); q.set_defaults(fn=cmd_render)
    q = s.add_parser("py", help="run a kipy snippet (code arg or stdin)"); q.add_argument("code", nargs="?")
    q.set_defaults(fn=cmd_py)
    q = s.add_parser("shot", help="screenshot of the PCB editor window"); q.add_argument("--out")
    q.add_argument("--title", default="PCB Editor"); q.set_defaults(fn=cmd_shot)
    q = s.add_parser("autoroute", help="route a copy of the live board (or --board FILE) with the offline engine")
    q.add_argument("--board"); q.add_argument("--out"); q.add_argument("--finish-min", type=float, default=10.0)
    q.add_argument("--seed", type=int, default=0); q.add_argument("--iters", type=int, default=40)
    q.add_argument("--set", action="append", help="engine setup override key=json"); q.set_defaults(fn=cmd_autoroute)
    q = s.add_parser("autoroute-status", help="state / report of an autoroute job"); q.add_argument("out")
    q.set_defaults(fn=cmd_autoroute_status)
    q = s.add_parser("autoroute-apply", help="EXPERIMENTAL: add a job's copper to the live board (one undo step)")
    q.add_argument("out"); q.add_argument("--replace", action="store_true")
    q.add_argument("--apply", dest="dry_run", action="store_false", help="really apply (default: dry run)")
    q.set_defaults(fn=cmd_autoroute_apply)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    out = a.fn(a)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
