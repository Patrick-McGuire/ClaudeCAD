"""Minimal stdio MCP server exposing kb.py commands as tools (no extra dependencies).

Run with KiCad 10's Python:
    "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe" mcp_server.py
"""
import argparse
import importlib
import base64
import glob
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kb  # noqa: E402

PROTOCOL = "2025-06-18"


def S(props=None, req=None):
    return {"type": "object", "properties": props or {}, "required": req or []}


STR = {"type": "string"}
NUM = {"type": "number"}
BOOL = {"type": "boolean"}

TOOLS = {
    "kicad_status": ("Board summary of the PCB editor that is open now.", S(), lambda a: kb.cmd_status(a)),
    "kicad_selection": ("What the user has selected in the PCB editor right now.", S(), lambda a: kb.cmd_sel(a)),
    "kicad_footprint": ("Footprint details incl. every pad's net and position (mm).",
                        S({"ref": STR}, ["ref"]), lambda a: kb.cmd_fp(a)),
    "kicad_list_footprints": ("List footprints, optionally filtered by text in ref/value.",
                              S({"match": STR}), lambda a: kb.cmd_list(a)),
    "kicad_net_items": ("Pads, tracks, vias and zones on a net.", S({"name": STR}, ["name"]), lambda a: kb.cmd_net(a)),
    "kicad_nets": ("All net names.", S(), lambda a: kb.cmd_nets(a)),
    "kicad_move_footprint": ("Move/rotate a footprint (one undo step). dx/dy relative mm, or to='x,y'; rot absolute, "
                             "drot relative degrees. Locked footprints need force=true.",
                             S({"ref": STR, "dx": NUM, "dy": NUM, "to": STR, "rot": NUM, "drot": NUM, "force": BOOL},
                               ["ref"]), lambda a: kb.cmd_move(a)),
    "kicad_flip_footprint": ("Flip a footprint to the other side.", S({"ref": STR}, ["ref"]), lambda a: kb.cmd_flip(a)),
    "kicad_add_track": ("Add a track through points; each point is 'REF.PAD' or 'x,y' mm. Net taken from the first pad "
                        "unless given.", S({"path": {"type": "array", "items": STR}, "width": NUM, "layer": STR,
                                            "net": STR}, ["path"]), lambda a: kb.cmd_track(a)),
    "kicad_add_via": ("Add a via at 'x,y' mm or 'REF.PAD'.", S({"at": STR, "dia": NUM, "drill": NUM, "net": STR}, ["at"]),
                      lambda a: kb.cmd_via(a)),
    "kicad_delete": ("Delete items by id (ids come from the other tools).",
                     S({"ids": {"type": "array", "items": STR}}, ["ids"]), lambda a: kb.cmd_delete(a)),
    "kicad_select": ("Select footprints ('U6') or pads ('U6.12') in the editor to show the user.",
                     S({"refs": {"type": "array", "items": STR}}, ["refs"]), lambda a: kb.cmd_select(a)),
    "kicad_clear_selection": ("Clear the editor selection.", S(), lambda a: kb.cmd_clear(a)),
    "kicad_refill_zones": ("Refill all zones.", S(), lambda a: kb.cmd_refill(a)),
    "kicad_drc": ("Run DRC on the live (unsaved) board. full=true lists every violation.",
                  S({"full": BOOL, "parity": BOOL}), lambda a: kb.cmd_drc(a)),
    "kicad_run_action": ("Run a KiCad tool action by name, e.g. 'pcbnew.Control.zoomFitScreen'.",
                         S({"name": STR}, ["name"]), lambda a: kb.cmd_action(a)),
    "viewer_show": ("Show something to the user in the viewer panel above the terminal: path (png/jpg/svg/pdf/html/"
                    "md/txt) or inline html or markdown, with a title.",
                    S({"path": STR, "html": STR, "markdown": STR, "title": STR}), None),
    "viewer_clear": ("Hide/clear the viewer panel.", S(), None),
    "pane_reload": ("Reload the KiCad Claude pane after you changed its code (kicad_plugin/claude_dock.py, web/, "
                    "mcp_server.py tool list, prompt.md). The pane restarts this Claude session with --resume a few "
                    "seconds after the call, then sends `continue_message` as the next user turn. Call it as the LAST "
                    "action of a reply. Changes to kb.py command code are live without a reload.",
                    S({"continue_message": STR, "delay_ms": NUM}), None),
    "kicad_python": ("Run Python against the live board with the kicad-python (kipy) API, for anything the other "
                     "tools don't cover (3D models, text, fields, track width, layers, zones, item properties). "
                     "Pre-bound: k, b (Board), fps (ref->FootprintInstance), commit(label, fn) (one undo step; do "
                     "edits inside fn, e.g. commit('x', lambda: b.update_items(items))), find_fp(ref), "
                     "find_pad('U6.12'), v2(x_mm,y_mm), xy(vec), from_mm, to_mm, Angle, Vector2, BoardLayer, KIID, "
                     "bt (kipy.board_types), describe(item), layer_id('F.Cu'). Items by id: "
                     "b.get_items_by_id([KIID(value=id)]). Set `result` to return data; print() output is returned.",
                     S({"code": STR}, ["code"]), lambda a: kb.cmd_py(a)),
    "kicad_inproc": ("Run Python INSIDE KiCad's process (via the Claude pane) to drive its UI without the mouse: "
                     "menus, dialogs, checkboxes, buttons, display state. Pre-bound: wx, pcbnew (SWIG), frame (PCB "
                     "editor frame), board, panel, h (helpers: h.windows(), h.window(title), h.controls(win), "
                     "h.set_check(win, label, True/False), h.press(win, label), h.menu_items(frame), "
                     "h.menu(frame, 'Tools > Update PCB from Schematic'), h.close(win, ok)). Menu items and button "
                     "presses that open modal dialogs are posted, so call again to inspect/drive the dialog that "
                     "appears. Set `result` (JSON-able); print() output is returned. Prefer this over kicad_gui.",
                     S({"code": STR, "timeout_s": NUM}, ["code"]), None),
    "kicad_gui": ("Drive the KiCad GUI with the real mouse/keyboard, ONLY for display/preference settings the API "
                  "can't reach (Appearance panel objects, display options, dialogs). action: 'find' (named controls "
                  "matching `name`, with window-pixel centres), 'click' (x,y = pixels in a kicad_screenshot taken "
                  "JUST BEFORE; button left/right/middle; double), 'keys' (combo like 'alt+v', 'esc', 'ctrl+s', several "
                  "separated by spaces), 'type' (text). Returns a screenshot after the action: check it. `title` "
                  "selects another KiCad window (e.g. a dialog title); default 'PCB Editor'.",
                  S({"action": STR, "x": NUM, "y": NUM, "button": STR, "double": BOOL, "combo": STR, "text": STR,
                     "name": STR, "title": STR}, ["action"]), None),
    "kicad_autoroute": ("Auto-route a COPY of the board with the offline PnR engine (pnr/): the live board (written with "
                        "its project to a temp folder; nothing is saved) or `board` = a .kicad_pcb path. All existing "
                        "tracks / vias / fills are stripped and the board is routed from scratch at its own rules, then "
                        "judged by KiCad DRC. Runs detached (minutes to hours: finish_min bounds the finisher stage); "
                        "returns the job's `out` folder. Poll kicad_autoroute_status. Needs the engine's Python "
                        "(CLAUDECAD_PNR_PYTHON or .venv-pnr; see pnr/README.md). set = engine setup overrides "
                        "['key=json', ...].",
                        S({"board": STR, "out": STR, "finish_min": NUM, "seed": NUM, "iters": NUM,
                           "set": {"type": "array", "items": STR}}), lambda a: kb.cmd_autoroute(a)),
    "kicad_autoroute_status": ("State of an autoroute job (running / finished / failed): legal or not, DRC errors, "
                               "unconnected, routed board copy path, route.json path, log tail.",
                               S({"out": STR}, ["out"]), lambda a: kb.cmd_autoroute_status(a)),
    "kicad_autoroute_apply": ("EXPERIMENTAL: add a finished autoroute job's tracks and vias to the LIVE board as one "
                              "undo step (nothing is saved). dry_run (default true) only reports. A board that still "
                              "has tracks / vias needs replace=true (they are removed in the same undo step): ask the "
                              "user first. Refill zones and run kicad_drc afterwards.",
                              S({"out": STR, "dry_run": BOOL, "replace": BOOL}, ["out"]),
                              lambda a: kb.cmd_autoroute_apply(a)),
    "kicad_screenshot": ("Screenshot of the PCB editor window (returned as an image).", S(), None),
    "kicad_render": ("3D render of the live board (returned as an image). side: top/bottom/front/back/left/right.",
                     S({"side": STR, "zoom": NUM}), None),
}

TOOL_FN = {"kicad_status": "cmd_status", "kicad_selection": "cmd_sel", "kicad_footprint": "cmd_fp",
           "kicad_list_footprints": "cmd_list", "kicad_net_items": "cmd_net", "kicad_nets": "cmd_nets",
           "kicad_move_footprint": "cmd_move", "kicad_flip_footprint": "cmd_flip", "kicad_add_track": "cmd_track",
           "kicad_add_via": "cmd_via", "kicad_delete": "cmd_delete", "kicad_select": "cmd_select",
           "kicad_clear_selection": "cmd_clear", "kicad_refill_zones": "cmd_refill", "kicad_drc": "cmd_drc",
           "kicad_run_action": "cmd_action", "kicad_python": "cmd_py", "kicad_autoroute": "cmd_autoroute",
           "kicad_autoroute_status": "cmd_autoroute_status", "kicad_autoroute_apply": "cmd_autoroute_apply"}

DEFAULTS = {"dx": 0, "dy": 0, "to": None, "rot": None, "drot": None, "force": False, "width": 0.25, "layer": "F.Cu",
            "net": None, "dia": 0.6, "drill": 0.3, "match": None, "full": False, "parity": False, "side": "top",
            "zoom": 1.0, "w": 1600, "h": 1200, "out": None, "title": "PCB Editor", "layers": None, "code": "",
            "board": None, "finish_min": 10.0, "seed": 0, "iters": 40, "set": None, "dry_run": True, "replace": False}


def viewer_post(item):
    d = os.environ.get("KICAD_CLAUDE_VIEWER") or os.path.join(os.environ.get("TEMP", "."), "kicad_claude_viewer")
    os.makedirs(d, exist_ok=True)
    import time
    p = os.path.join(d, "%d.json" % int(time.time() * 1000))
    with open(p + ".tmp", "w", encoding="utf8") as f:
        json.dump(item, f)
    os.replace(p + ".tmp", p)
    return d


def call(name, args):
    if name == "viewer_show":
        args = args or {}
        if not any(args.get(k) for k in ("path", "html", "markdown")):
            raise ValueError("give path, html or markdown")
        if args.get("path") and not os.path.exists(args["path"]):
            raise ValueError("no such file: %s" % args["path"])
        d = viewer_post(dict(args, op="show"))
        return [{"type": "text", "text": "shown in the KiCad viewer panel" + (
            "" if os.environ.get("KICAD_CLAUDE_VIEWER") else " (no KiCad pane attached: queued in %s)" % d)}]
    if name == "pane_reload":
        v = os.environ.get("KICAD_CLAUDE_VIEWER")
        if not v:
            raise ValueError("not running inside the KiCad pane")
        trig = os.path.join(os.path.dirname(v), "RELOAD")
        args = args or {}
        with open(trig, "w", encoding="utf8") as f:
            json.dump({"continue": args.get("continue_message"), "delay_ms": args.get("delay_ms", 3000)}, f)
        return [{"type": "text", "text": "Reload requested; the pane restarts this chat in about %.0f s. End your "
                                         "reply now." % (args.get("delay_ms", 3000) / 1000.0)}]
    if name == "kicad_gui":
        import gui
        importlib.reload(gui)
        g = args or {}
        title = g.get("title") or "PCB Editor"
        act = g.get("action")
        if act == "find":
            return [{"type": "text", "text": json.dumps(gui.find(g.get("name", ""), title), indent=1)}]
        if act == "click":
            p = gui.click(float(g["x"]), float(g["y"]), g.get("button") or "left", bool(g.get("double")), title)
        elif act == "keys":
            p = gui.keys(g["combo"], title)
        elif act == "type":
            p = gui.type_text(g["text"], title)
        else:
            raise ValueError("action must be find, click, keys or type")
        return [{"type": "image", "data": base64.b64encode(open(p, "rb").read()).decode(), "mimeType": "image/png"},
                {"type": "text", "text": "done; screenshot after the action: %s" % p}]
    if name == "kicad_inproc":
        import time
        v = os.environ.get("KICAD_CLAUDE_VIEWER")
        if not v:
            raise ValueError("not running inside the KiCad pane")
        q = os.path.join(os.path.dirname(v), "inproc")
        os.makedirs(q, exist_ok=True)
        for old in glob.glob(os.path.join(q, "*.out.json")):  # results of calls that timed out earlier
            try:
                if time.time() - os.path.getmtime(old) > 120:
                    os.remove(old)
            except OSError:
                pass
        # unique per call: parallel calls (several chats, or threads) must never share a queue file
        base = os.path.join(q, "%d_%d_%s" % (int(time.time() * 1000), os.getpid(), os.urandom(3).hex()))
        with open(base + ".tmp", "w", encoding="utf8") as f:
            f.write((args or {}).get("code", ""))
        os.replace(base + ".tmp", base + ".py")
        deadline = time.time() + float((args or {}).get("timeout_s", 20))
        while time.time() < deadline:
            if os.path.exists(base + ".out.json"):
                r = json.load(open(base + ".out.json", encoding="utf8"))
                os.remove(base + ".out.json")
                return [{"type": "text", "text": json.dumps(r, indent=1, default=repr)}]
            time.sleep(0.15)
        try:
            os.remove(base + ".py")  # withdraw it so a pane opened later never runs a stale snippet
            raise TimeoutError("the KiCad pane did not pick up the snippet (pane closed, or KiCad busy); "
                               "it was withdrawn and did not run")
        except FileNotFoundError:
            raise TimeoutError("the snippet started but did not finish in time; it may still be running in KiCad")
    if name == "viewer_clear":
        viewer_post({"op": "clear"})
        return [{"type": "text", "text": "viewer cleared"}]
    importlib.reload(kb)  # edits to kb.py are live on the next call
    a = argparse.Namespace(**dict(DEFAULTS, **(args or {})))
    if name == "kicad_screenshot":
        import shot
        p = shot.capture(None, "PCB Editor")
        return [{"type": "image", "data": base64.b64encode(open(p, "rb").read()).decode(), "mimeType": "image/png"},
                {"type": "text", "text": p}]
    if name == "kicad_render":
        p = importlib.reload(kb).cmd_render(a)["png"]
        return [{"type": "image", "data": base64.b64encode(open(p, "rb").read()).decode(), "mimeType": "image/png"},
                {"type": "text", "text": p}]
    buf = io.StringIO()
    with redirect_stdout(buf):  # never let library prints corrupt the protocol stream
        out = getattr(kb, TOOL_FN[name])(a)
    return [{"type": "text", "text": json.dumps(out, indent=1, default=str)}]


def handle(msg):
    m, mid = msg.get("method"), msg.get("id")
    if m == "initialize":
        return {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "kicad-bridge", "version": "0.1"}}
    if m == "tools/list":
        return {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (d, s, _) in TOOLS.items()]}
    if m == "tools/call":
        p = msg.get("params", {})
        try:
            return {"content": call(p["name"], p.get("arguments")), "isError": False}
        except SystemExit as e:  # kb uses SystemExit(json) for "not found"
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        except Exception as e:
            return {"content": [{"type": "text", "text": "%s\n%s" % (e, traceback.format_exc())}], "isError": True}
    if m == "ping":
        return {}
    if mid is not None:
        raise LookupError(m)
    return None


def main():
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" not in msg:  # notification
            continue
        try:
            res = handle(msg)
            resp = {"jsonrpc": "2.0", "id": msg["id"], "result": res}
        except LookupError as e:
            resp = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "unknown method %s" % e}}
        out.write(json.dumps(resp) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
