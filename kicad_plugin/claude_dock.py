"""Claude Code docked inside the KiCad PCB editor.

- Terminal pane: xterm.js in an Edge WebView2, fed by a Windows pseudo-console (pywinpty), running `claude`.
- Viewer pane above it: images / PDF / SVG / HTML / Markdown that Claude (viewer_show MCP tool) or the user puts there.
- Resume any Claude Code chat (all projects), or start a new one in the board's folder.
- The PCB selection is written to <board dir>/.claude_kicad/selection.txt every 0.4 s; a UserPromptSubmit hook
  (passed with --settings, nothing persistent) attaches it to every message.
- Drag files into the terminal (copied to .claude_kicad/drops, path pasted), Ctrl+V pastes text or images,
  Ctrl+C copies selected terminal text, right click copies/pastes, Ctrl +/- changes the font size.
- The ClaudeCAD MCP server (live board tools + viewer) and a tool guide (--append-system-prompt) are
  attached to every session started here.
"""
import base64
import datetime
import glob
import html
import importlib
import re
import time
import json
import os
import shutil
import sys
import threading
import traceback

import wx
import wx.aui
import wx.html2

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
from winpty import PtyProcess  # noqa: E402

PANE_NAME = "ClaudeDock"
LOG = os.path.join(HERE, "claude_dock.log")
BRACKET = ("\x1b[200~", "\x1b[201~")
BRIDGE = os.path.join(os.path.expanduser("~"), "Documents", "Software", "ClaudeCAD")
PROJECTS = os.path.join(os.path.expanduser("~"), ".claude", "projects")
KIPY = os.path.join(os.path.dirname(sys.executable), "python.exe")
IMG_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"}
DOC_EXT = {".pdf", ".html", ".htm"}


def log(msg):
    try:
        with open(LOG, "a", encoding="utf8") as f:
            f.write("%s %s\n" % (datetime.datetime.now().strftime("%H:%M:%S"), msg))
    except OSError:
        pass


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def file_url(p):
    return "file:///" + os.path.abspath(p).replace("\\", "/")


def find_claude():
    p = shutil.which("claude")
    if p:
        return p
    cand = os.path.expanduser(r"~\.local\bin\claude.exe")
    return cand if os.path.exists(cand) else "claude"


def pcb_frame():
    for w in wx.GetTopLevelWindows():
        if w.GetName() == "PcbFrame" or "PCB Editor" in (w.GetTitle() or ""):
            return w
    return None


def mm(v):
    return pcbnew.ToMM(v)


def uid(item):
    try:
        return item.m_Uuid.AsString()
    except Exception:
        return "?"


def selection_summary(board):
    out = []
    try:
        for fp in board.GetFootprints():
            if fp.IsSelected():
                p = fp.GetPosition()
                out.append("footprint %s (%s, %s) at (%.3f, %.3f) mm rot %.1f %s%s id=%s" % (
                    fp.GetReference(), fp.GetValue(), fp.GetFPIDAsString(), mm(p.x), mm(p.y),
                    fp.GetOrientationDegrees(), "back" if fp.IsFlipped() else "front",
                    " locked" if fp.IsLocked() else "", uid(fp)))
            else:
                for pad in fp.Pads():
                    if pad.IsSelected():
                        p = pad.GetPosition()
                        out.append("pad %s.%s net %s at (%.3f, %.3f) mm id=%s" % (
                            fp.GetReference(), pad.GetNumber(), pad.GetNetname(), mm(p.x), mm(p.y), uid(pad)))
                for t in fp.GraphicalItems():
                    if t.IsSelected() and hasattr(t, "GetText"):
                        p = t.GetPosition()
                        out.append("footprint text of %s '%s' on %s at (%.3f, %.3f) mm id=%s" % (
                            fp.GetReference(), t.GetText(), board.GetLayerName(t.GetLayer()), mm(p.x), mm(p.y), uid(t)))
                for f in (fp.Reference(), fp.Value()):
                    if f.IsSelected():
                        p = f.GetPosition()
                        out.append("field %s of %s '%s' on %s at (%.3f, %.3f) mm" % (
                            f.GetName(), fp.GetReference(), f.GetText(), board.GetLayerName(f.GetLayer()),
                            mm(p.x), mm(p.y)))
        for t in board.GetTracks():
            if t.IsSelected():
                s, e = t.GetStart(), t.GetEnd()
                if t.GetClass() in ("PCB_VIA", "VIA"):
                    out.append("via net %s at (%.3f, %.3f) mm id=%s" % (t.GetNetname(), mm(s.x), mm(s.y), uid(t)))
                else:
                    out.append("track net %s %s w %.3f (%.3f, %.3f)-(%.3f, %.3f) mm id=%s" % (
                        t.GetNetname(), board.GetLayerName(t.GetLayer()), mm(t.GetWidth()),
                        mm(s.x), mm(s.y), mm(e.x), mm(e.y), uid(t)))
        for z in board.Zones():
            if z.IsSelected():
                out.append("zone net %s layers %s id=%s" % (z.GetNetname(), ",".join(
                    board.GetLayerName(l) for l in z.GetLayerSet().Seq()), uid(z)))
        for d in board.GetDrawings():
            if d.IsSelected():
                txt = (" '%s'" % d.GetText()) if hasattr(d, "GetText") else ""
                p = d.GetPosition()
                out.append("%s%s on %s at (%.3f, %.3f) mm id=%s" % (d.GetClass(), txt, board.GetLayerName(d.GetLayer()),
                                                                    mm(p.x), mm(p.y), uid(d)))
    except Exception as e:
        out.append("(selection read error: %s)" % e)
    return out


# ------------------------------------------------------------------ sessions
def session_list(limit=300):
    out = []
    files = glob.glob(os.path.join(PROJECTS, "*", "*.jsonl"))
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for p in files[:limit]:
        try:
            sz = os.path.getsize(p)
            title = cwd = first = None
            with open(p, "rb") as f:
                head = f.read(200000).decode("utf8", "replace").splitlines()
                f.seek(max(0, sz - 400000))
                tail = f.read().decode("utf8", "replace").splitlines()
            for l in head:
                try:
                    d = json.loads(l)
                except ValueError:
                    continue
                cwd = cwd or d.get("cwd")
                if not first and d.get("type") == "user":
                    c = d.get("message", {}).get("content")
                    if isinstance(c, str) and not c.startswith("<"):
                        first = c
            for l in reversed(tail):
                try:
                    d = json.loads(l)
                except ValueError:
                    continue
                if d.get("type") == "custom-title" and d.get("customTitle"):
                    title = d["customTitle"]
                    break
                if d.get("type") == "summary" and d.get("summary") and not title:
                    title = d["summary"]
            if not cwd:
                continue
            out.append(dict(id=os.path.splitext(os.path.basename(p))[0], cwd=cwd,
                            title=(title or (first or "(no title)").replace("\n", " ")[:90]),
                            mtime=os.path.getmtime(p), size=sz))
        except OSError:
            continue
    return out


class ResumeDialog(wx.Dialog):
    def __init__(self, parent):
        super().__init__(parent, title="Resume a Claude chat", size=(900, 560),
                         style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.all = session_list()
        self.choice = None
        v = wx.BoxSizer(wx.VERTICAL)
        self.search = wx.SearchCtrl(self)
        self.search.ShowCancelButton(True)
        v.Add(self.search, 0, wx.EXPAND | wx.ALL, 6)
        self.lc = wx.ListCtrl(self, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        for i, (h, w) in enumerate((("Title", 380), ("Folder", 300), ("Last active", 140), ("Size", 70))):
            self.lc.InsertColumn(i, h, width=w)
        v.Add(self.lc, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)
        v.Add(wx.StaticText(self, label="Resuming continues that chat here. Don't type in the same chat in another "
                                        "window at the same time."), 0, wx.ALL, 6)
        v.Add(self.CreateButtonSizer(wx.OK | wx.CANCEL), 0, wx.ALIGN_RIGHT | wx.ALL, 6)
        self.SetSizer(v)
        self.search.Bind(wx.EVT_TEXT, lambda e: self.fill())
        self.lc.Bind(wx.EVT_LIST_ITEM_ACTIVATED, self.on_activate)
        self.Bind(wx.EVT_BUTTON, self.on_ok, id=wx.ID_OK)
        self.fill()

    def fill(self):
        q = self.search.GetValue().lower()
        self.shown = [s for s in self.all if not q or q in s["title"].lower() or q in s["cwd"].lower()]
        self.lc.DeleteAllItems()
        for i, s in enumerate(self.shown):
            self.lc.InsertItem(i, s["title"])
            self.lc.SetItem(i, 1, s["cwd"])
            self.lc.SetItem(i, 2, datetime.datetime.fromtimestamp(s["mtime"]).strftime("%Y-%m-%d %H:%M"))
            self.lc.SetItem(i, 3, "%.1f MB" % (s["size"] / 1e6))
        if self.shown:
            self.lc.Select(0)

    def pick(self):
        i = self.lc.GetFirstSelected()
        self.choice = self.shown[i] if i >= 0 else None

    def on_activate(self, evt):
        self.pick()
        self.EndModal(wx.ID_OK)

    def on_ok(self, evt):
        self.pick()
        evt.Skip()


# ------------------------------------------------------------------ panel
class DropTarget(wx.FileDropTarget):
    def __init__(self, cb):
        super().__init__()
        self.cb = cb

    def OnDropFiles(self, x, y, names):
        self.cb(names)
        return True


class ClaudePanel(wx.Panel):
    def __init__(self, parent, frame, mode=None, cont=None):
        super().__init__(parent)
        self.frame = frame
        self.pty = None
        self.size = (120, 40)
        self.buf = []
        self.lock = threading.Lock()
        self.last_sel = None
        self.drops = {}
        self.history = []
        self.hpos = -1
        self.mode = mode or ("new", None, None)  # ("new"|"resume", session id, cwd)
        self.cont = cont  # message to send once claude is up (after a reload)
        self.spawn_time = 0
        self.spawn_cwd = None
        self.reloading = False
        self.closing = False
        board = pcbnew.GetBoard()
        self.board_dir = (os.path.dirname(board.GetFileName()) if board and board.GetFileName()
                          else os.path.expanduser("~"))
        # kb.py refuses to edit a different board: with two KiCads open only the first serves the API
        self.board_file = board.GetFileName() if board else ""
        self.workdir = os.path.join(self.board_dir, ".claude_kicad")
        self.viewdir = os.path.join(self.workdir, "viewer")
        self.dropdir = os.path.join(self.workdir, "drops")
        for d in (self.workdir, self.viewdir, self.dropdir):
            os.makedirs(d, exist_ok=True)
        self.sel_file = os.path.join(self.workdir, "selection.txt")

        top = wx.BoxSizer(wx.VERTICAL)
        bar = wx.BoxSizer(wx.HORIZONTAL)
        for label, fn, tip in (("New", self.on_new, "New chat in the board's folder"),
                               ("Resume", self.on_resume, "Resume any Claude Code chat"),
                               ("Selection", self.on_selection, "Paste the PCB selection into the prompt"),
                               ("Screenshot", self.on_screenshot, "Save the board canvas and paste its path"),
                               ("Viewer", self.on_toggle_viewer, "Show/hide the viewer"),
                               ("Reload", lambda e: self.request_reload(), "Reload the pane code and the KiCad tools, "
                                                                           "keeping this chat")):
            b = wx.Button(self, label=label, style=wx.BU_EXACTFIT)
            b.SetToolTip(tip)
            b.Bind(wx.EVT_BUTTON, fn)
            bar.Add(b, 0, wx.RIGHT, 3)
        self.status = wx.StaticText(self, label="")
        bar.Add(self.status, 1, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 6)
        # indicator boxes: API (api_probe.py) green = Claude can edit live, red = KiCad busy;
        # EDIT (kb.py's claude_waiting flag) grey normally, yellow while Claude waits to make an edit
        self.api_state = None
        self.api_shown = None
        self.wait_file = os.path.join(self.workdir, "claude_waiting")
        self.edit_box = self.make_box(bar, "EDIT")
        self.api_box = self.make_box(bar, "API")
        top.Add(bar, 0, wx.EXPAND | wx.ALL, 3)
        self.probe = None
        self.start_probe()

        self.split = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE | wx.SP_3DSASH)
        self.split.SetMinimumPaneSize(80)
        self.vpanel = wx.Panel(self.split)
        vs = wx.BoxSizer(wx.VERTICAL)
        vb = wx.BoxSizer(wx.HORIZONTAL)
        for label, fn in (("<", lambda e: self.view_step(-1)), (">", lambda e: self.view_step(1)),
                          ("Open", self.on_view_open), ("Hide", lambda e: self.show_viewer(False))):
            b = wx.Button(self.vpanel, label=label, style=wx.BU_EXACTFIT)
            b.Bind(wx.EVT_BUTTON, fn)
            vb.Add(b, 0, wx.RIGHT, 2)
        self.vtitle = wx.StaticText(self.vpanel, label="")
        vb.Add(self.vtitle, 1, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 6)
        vs.Add(vb, 0, wx.EXPAND | wx.ALL, 2)
        self.viewer = wx.html2.WebView.New(self.vpanel, backend=wx.html2.WebViewBackendEdge)
        vs.Add(self.viewer, 1, wx.EXPAND)
        self.vpanel.SetSizer(vs)
        self.vpanel.Hide()
        self.web = wx.html2.WebView.New(self.split, backend=wx.html2.WebViewBackendEdge)
        self.web.Bind(wx.html2.EVT_WEBVIEW_SCRIPT_MESSAGE_RECEIVED, self.on_msg)
        log("script handler: %s" % self.web.AddScriptMessageHandler("kc"))
        self.split.Initialize(self.web)
        top.Add(self.split, 1, wx.EXPAND)
        self.SetSizer(top)
        self.SetDropTarget(DropTarget(self.on_drop_paths))
        self.Bind(wx.EVT_CHAR_HOOK, self.on_char_hook)

        self.web.LoadURL(file_url(os.path.join(HERE, "web", "term.html")))
        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_timer, self.timer)
        self.timer.Start(400)
        self.Bind(wx.EVT_WINDOW_DESTROY, self.on_destroy)
        # tear the browser views down before KiCad destroys the PCB editor frame
        self.frame.Bind(wx.EVT_CLOSE, self.on_frame_close)

    # ---------------- terminal plumbing
    def on_char_hook(self, evt):
        evt.DoAllowNextEvent()  # keys typed in the pane must not trigger KiCad hotkeys

    def build_cmd(self):
        hook = os.path.join(HERE, "hook_selection.py")
        settings = {"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command":
                    '"%s" "%s" "%s"' % (KIPY, hook, self.sel_file)}]}]}}
        sfile = os.path.join(self.workdir, "claude_settings.json")
        with open(sfile, "w", encoding="utf8") as f:
            json.dump(settings, f, indent=1)
        cmd = [find_claude(), "--settings", sfile]
        server = os.path.join(BRIDGE, "mcp_server.py")
        if os.path.exists(server):
            mfile = os.path.join(self.workdir, "mcp.json")
            with open(mfile, "w", encoding="utf8") as f:
                json.dump({"mcpServers": {"kicad": {"command": KIPY, "args": [server],
                                                    "env": {"KICAD_CLAUDE_VIEWER": self.viewdir,
                                                            "KICAD_CLAUDE_BOARD": self.board_file}}}}, f, indent=1)
            cmd += ["--mcp-config", mfile]
        prompt = os.path.join(BRIDGE, "prompt.md")
        if os.path.exists(prompt):
            text = open(prompt, encoding="utf8").read().replace("{BRIDGE}", BRIDGE)
            b = pcbnew.GetBoard()
            text += "\nThe board open in KiCad: %s\n" % (b.GetFileName() if b else "?")
            pfile = os.path.join(self.workdir, "system_prompt.md")
            with open(pfile, "w", encoding="utf8") as f:
                f.write(text)
            cmd += ["--append-system-prompt-file", pfile]
        kind, sid, cwd = self.mode
        if kind == "resume" and sid:
            cmd += ["--resume", sid]
        return cmd, (cwd or self.board_dir)

    def start(self):
        self.stop()
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("CLAUDE_CODE", "CLAUDECODE", "CLAUDE_AGENT", "ANTHROPIC_"))}
        env.update(TERM="xterm-256color", COLORTERM="truecolor", KICAD_CLAUDE_SELECTION=self.sel_file,
                   KICAD_CLAUDE_VIEWER=self.viewdir, KICAD_CLAUDE_BOARD=self.board_file)
        cmd, cwd = self.build_cmd()
        if not os.path.isdir(cwd):
            cwd = self.board_dir
        log("spawn %s in %s" % ([c if len(c) < 200 else c[:60] + "..." for c in cmd], cwd))
        try:
            self.pty = PtyProcess.spawn(cmd, cwd=cwd, env=env, dimensions=(self.size[1], self.size[0]))
        except Exception:
            log(traceback.format_exc())
            self.write("\r\n[could not start claude: see claude_dock.log]\r\n")
            return
        self.spawn_time = time.time()
        self.spawn_cwd = cwd
        kind, sid, _ = self.mode
        self.status.SetLabel(("resumed " + sid[:8]) if kind == "resume" else "new chat")
        if self.cont:
            msg, self.cont = self.cont, None
            wx.CallLater(9000, self.send_message, msg)
        threading.Thread(target=self.reader, args=(self.pty,), daemon=True).start()

    # ---------------- live-API indicator
    def start_probe(self):
        import subprocess
        try:
            self.probe = subprocess.Popen([KIPY, os.path.join(BRIDGE, "api_probe.py"), self.board_file],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          stdin=subprocess.DEVNULL, text=True,
                                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            log(traceback.format_exc())
            return
        threading.Thread(target=self.probe_reader, args=(self.probe,), daemon=True).start()

    def probe_reader(self, proc):
        try:
            for line in proc.stdout:
                self.api_state = line.strip()
        except Exception:
            pass
        if proc is self.probe:
            self.api_state = "down"

    def stop_probe(self):
        p, self.probe = self.probe, None
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass

    def update_api(self):
        st = self.api_state
        tool = ""
        if st == "busy":
            try:
                sb = self.frame.GetStatusBar()
                tool = sb.GetStatusText(6) if sb and sb.GetFieldsCount() > 6 else ""
            except Exception:
                tool = ""
        waiting = False
        try:
            # stale flags (a killed kb.py) expire after 45 s; kb.py waits 30 s at most
            waiting = time.time() - os.path.getmtime(self.wait_file) < 45
        except OSError:
            pass
        key = (st, tool, waiting)
        if key == self.api_shown:
            return
        self.api_shown = key
        colour, label, tip = {
            "ok": ((0, 150, 0), "API", "KiCad API ready: Claude can read and edit the board live"),
            "busy": ((200, 0, 0), "BUSY", "KiCad is busy: Claude can't read or edit the board.\n"
                     "Usually an active tool%s - press Esc (twice while routing)." % (" (%s)" % tool if tool else "")),
            "wrong": ((200, 0, 0), "OTHER", "KiCad's API serves a different board (another KiCad is open)"),
        }.get(st, ((120, 120, 120), "API", "KiCad API not connected" if st else "Checking KiCad API..."))
        self.set_box(self.api_box, colour, (255, 255, 255), label, tip)
        if waiting:
            self.set_box(self.edit_box, (240, 200, 0), (0, 0, 0), "EDIT",
                         "Claude is waiting to edit the board: press Esc to leave the active tool")
        else:
            self.set_box(self.edit_box, (150, 150, 150), (255, 255, 255), "EDIT", "Claude is not waiting to edit")
        self.Layout()

    def make_box(self, bar, label):
        box = wx.Panel(self)
        txt = wx.StaticText(box, label=label, style=wx.ALIGN_CENTRE_HORIZONTAL)
        f = txt.GetFont()
        f.SetWeight(wx.FONTWEIGHT_BOLD)
        txt.SetFont(f)
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(txt, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 6)
        s.Add((0, 0), 0, wx.TOP | wx.BOTTOM, 1)
        box.SetSizer(s)
        box.txt = txt
        bar.Add(box, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 4)
        self.set_box(box, (120, 120, 120), (255, 255, 255), label, "")
        return box

    def set_box(self, box, bg, fg, label, tip):
        for w in (box, box.txt):
            w.SetBackgroundColour(wx.Colour(*bg))
            w.SetToolTip(tip)
        box.txt.SetForegroundColour(wx.Colour(*fg))
        box.txt.SetLabel(label)
        box.Layout()
        box.Refresh()

    def stop(self):
        if self.pty is not None:
            try:
                self.pty.terminate(force=True)
            except Exception:
                pass
            self.pty = None

    def reader(self, pty):
        while True:
            try:
                data = pty.read(65536)
            except EOFError:
                break
            except Exception:
                log(traceback.format_exc())
                break
            if data:
                with self.lock:
                    self.buf.append(data)
                wx.CallAfter(self.flush)
        if pty is self.pty:
            wx.CallAfter(self.write, "\r\n[claude exited - press New or Resume]\r\n")

    def flush(self):
        if self.closing:
            return
        with self.lock:
            data = "".join(self.buf)
            self.buf = []
        if data:
            self.write(data)

    def write(self, s):
        if self.closing:
            return
        try:
            self.web.RunScriptAsync("kcWrite(%s)" % json.dumps(s))
        except Exception:
            log(traceback.format_exc())

    def send(self, s):
        if self.pty is not None and self.pty.isalive():
            self.pty.write(s)

    def paste(self, text):
        if self.closing:
            return
        self.send(BRACKET[0] + text + BRACKET[1])
        self.web.RunScriptAsync("kcFocus()")

    def on_msg(self, evt):
        if self.closing:
            return
        try:
            m = json.loads(evt.GetString())
        except ValueError:
            return
        t = m.get("t")
        if t == "in":
            self.send(m["d"])
        elif t in ("size", "ready"):
            cols, rows = int(m["cols"]), int(m["rows"])
            if cols > 10 and rows > 3:
                self.size = (cols, rows)
                if self.pty is not None:
                    try:
                        self.pty.setwinsize(rows, cols)
                    except Exception:
                        pass
            if t == "ready" and self.pty is None:
                self.start()
        elif t == "paste":
            self.on_paste()
        elif t == "copy":
            if wx.TheClipboard.Open():
                wx.TheClipboard.SetData(wx.TextDataObject(m.get("d", "")))
                wx.TheClipboard.Close()
        elif t == "droptext":
            self.paste(m.get("d", ""))
        elif t == "dropchunk":
            self.on_dropchunk(m)

    # ---------------- attachments
    def on_dropchunk(self, m):
        did = m["id"]
        if did not in self.drops:
            name = os.path.basename(m["name"]) or "file"
            path = os.path.join(self.dropdir, name)
            if os.path.exists(path):
                b, e = os.path.splitext(name)
                path = os.path.join(self.dropdir, "%s_%s%s" % (b, stamp(), e))
            self.drops[did] = (path, open(path, "wb"))
        path, f = self.drops[did]
        f.write(base64.b64decode(m.get("data", "")))
        if m.get("last"):
            f.close()
            del self.drops[did]
            self.paste(('"%s"' % path if " " in path else path) + " ")

    def on_drop_paths(self, names):
        self.paste(" ".join('"%s"' % n if " " in n else n for n in names) + " ")

    def on_paste(self):
        cb = wx.TheClipboard
        if not cb.Open():
            return
        try:
            if cb.IsSupported(wx.DataFormat(wx.DF_FILENAME)):
                d = wx.FileDataObject()
                cb.GetData(d)
                self.on_drop_paths(d.GetFilenames())
            elif cb.IsSupported(wx.DataFormat(wx.DF_UNICODETEXT)) or cb.IsSupported(wx.DataFormat(wx.DF_TEXT)):
                d = wx.TextDataObject()
                cb.GetData(d)
                self.paste(d.GetText())
            elif cb.IsSupported(wx.DataFormat(wx.DF_BITMAP)):
                d = wx.BitmapDataObject()
                cb.GetData(d)
                path = os.path.join(self.dropdir, "paste_%s.png" % stamp())
                d.GetBitmap().SaveFile(path, wx.BITMAP_TYPE_PNG)
                self.paste(path + " ")
        finally:
            cb.Close()

    def on_selection(self, evt):
        board = pcbnew.GetBoard()
        sel = selection_summary(board) if board else []
        self.paste(("KiCad selection: " + "; ".join(sel)) if sel else "KiCad selection: (nothing selected)")

    def canvas(self):
        best, area = None, 0
        stack = list(self.frame.GetChildren())
        while stack:
            w = stack.pop()
            if w is self:
                continue
            stack.extend(w.GetChildren())
            if "GLCanvas" in w.GetClassName() or "Canvas" in w.GetName():
                s = w.GetSize()
                if s.width * s.height > area:
                    best, area = w, s.width * s.height
        return best

    def on_screenshot(self, evt):
        w = self.canvas() or self.frame
        rect = w.GetScreenRect()
        bmp = wx.Bitmap(rect.width, rect.height)
        mem = wx.MemoryDC(bmp)
        mem.Blit(0, 0, rect.width, rect.height, wx.ScreenDC(), rect.x, rect.y)
        mem.SelectObject(wx.NullBitmap)
        path = os.path.join(self.dropdir, "shot_%s.png" % stamp())
        bmp.SaveFile(path, wx.BITMAP_TYPE_PNG)
        self.paste(path + " ")

    # ---------------- sessions
    def send_message(self, text):
        if self.closing:
            return
        self.paste(text)
        wx.CallLater(300, self.send, "\r")

    def current_session(self):
        """(session id, cwd) of the chat running now, for resuming after a reload"""
        kind, sid, cwd = self.mode
        if kind == "resume" and sid:
            return sid, cwd
        if not self.spawn_cwd:
            return None, None
        d = os.path.join(PROJECTS, re.sub(r"[^A-Za-z0-9]", "-", self.spawn_cwd))
        files = [f for f in glob.glob(os.path.join(d, "*.jsonl")) if os.path.getmtime(f) >= self.spawn_time - 2]
        if not files:
            return None, None
        newest = max(files, key=os.path.getmtime)
        return os.path.splitext(os.path.basename(newest))[0], self.spawn_cwd

    def request_reload(self, cont=None, delay=300):
        if self.reloading:
            return
        self.reloading = True
        self.status.SetLabel("reloading...")
        wx.CallLater(delay, reload_pane, self, cont)

    def on_new(self, evt):
        self.mode = ("new", None, None)
        self.write("\x1bc")
        self.start()

    def on_resume(self, evt):
        dlg = ResumeDialog(self.frame)
        if dlg.ShowModal() == wx.ID_OK and dlg.choice:
            s = dlg.choice
            self.mode = ("resume", s["id"], s["cwd"])
            self.write("\x1bc")
            self.start()
        dlg.Destroy()

    # ---------------- viewer
    def show_viewer(self, on):
        if on and not self.split.IsSplit():
            self.vpanel.Show()
            h = self.split.GetSize().height
            self.split.SplitHorizontally(self.vpanel, self.web, int(h * 0.45))
        elif not on and self.split.IsSplit():
            self.split.Unsplit(self.vpanel)

    def on_toggle_viewer(self, evt):
        if self.split.IsSplit():
            self.show_viewer(False)
        elif self.history:
            self.show_viewer(True)
        else:
            self.view_item({"op": "show", "title": "Viewer", "markdown":
                            "Nothing here yet. Claude shows images, PDFs, SVGs, HTML and Markdown here "
                            "with the `viewer_show` tool."})

    def view_item(self, item):
        if item.get("op") == "clear":
            self.show_viewer(False)
            return
        self.history = self.history[:self.hpos + 1] + [item]
        self.hpos = len(self.history) - 1
        self.render(item)

    def view_step(self, d):
        n = self.hpos + d
        if 0 <= n < len(self.history):
            self.hpos = n
            self.render(self.history[n])

    def render(self, item):
        title = item.get("title") or os.path.basename(item.get("path") or "") or "Viewer"
        self.vtitle.SetLabel("%s   (%d/%d)" % (title, self.hpos + 1, len(self.history)))
        url = item.get("_url")
        if not url:
            path = item.get("path")
            ext = os.path.splitext(path)[1].lower() if path else ""
            if path and ext in IMG_EXT:
                url = self.wrap_html('<img src="%s" style="max-width:100%%;height:auto">' % file_url(path), title)
            elif path and ext in DOC_EXT:
                url = file_url(path)
            elif path and ext in (".md", ".markdown"):
                url = self.wrap_md(open(path, encoding="utf8", errors="replace").read())
            elif path:
                url = self.wrap_html("<pre>%s</pre>" % html.escape(
                    open(path, encoding="utf8", errors="replace").read()), title)
            elif item.get("html"):
                p = os.path.join(self.viewdir, "page_%s.html" % stamp())
                with open(p, "w", encoding="utf8") as f:
                    f.write(item["html"])
                url = file_url(p)
            elif item.get("markdown"):
                url = self.wrap_md(item["markdown"])
            item["_url"] = url
        if url:
            self.viewer.LoadURL(url)
            self.show_viewer(True)

    def wrap_html(self, body, title):
        p = os.path.join(self.viewdir, "wrap_%s.html" % stamp())
        with open(p, "w", encoding="utf8") as f:
            f.write('<!doctype html><meta charset="utf-8"><title>%s</title><style>body{margin:8px;background:#1e1e1e;'
                    'color:#ddd;font:13px Segoe UI,sans-serif}pre{white-space:pre-wrap}</style>%s'
                    % (html.escape(title), body))
        return file_url(p)

    def wrap_md(self, md):
        p = os.path.join(self.viewdir, "md_%s.html" % stamp())
        with open(p, "w", encoding="utf8") as f:
            f.write('<!doctype html><meta charset="utf-8"><style>body{margin:10px 14px;background:#1e1e1e;color:#ddd;'
                    'font:13px/1.45 Segoe UI,sans-serif}code,pre{font-family:Cascadia Mono,Consolas,monospace;'
                    'background:#2a2a2a}pre{padding:6px;overflow:auto}table{border-collapse:collapse}'
                    'td,th{border:1px solid #444;padding:3px 6px}a{color:#7ab}img{max-width:100%%}</style>'
                    '<div id="c"></div><script src="%s"></script><script>document.getElementById("c").innerHTML='
                    'marked.parse(%s);</script>' % (file_url(os.path.join(HERE, "web", "marked.min.js")),
                                                     json.dumps(md)))
        return file_url(p)

    def on_view_open(self, evt):
        if 0 <= self.hpos < len(self.history):
            it = self.history[self.hpos]
            target = it.get("path") or (it.get("_url") or "").replace("file:///", "")
            if target and os.path.exists(target):
                os.startfile(target)

    # ---------------- timer
    def run_inproc(self):
        """Run queued snippets inside KiCad's process on the GUI thread (MCP tool kicad_inproc).

        The user asked for this (2026-12-01) so display settings and dialogs can be driven through wxPython
        instead of simulated mouse/keyboard input. Snippets come only from the local queue folder the bridge's MCP
        server writes; results go back as JSON next to them.
        """
        qdir = os.path.join(self.workdir, "inproc")
        if not os.path.isdir(qdir):
            return
        for p in sorted(glob.glob(os.path.join(qdir, "*.py"))):
            out_path = p[:-3] + ".out.json"
            try:
                age = time.time() - os.path.getmtime(p)
                code = open(p, encoding="utf8").read()
                os.remove(p)
            except OSError:
                continue  # withdrawn by its caller (timeout) or taken by a nested run
            if age > 120:
                # left over from a caller that died; running it now would surprise the user
                log("inproc skipped stale %s (%.0f s old)" % (os.path.basename(p), age))
                continue
            import io
            from contextlib import redirect_stdout
            import inproc_helpers
            importlib.reload(inproc_helpers)
            buf = io.StringIO()
            g = {"pcbnew": pcbnew, "wx": wx, "frame": self.frame, "board": pcbnew.GetBoard(), "panel": self,
                 "h": inproc_helpers, "result": None}
            try:
                with redirect_stdout(buf):
                    exec(compile(code, "<kicad_inproc>", "exec"), g)
                res = {"ok": True, "result": g.get("result")}
                try:
                    json.dumps(res)
                except (TypeError, ValueError):  # not JSON (wx object, circular...): send its repr
                    res = {"ok": True, "result": repr(g.get("result"))}
            except BaseException:  # SystemExit/KeyboardInterrupt from a snippet must not escape into KiCad
                lines = traceback.format_exc().splitlines()
                i = next((n for n, l in enumerate(lines) if 'File "<kicad_inproc>"' in l), 1)
                res = {"ok": False, "error": "\n".join([lines[0]] + lines[i:])}  # drop the runner's own frame
            res["stdout"] = buf.getvalue()
            log("inproc ran %s ok=%s" % (os.path.basename(p), res["ok"]))
            with open(out_path + ".tmp", "w", encoding="utf8") as f:
                json.dump(res, f, default=repr)
            os.replace(out_path + ".tmp", out_path)

    def on_timer(self, evt):
        if self.closing:
            # the frame is closing (maybe 'Save changes?' is up): no WebView traffic, but keep the runner alive so a
            # snippet can still answer that prompt
            if not getattr(self, "destroyed", False):
                try:
                    self.run_inproc()
                except Exception:
                    log(traceback.format_exc())
            return
        try:
            self.run_inproc()
        except Exception:
            log(traceback.format_exc())
        try:
            self.update_api()
        except Exception:
            log(traceback.format_exc())
        trig = os.path.join(self.workdir, "RELOAD")
        if os.path.exists(trig) and not self.reloading:
            try:
                req = json.load(open(trig, encoding="utf8"))
            except (OSError, ValueError):
                req = {}
            try:
                os.remove(trig)
            except OSError:
                pass
            # give claude a moment to finish writing its reply before it is restarted
            self.request_reload(req.get("continue"), int(req.get("delay_ms", 2500)))
        board = pcbnew.GetBoard()
        if board:
            sel = selection_summary(board)
            if sel != self.last_sel:
                self.last_sel = sel
                try:
                    with open(self.sel_file, "w", encoding="utf8") as f:
                        f.write("\n".join(sel))
                except OSError:
                    pass
        try:
            for p in sorted(glob.glob(os.path.join(self.viewdir, "*.json"))):
                try:
                    item = json.load(open(p, encoding="utf8"))
                finally:
                    os.remove(p)
                self.view_item(item)
        except Exception:
            log(traceback.format_exc())

    def detach_webviews(self):
        """stop all traffic into the WebView2 controls before wx destroys them (otherwise _html2.pyd crashes)"""
        self.closing = True  # the timer keeps running for the in-process runner only (see on_timer)
        for w in (getattr(self, "web", None),):
            try:
                w.Unbind(wx.html2.EVT_WEBVIEW_SCRIPT_MESSAGE_RECEIVED)
                w.RemoveScriptMessageHandler("kc")
            except Exception:
                log(traceback.format_exc())

    def reattach_webviews(self):
        """the frame close was cancelled (e.g. Cancel in 'Save changes?'): bring the pane back to life"""
        self.closing = False
        self.web.Bind(wx.html2.EVT_WEBVIEW_SCRIPT_MESSAGE_RECEIVED, self.on_msg)
        self.web.AddScriptMessageHandler("kc")
        self.web.Reload()  # page re-sends 'ready' + size; claude keeps running and redraws on resize
        log("frame close cancelled: pane reattached")

    def on_frame_close(self, evt):
        if not self.closing:
            self.detach_webviews()
            wx.CallAfter(_after_frame_close, self)
        evt.Skip()

    def on_destroy(self, evt):
        if evt.GetEventObject() is self:
            self.destroyed = True
            try:
                self.timer.Stop()
            except Exception:
                pass
            self.detach_webviews()
            self.stop()
            self.stop_probe()
        evt.Skip()


def reload_pane(panel, cont=None):
    """reload this module from disk and rebuild the pane, resuming the same chat"""
    try:
        sid, cwd = panel.current_session()
        frame = panel.frame
        panel.closing = True
        panel.timer.Stop()
        panel.stop()
        panel.stop_probe()
        try:
            panel.web.Unbind(wx.html2.EVT_WEBVIEW_SCRIPT_MESSAGE_RECEIVED)
            panel.web.RemoveScriptMessageHandler("kc")
            panel.web.LoadURL("about:blank")
            panel.viewer.LoadURL("about:blank")
        except Exception:
            log(traceback.format_exc())
        mgr = wx.aui.AuiManager.GetManager(frame)
        if mgr is not None and mgr.GetPane(PANE_NAME).IsOk():
            mgr.DetachPane(panel)
        panel.Hide()
        if mgr is not None:
            mgr.Update()
        mod = importlib.reload(sys.modules[__name__])
        mode = ("resume", sid, cwd) if sid else ("new", None, None)
        log("reload: resume %s in %s" % (sid, cwd))
        msg = cont or ("(The KiCad pane was reloaded; your new code is live. Continue where you left off: check "
                       "that the change works.)")
        # build the new pane only after the old one's browser views have had time to settle
        wx.CallLater(1500, mod.open_pane, mode, msg)
        wx.CallLater(8000, _destroy_later, panel)
    except Exception:
        log(traceback.format_exc())
        wx.MessageBox(traceback.format_exc(), "Claude pane reload failed")


def _after_frame_close(panel):
    """runs after KiCad handled the close; if the frame survived, the close was cancelled"""
    try:
        if not (panel and panel.frame and panel.closing):
            return
        if any(getattr(w, "IsModal", lambda: False)() for w in wx.GetTopLevelWindows()):
            wx.CallLater(300, _after_frame_close, panel)  # 'Save changes?' still open: decide once it is answered
            return
        if not getattr(panel, "_close_settled", False):
            # after 'Discard' the frame is still shown for a moment before KiCad destroys it: look again later
            panel._close_settled = True
            wx.CallLater(800, _after_frame_close, panel)
            return
        panel._close_settled = False
        if panel.frame.IsShown() and not panel.frame.IsBeingDeleted():
            panel.reattach_webviews()
    except RuntimeError:
        pass  # wrapped C++ object deleted: the frame really closed
    except Exception:
        log(traceback.format_exc())


def _destroy_later(panel):
    try:
        panel.Destroy()
    except Exception:
        log(traceback.format_exc())


def open_pane(mode=None, cont=None):
    frame = pcb_frame()
    if frame is None:
        wx.MessageBox("PCB editor window not found", "Claude")
        return
    mgr = wx.aui.AuiManager.GetManager(frame)
    if mgr is not None:
        pane = mgr.GetPane(PANE_NAME)
        if pane.IsOk():
            pane.Show(not pane.IsShown())
            mgr.Update()
            return
        panel = ClaudePanel(frame, frame, mode, cont)
        info = (wx.aui.AuiPaneInfo().Name(PANE_NAME).Caption("Claude").Right().Layer(10).Row(0).Position(0)
                .BestSize(640, 900).MinSize(320, 240).CloseButton(True).MaximizeButton(True)
                .Dockable(True).Floatable(True).PaneBorder(True))
        mgr.AddPane(panel, info)
        mgr.Update()
        log("docked in AUI pane")
    else:
        top = wx.Frame(frame, title="Claude", size=(700, 900), style=wx.DEFAULT_FRAME_STYLE | wx.FRAME_FLOAT_ON_PARENT)
        ClaudePanel(top, frame, mode, cont)
        top.Show()


class ClaudeDockPlugin(pcbnew.ActionPlugin):
    def defaults(self):
        self.name = "Claude"
        self.category = "Assistant"
        self.description = "Open or close the Claude Code pane"
        self.show_toolbar_button = True
        self.icon_file_name = os.path.join(HERE, "icon.png")
        if os.path.exists(os.path.join(HERE, "AUTOSTART")):
            wx.CallLater(4000, self._autostart)

    def _autostart(self):
        try:
            b = pcbnew.GetBoard()
            if pcb_frame() is not None and b is not None and b.GetFileName():
                importlib.import_module("claude_dock").open_pane()
            else:
                wx.CallLater(2000, self._autostart)
        except Exception:
            log(traceback.format_exc())

    def Run(self):
        try:
            importlib.import_module("claude_dock").open_pane()  # always the latest reloaded code
        except Exception:
            log(traceback.format_exc())
            wx.MessageBox(traceback.format_exc(), "Claude dock error")
