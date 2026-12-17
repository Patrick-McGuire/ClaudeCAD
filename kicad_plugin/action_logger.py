"""KiCad PCB editor action logger (training data): runs inside KiCad's process.

Start (from the Claude pane's kicad_inproc, or KiCad's scripting console):
    exec(open(os.path.expanduser(r"~/Documents/Software/ClaudeCAD/kicad_plugin/action_logger.py")).read()); start()
Stop:  stop()   (or builtins._claude_action_logger.stop())      (KiCad closing also ends it; the log is flushed line by line)

Writes ~/Documents/Software/ClaudeCAD/kicad-training-logs/<board>_<YYYYmmdd-HHMMSS>/ (gitignored):
  events.jsonl      one JSON object per line, "t" = unix time:
                      input     mouse buttons / double-clicks / wheel, drags (<=10 Hz), keys, menu commands,
                                dialog buttons; each with the status bar state (cursor X/Y in board mm, zoom,
                                grid, units, active tool text)
                      board     diff of the board every second: tracks / arcs / vias / footprints / zones
                                added, removed, changed (geometry, layer, width, net, position, rotation, side)
                      selection the selected items whenever the selection changes
                      title     window title changes (a save drops the '*')
                      shot      a screenshot file (on board changes, at most every 3 s, and every 30 s)
  start.kicad_pcb   the board file as it was on disk at start (plus the .kicad_pro / .kicad_dru)
  shots/            PNG screenshots of the PCB editor window
  stop.kicad_pcb    the board file on disk at stop (save in KiCad first to capture the final state)
"""
import wx, pcbnew, os, json, time, shutil, hashlib, builtins

LOGROOT = os.path.join(os.path.expanduser("~"), "Documents", "Software", "ClaudeCAD", "kicad-training-logs")


def _mm(v): return round(pcbnew.ToMM(v), 4)


class _Filter(wx.EventFilter):
    def __init__(self, log): super().__init__(); self.log = log

    def FilterEvent(self, ev):
        try: self.log.on_event(ev)
        except Exception as e: self.log.err("filter", e)
        return wx.EventFilter.Event_Skip


class ActionLogger:
    MOUSE = {wx.wxEVT_LEFT_DOWN: "left_down", wx.wxEVT_LEFT_UP: "left_up", wx.wxEVT_LEFT_DCLICK: "left_dclick",
             wx.wxEVT_RIGHT_DOWN: "right_down", wx.wxEVT_RIGHT_UP: "right_up", wx.wxEVT_MIDDLE_DOWN: "middle_down",
             wx.wxEVT_MIDDLE_UP: "middle_up", wx.wxEVT_MOUSEWHEEL: "wheel"}

    def __init__(self, frame):
        self.frame = frame; self.t0 = time.time()
        bf = pcbnew.GetBoard().GetFileName()
        name = os.path.splitext(os.path.basename(bf))[0]
        self.dir = os.path.join(LOGROOT, "%s_%s" % (name, time.strftime("%Y%m%d-%H%M%S")))
        os.makedirs(os.path.join(self.dir, "shots"), exist_ok=True)
        for ext in (".kicad_pcb", ".kicad_pro", ".kicad_dru"):
            p = os.path.splitext(bf)[0] + ext
            if os.path.exists(p): shutil.copy(p, os.path.join(self.dir, "start" + ext))
        self.f = open(os.path.join(self.dir, "events.jsonl"), "a", encoding="utf8", buffering=1)
        self.snap = self.snapshot(); self.sel = self.selection(); self.title = frame.GetTitle()
        self.last_shot = 0; self.last_drag = 0; self.nshot = 0; self.wheel = None
        self.write({"type": "start", "board": bf, "items": len(self.snap), "kicad": pcbnew.GetBuildVersion(),
                    "screen": list(wx.GetDisplaySize()), "frame_rect": list(frame.GetScreenRect())})
        self.shot("start")
        self.filter = _Filter(self); wx.EvtHandler.AddFilter(self.filter)
        self.timer = wx.Timer(); self.timer.Bind(wx.EVT_TIMER, self.tick); self.timer.Start(1000)

    # ---------------------------------------------------------------- output
    def write(self, d):
        d.setdefault("t", round(time.time(), 3)); self.f.write(json.dumps(d, separators=(",", ":")) + "\n")

    def err(self, where, e):
        try: self.write({"type": "logger_error", "where": where, "error": repr(e)[:300]})
        except Exception: pass

    def status(self):
        sb = self.frame.GetStatusBar()
        if not sb: return {}
        s = [sb.GetStatusText(i) for i in range(sb.GetFieldsCount())]
        out = {"raw": [x for x in s if x]}
        for x in s:
            if x.startswith("X ") and " Y " in x:
                try: a = x.split(); out["x"] = float(a[1]); out["y"] = float(a[3])
                except Exception: pass
            elif x.startswith("Z "): out["zoom"] = x[2:]
            elif x.startswith("grid"): out["grid"] = x[5:]
        if len(s) > 6: out["tool"] = s[6]
        return out

    def shot(self, why):
        try:
            r = self.frame.GetScreenRect(); bmp = wx.Bitmap(r.width, r.height); mdc = wx.MemoryDC(bmp)
            mdc.Blit(0, 0, r.width, r.height, wx.ScreenDC(), r.x, r.y); mdc.SelectObject(wx.NullBitmap)
            self.nshot += 1; fn = "shots/%06d.png" % self.nshot
            bmp.SaveFile(os.path.join(self.dir, fn), wx.BITMAP_TYPE_PNG)
            self.write({"type": "shot", "why": why, "file": fn, "rect": [r.x, r.y, r.width, r.height]}); self.last_shot = time.time()
        except Exception as e: self.err("shot", e)

    # ---------------------------------------------------------------- input events
    def mine(self, obj):
        w = obj if isinstance(obj, wx.Window) else None
        while w is not None and not w.IsTopLevel(): w = w.GetParent()
        return w

    def on_event(self, ev):
        et = ev.GetEventType()
        if et in self.MOUSE or et == wx.wxEVT_MOTION:
            top = self.mine(ev.GetEventObject())
            if top is None: return
            if et == wx.wxEVT_MOTION:
                if not (ev.LeftIsDown() or ev.MiddleIsDown() or ev.RightIsDown()) or time.time() - self.last_drag < 0.1: return
                self.last_drag = time.time(); kind = "drag"
            else: kind = self.MOUSE[et]
            sp = wx.GetMousePosition()
            d = {"type": "input", "kind": kind, "screen": [sp.x, sp.y], "window": top.GetTitle()[:60],
                 "ctrl": ev.ControlDown(), "shift": ev.ShiftDown(), "alt": ev.AltDown(), "status": self.status()}
            if et == wx.wxEVT_MOUSEWHEEL: d["rotation"] = ev.GetWheelRotation()
            self.write(d)
        elif et == wx.wxEVT_KEY_DOWN:
            top = self.mine(ev.GetEventObject())
            if top is None: return
            k = ev.GetKeyCode(); u = ev.GetUnicodeKey()
            self.write({"type": "input", "kind": "key", "keycode": k, "char": chr(u) if u and u >= 32 else None,
                        "ctrl": ev.ControlDown(), "shift": ev.ShiftDown(), "alt": ev.AltDown(),
                        "window": top.GetTitle()[:60], "status": self.status()})
        elif et == wx.wxEVT_MENU:
            label = None
            try:
                mb = self.frame.GetMenuBar(); it = mb.FindItemById(ev.GetId()) if mb else None
                label = it.GetItemLabelText() if it else None
            except Exception: pass
            self.write({"type": "input", "kind": "menu", "id": ev.GetId(), "label": label, "status": self.status()})
        elif et == wx.wxEVT_BUTTON:
            o = ev.GetEventObject(); top = self.mine(o)
            self.write({"type": "input", "kind": "button", "label": o.GetLabel() if hasattr(o, "GetLabel") else None,
                        "window": top.GetTitle()[:60] if top else None})

    # ---------------------------------------------------------------- board state
    def snapshot(self):
        b = pcbnew.GetBoard(); s = {}
        for t in b.GetTracks():
            c = t.GetClass(); n = t.GetNetname()
            if c == "PCB_VIA":
                s[t.m_Uuid.AsString()] = ("via", _mm(t.GetPosition().x), _mm(t.GetPosition().y), _mm(t.GetWidth(pcbnew.F_Cu)),
                                          _mm(t.GetDrillValue()), n)
            else:
                s[t.m_Uuid.AsString()] = ("arc" if c == "PCB_ARC" else "track", b.GetLayerName(t.GetLayer()), _mm(t.GetStart().x),
                                          _mm(t.GetStart().y), _mm(t.GetEnd().x), _mm(t.GetEnd().y), _mm(t.GetWidth()), n)
        for f in b.GetFootprints():
            s[f.m_Uuid.AsString()] = ("footprint", f.GetReference(), _mm(f.GetPosition().x), _mm(f.GetPosition().y),
                                      round(f.GetOrientationDegrees(), 3), "B" if f.IsFlipped() else "F")
        for z in b.Zones():
            o = z.Outline(); pts = []
            for i in range(o.OutlineCount()):
                ol = o.Outline(i); pts += [(_mm(ol.CPoint(k).x), _mm(ol.CPoint(k).y)) for k in range(ol.PointCount())]
            s[z.m_Uuid.AsString()] = ("zone", z.GetNetname(), z.GetZoneName(), z.GetAssignedPriority(),
                                      [b.GetLayerName(l) for l in z.GetLayerSet().CuStack()], z.GetIsRuleArea(),
                                      hashlib.md5(repr(pts).encode()).hexdigest()[:12], len(pts), pts if len(pts) <= 64 else None)
        return s

    def selection(self):
        b = pcbnew.GetBoard(); out = []
        for t in b.GetTracks():
            if t.IsSelected(): out.append(t.m_Uuid.AsString())
        for f in b.GetFootprints():
            if f.IsSelected(): out.append(f.m_Uuid.AsString())
            for p in f.Pads():
                if p.IsSelected(): out.append("pad:%s.%s" % (f.GetReference(), p.GetNumber()))
        for z in b.Zones():
            if z.IsSelected(): out.append(z.m_Uuid.AsString())
        return out

    def tick(self, _ev=None):
        try:
            title = self.frame.GetTitle()
            if title != self.title: self.write({"type": "title", "title": title}); self.title = title
            snap = self.snapshot(); old = self.snap
            add = [k for k in snap if k not in old]; rem = [k for k in old if k not in snap]
            chg = [k for k in snap if k in old and snap[k] != old[k]]
            if add or rem or chg:
                self.write({"type": "board", "added": {k: snap[k] for k in add}, "removed": {k: old[k] for k in rem},
                            "changed": {k: [old[k], snap[k]] for k in chg}, "status": self.status()})
                self.snap = snap
                if time.time() - self.last_shot > 3: self.shot("board")
            sel = self.selection()
            if sel != self.sel:
                self.write({"type": "selection", "items": [(k, snap.get(k)) for k in sel][:200]}); self.sel = sel
            if time.time() - self.last_shot > 30: self.shot("periodic")
        except Exception as e: self.err("tick", e)

    def stop(self):
        try:
            self.timer.Stop(); wx.EvtHandler.RemoveFilter(self.filter)
            bf = pcbnew.GetBoard().GetFileName()
            if os.path.exists(bf): shutil.copy(bf, os.path.join(self.dir, "stop.kicad_pcb"))
            self.write({"type": "stop", "seconds": round(time.time() - self.t0, 1)}); self.f.close()
        finally:
            if getattr(builtins, "_claude_action_logger", None) is self: builtins._claude_action_logger = None
        return self.dir


def start(frame_=None):
    # the instance lives on builtins: wx.GetApp() hands out a new Python wrapper each call, so attributes on it vanish
    old = getattr(builtins, "_claude_action_logger", None)
    if old: old.stop()
    fr = frame_ or next(w for w in wx.GetTopLevelWindows() if "PCB Editor" in w.GetTitle())
    builtins._claude_action_logger = ActionLogger(fr)
    return builtins._claude_action_logger.dir


def stop():
    lg = getattr(builtins, "_claude_action_logger", None)
    return lg.stop() if lg else None
