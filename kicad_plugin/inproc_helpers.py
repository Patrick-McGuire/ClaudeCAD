"""Helpers for kicad_inproc snippets: drive KiCad's wx UI from inside its own process (no mouse/keyboard).

All functions run on KiCad's GUI thread (the pane's timer calls the snippet). Anything that would block (a menu item
that opens a modal dialog) is posted with wx.CallAfter so the snippet returns first; later snippets can then see and
drive the dialog, because wx keeps dispatching the pane's timer inside modal loops.
"""
import wx


def _menu_label(mb, i):
    return mb.GetMenuLabel(i).replace("&", "")


def _label(w):
    try:
        return w.GetLabel()
    except Exception:
        return ""


def windows():
    """visible top-level windows: [{title, class, shown, modal}]"""
    out = []
    for w in wx.GetTopLevelWindows():
        try:
            out.append({"title": w.GetTitle(), "class": w.GetClassName(), "shown": w.IsShown(),
                        "modal": bool(getattr(w, "IsModal", lambda: False)())})
        except Exception:
            pass
    return out


def window(title_part):
    """first shown top-level window whose title contains title_part"""
    for w in wx.GetTopLevelWindows():
        try:
            if w.IsShown() and title_part.lower() in w.GetTitle().lower():
                return w
        except Exception:
            pass
    raise LookupError("no window titled like %r; open: %r" % (title_part, [x["title"] for x in windows()]))


def walk(win):
    stack = [win]
    while stack:
        w = stack.pop()
        yield w
        try:
            stack.extend(reversed(list(w.GetChildren())))
        except Exception:
            pass


def controls(win, kinds=("CheckBox", "Button", "RadioButton", "Choice", "ComboBox", "TextCtrl", "SpinCtrl",
                         "Notebook", "ListCtrl", "StaticText")):
    """describe the controls in a window: [{cls, label, value, enabled, id}]"""
    out = []
    for w in walk(win):
        cls = type(w).__name__
        if not any(k in cls for k in kinds):
            continue
        d = {"cls": cls, "label": _label(w), "enabled": w.IsEnabled(), "shown": w.IsShown(), "id": w.GetId()}
        for getter in ("GetValue", "GetStringSelection"):
            try:
                d["value"] = getattr(w, getter)()
                break
            except Exception:
                pass
        out.append(d)
    return out


def find(win, cls_part, label_part):
    hits = [w for w in walk(win) if cls_part in type(w).__name__ and label_part.lower() in _label(w).lower()]
    if not hits:
        raise LookupError("no %s with label like %r" % (cls_part, label_part))
    return hits[0]


def set_check(win, label_part, value=True):
    """tick/untick a checkbox by label and fire its event like a user click"""
    cb = find(win, "CheckBox", label_part)
    if cb.GetValue() != value:
        cb.SetValue(value)
        ev = wx.CommandEvent(wx.wxEVT_CHECKBOX, cb.GetId())
        ev.SetEventObject(cb)
        ev.SetInt(1 if value else 0)
        cb.GetEventHandler().ProcessEvent(ev)
    return {"label": _label(cb), "value": cb.GetValue()}


def press(win, label_part, later=True):
    """press a button by label. later=True posts the click so a snippet can return before any modal step runs"""
    btn = find(win, "Button", label_part)
    ev = wx.CommandEvent(wx.wxEVT_BUTTON, btn.GetId())
    ev.SetEventObject(btn)
    if later:
        wx.CallAfter(btn.GetEventHandler().ProcessEvent, ev)
    else:
        btn.GetEventHandler().ProcessEvent(ev)
    return {"pressed": _label(btn)}


def menu_items(frame):
    """['Tools > Update PCB from Schematic...', ...]"""
    out = []
    mb = frame.GetMenuBar()

    def rec(menu, prefix):
        for it in menu.GetMenuItems():
            if it.IsSeparator():
                continue
            name = prefix + it.GetItemLabelText()
            if it.GetSubMenu():
                rec(it.GetSubMenu(), name + " > ")
            else:
                out.append(name)
    for i in range(mb.GetMenuCount()):
        rec(mb.GetMenu(i), _menu_label(mb, i) + " > ")
    return out


def menu(frame, path):
    """run a menu command by path like 'Tools > Update PCB from Schematic' (posted, returns immediately)"""
    parts = [p.strip().lower() for p in path.split(">")]
    mb = frame.GetMenuBar()
    m = None
    for i in range(mb.GetMenuCount()):
        if _menu_label(mb, i).lower() == parts[0]:
            m = mb.GetMenu(i)
    if m is None:
        raise LookupError("no menu %r" % parts[0])
    item = None
    for part in parts[1:]:
        item = next((it for it in m.GetMenuItems() if not it.IsSeparator()
                     and it.GetItemLabelText().lower().rstrip(".").startswith(part.rstrip("."))), None)
        if item is None:
            raise LookupError("no item %r under %r" % (part, path))
        if item.GetSubMenu():
            m = item.GetSubMenu()
    owner = item.GetMenu()

    def fire():
        # KiCad's ACTION_MENU handles wxEVT_MENU on the menu itself; plain wx menus go to the frame
        ev = wx.CommandEvent(wx.wxEVT_MENU, item.GetId())
        ev.SetEventObject(owner)
        if not owner.ProcessEvent(ev):
            ev.SetEventObject(frame)
            frame.GetEventHandler().ProcessEvent(ev)
    wx.CallAfter(fire)
    return {"posted": item.GetItemLabelText(), "enabled": item.IsEnabled()}


def close(win, ok=False):
    """close a dialog (EndModal with OK/CANCEL if modal, else Close)"""
    if getattr(win, "IsModal", lambda: False)():
        wx.CallAfter(win.EndModal, wx.ID_OK if ok else wx.ID_CANCEL)
    else:
        wx.CallAfter(win.Close)
    return {"closing": win.GetTitle()}


# ---- native Windows dialogs (wxMessageBox / KiCad's KIDIALOG confirmations are not wx top-level windows)
_IDS = {"ok": 1, "cancel": 2, "abort": 3, "retry": 4, "ignore": 5, "yes": 6, "no": 7, "close": 8}


def _native():
    import ctypes
    import ctypes.wintypes as wt
    import os
    u = ctypes.windll.user32
    me = os.getpid()
    found = []
    wxh = set()
    for w in wx.GetTopLevelWindows():  # wx dialogs are #32770 too; only list the ones wx does not own
        try:
            wxh.add(int(w.GetHandle()))
        except Exception:
            pass

    def text(h):
        b = ctypes.create_unicode_buffer(512)
        u.GetWindowTextW(h, b, 512)
        return b.value

    def cls(h):
        b = ctypes.create_unicode_buffer(128)
        u.GetClassNameW(h, b, 128)
        return b.value

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def top(h, _):
        pid = wt.DWORD()
        u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == me and u.IsWindowVisible(h) and cls(h) == "#32770" and int(h or 0) not in wxh:
            kids = []

            @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
            def kid(c, _):
                kids.append((c, cls(c), text(c)))
                return True
            u.EnumChildWindows(h, kid, 0)
            found.append({"hwnd": h, "title": text(h), "children": kids})
        return True
    u.EnumWindows(top, 0)
    return u, found


def native_dialogs():
    """visible native dialogs of this KiCad process: [{title, kind, texts, buttons}]. Task dialogs (most KiCad
    prompts) draw their text in DirectUI, so only the title is readable; classic message boxes give texts too."""
    _, found = _native()
    out = []
    for d in found:
        task = any(c[1] == "DirectUIHWND" for c in d["children"])
        out.append({"title": d["title"], "kind": "task" if task else "classic",
                    "texts": [t for _, c, t in d["children"] if c == "Static" and t],
                    "buttons": [t.replace("&", "") for _, c, t in d["children"] if c == "Button" and t]})
    return out


def native_press(title_part, button):
    """answer a native dialog: button is ok/cancel/yes/no/abort/retry/ignore/close, or a classic button's label.
    Posted, so it takes effect once the snippet returns."""
    u, found = _native()
    hits = [d for d in found if title_part.lower() in d["title"].lower()]
    if not hits:
        raise LookupError("no native dialog titled like %r; open: %r" % (title_part, [d["title"] for d in found]))
    d = hits[0]
    b = button.lower()
    for c, cl, t in d["children"]:
        if cl == "Button" and t.replace("&", "").lower() == b:
            u.PostMessageW(c, 0x00F5, 0, 0)  # BM_CLICK
            return {"dialog": d["title"], "clicked": t.replace("&", "")}
    if b not in _IDS:
        raise LookupError("no button %r in %r" % (button, d["title"]))
    if any(cl == "DirectUIHWND" for _, cl, _t in d["children"]):
        u.PostMessageW(d["hwnd"], 0x0400 + 102, _IDS[b], 0)  # TDM_CLICK_BUTTON
    else:
        u.PostMessageW(d["hwnd"], 0x0111, _IDS[b], 0)  # WM_COMMAND
    return {"dialog": d["title"], "sent": b}
