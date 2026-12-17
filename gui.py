"""GUI automation for KiCad windows: click at screenshot coordinates, send keys/text, find named controls.

Only for display/preference settings the IPC API can't reach. Coordinates are pixels in the window screenshot
returned by shot.capture() for the same window (top-left of the window = 0,0). Every action brings the KiCad window to
the front first and returns a fresh screenshot path so the result can be checked.
"""
import ctypes
import ctypes.wintypes as wt
import json
import subprocess
import time

import shot

user32 = ctypes.windll.user32
try:
    user32.SetProcessDPIAware()
except Exception:
    pass

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_KEYUP, KEYEVENTF_UNICODE = 0x0002, 0x0004
MOUSEEVENTF = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}
VK = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "enter": 0x0D, "esc": 0x1B, "escape": 0x1B,
      "tab": 0x09, "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "home": 0x24, "end": 0x23,
      "pgup": 0x21, "pgdn": 0x22, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "insert": 0x2D}
for i in range(1, 13):
    VK["f%d" % i] = 0x6F + i


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _U(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _U)]


def _send(inputs):
    arr = (INPUT * len(inputs))(*inputs)
    user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def _key(vk=0, scan=0, flags=0):
    i = INPUT(type=INPUT_KEYBOARD)
    i.u.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    return i


def _mouse(flags):
    i = INPUT(type=INPUT_MOUSE)
    i.u.mi = MOUSEINPUT(0, 0, 0, flags, 0, 0)
    return i


def window(title="PCB Editor"):
    h = shot.find_window(title)
    if not h:
        raise RuntimeError("window '%s' not found" % title)
    r = wt.RECT()
    user32.GetWindowRect(h, ctypes.byref(r))
    return h, r


def focus(h):
    user32.ShowWindow(h, 5)
    # Alt tap lets SetForegroundWindow succeed from a background process
    _send([_key(VK["alt"]), _key(VK["alt"], 0, KEYEVENTF_KEYUP)])
    user32.SetForegroundWindow(h)
    time.sleep(0.15)
    fg = user32.GetForegroundWindow()
    # the target (or one of its popups/dialogs) must really be in front, or the input would go to another app
    if fg != h and user32.GetAncestor(fg, 3) != h and user32.GetWindow(fg, 4) != h:
        raise RuntimeError("KiCad window is not in front (another app has focus); not sending input")


def click(x, y, button="left", double=False, title="PCB Editor"):
    h, r = window(title)
    focus(h)
    user32.SetCursorPos(int(r.left + x), int(r.top + y))
    time.sleep(0.05)
    down, up = MOUSEEVENTF[button]
    seq = [_mouse(down), _mouse(up)] * (2 if double else 1)
    _send(seq)
    time.sleep(0.4)
    return shot.capture(None, title)


def keys(combo, title="PCB Editor"):
    """'alt+v', 'ctrl+shift+s', 'esc', 'f8', single letters; several separated by spaces: 'alt+v z'"""
    h, r = window(title)
    focus(h)
    for chord in combo.split():
        parts = chord.lower().split("+")
        vks = []
        for p in parts:
            if p in VK:
                vks.append(VK[p])
            elif len(p) == 1:
                vks.append(ord(p.upper()) if p.isalnum() else (user32.VkKeyScanW(ord(p)) & 0xFF))
            else:
                raise ValueError("unknown key %s" % p)
        _send([_key(v) for v in vks] + [_key(v, 0, KEYEVENTF_KEYUP) for v in reversed(vks)])
        time.sleep(0.15)
    time.sleep(0.3)
    return shot.capture(None, title)


def type_text(text, title="PCB Editor"):
    h, r = window(title)
    focus(h)
    seq = []
    for ch in text:
        seq += [_key(0, ord(ch), KEYEVENTF_UNICODE), _key(0, ord(ch), KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)]
    _send(seq)
    time.sleep(0.3)
    return shot.capture(None, title)


PS_FIND = r"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$h = [IntPtr]%d
$root = [System.Windows.Automation.AutomationElement]::FromHandle($h)
$all = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
$out = @()
foreach ($e in $all) { $n = $e.Current.Name; if ($n -and $n -like '*%s*') { $b = $e.Current.BoundingRectangle
  $out += @{name=$n; type=$e.Current.ControlType.ProgrammaticName; x=[int]$b.X; y=[int]$b.Y; w=[int]$b.Width; h=[int]$b.Height} } }
$out | ConvertTo-Json -Compress
"""


def find(name, title="PCB Editor"):
    """named controls (UI Automation) matching `name`, as window-screenshot coordinates with their centre"""
    h, r = window(title)
    ps = PS_FIND % (h, name.replace("'", "''"))
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    txt = res.stdout.strip()
    if not txt:
        return []
    items = json.loads(txt)
    if isinstance(items, dict):
        items = [items]
    out = []
    for it in items:
        x, y = it["x"] - r.left, it["y"] - r.top
        out.append({"name": it["name"], "x": x, "y": y, "w": it["w"], "h": it["h"],
                    "center": [x + it["w"] // 2, y + it["h"] // 2]})
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(find(sys.argv[1] if len(sys.argv) > 1 else "Locked"), indent=1))
