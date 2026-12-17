"""Get the user's attention: an always-on-top yellow box with a message, and a try at raising the Claude window.

    python notify.py "Update done - please check the Claude chat"
The box stays until clicked (or --timeout seconds). Clicking it tries to bring the Claude desktop app to the front.
"""
import ctypes
import ctypes.wintypes as wt
import sys
import tkinter as tk

msg = sys.argv[1] if len(sys.argv) > 1 else "Claude needs you - please check the chat"
timeout = None
if "--timeout" in sys.argv:
    timeout = float(sys.argv[sys.argv.index("--timeout") + 1])

user32 = ctypes.windll.user32


def raise_claude():
    hits = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(h, _):
        if user32.IsWindowVisible(h):
            n = user32.GetWindowTextLengthW(h)
            b = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, b, n + 1)
            if b.value == "Claude" or b.value.startswith("Claude "):
                hits.append(h)
        return True
    user32.EnumWindows(cb, 0)
    for h in hits[:1]:
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)
        user32.SetForegroundWindow(h)


def open_boxes():
    n = [0]

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(h, _):
        b = ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(h, b, 64)
        if b.value == "claude-notify" and user32.IsWindowVisible(h):
            n[0] += 1
        return True
    user32.EnumWindows(cb, 0)
    return n[0]


stack = open_boxes()  # boxes already showing: put this one below them
root = tk.Tk()
root.title("claude-notify")
root.overrideredirect(True)
root.attributes("-topmost", True)
root.configure(bg="#ffd400")
frame = tk.Frame(root, bg="#ffd400", padx=22, pady=16, highlightbackground="#806a00", highlightthickness=3)
frame.pack()
tk.Label(frame, text="Claude", bg="#ffd400", fg="#3a3000", font=("Segoe UI", 11, "bold")).pack(anchor="w")
tk.Label(frame, text=msg, bg="#ffd400", fg="#1a1500", font=("Segoe UI", 14), wraplength=520, justify="left").pack(
    anchor="w", pady=(4, 10))
tk.Label(frame, text="click to open the chat", bg="#ffd400", fg="#5a4b00", font=("Segoe UI", 9)).pack(anchor="w")


def done(_=None):
    root.destroy()
    raise_claude()


for w in (root, frame) + tuple(frame.winfo_children()):
    w.bind("<Button-1>", done)
root.update_idletasks()
sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
w, h = root.winfo_width(), root.winfo_height()
root.geometry("+%d+%d" % ((sw - w) // 2, int(sh * 0.12) + stack * (h + 12)))
if timeout:
    root.after(int(timeout * 1000), root.destroy)
root.mainloop()
