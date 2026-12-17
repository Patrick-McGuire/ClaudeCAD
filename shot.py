"""Screenshot a top-level window (default: the KiCad PCB editor) to PNG, using only ctypes + zlib."""
import ctypes
import ctypes.wintypes as wt
import datetime
import os
import struct
import tempfile
import zlib

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
try:
    user32.SetProcessDPIAware()
except Exception:
    pass


def find_window(title_part):
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(h, _):
        if user32.IsWindowVisible(h):
            n = user32.GetWindowTextLengthW(h)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, buf, n + 1)
            if title_part in buf.value:
                found.append(h)
        return True
    user32.EnumWindows(cb, 0)
    return found[0] if found else None


def png_bytes(w, h, bgra):
    raw = bytearray()
    stride = w * 4
    for y in range(h):
        row = bgra[y * stride:(y + 1) * stride]
        raw.append(0)
        rgb = bytearray(w * 3)
        rgb[0::3] = row[2::4]
        rgb[1::3] = row[1::4]
        rgb[2::3] = row[0::4]
        raw += rgb

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def capture(out=None, title="PCB Editor"):
    h = find_window(title)
    if not h:
        raise RuntimeError("window '%s' not found" % title)
    r = wt.RECT()
    user32.GetWindowRect(h, ctypes.byref(r))
    w, ht = r.right - r.left, r.bottom - r.top
    hdc = user32.GetWindowDC(h)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, ht)
    gdi32.SelectObject(mdc, bmp)
    # PrintWindow with PW_RENDERFULLCONTENT (2) captures even if covered; fall back to BitBlt of the screen
    if not user32.PrintWindow(h, mdc, 2):
        sdc = user32.GetDC(0)
        gdi32.BitBlt(mdc, 0, 0, w, ht, sdc, r.left, r.top, 0x00CC0020)
        user32.ReleaseDC(0, sdc)

    class BMI(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                    ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD)]
    bi = BMI(ctypes.sizeof(BMI), w, -ht, 1, 32, 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(w * ht * 4)
    gdi32.GetDIBits(mdc, bmp, 0, ht, buf, ctypes.byref(bi), 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(h, hdc)
    if out is None:
        d = os.path.join(tempfile.gettempdir(), "kicad_claude_shots")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, "pcb_%s.png" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    with open(out, "wb") as f:
        f.write(png_bytes(w, ht, buf.raw))
    return out


if __name__ == "__main__":
    print(capture())
