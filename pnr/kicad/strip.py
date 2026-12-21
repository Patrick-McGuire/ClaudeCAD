"""strip.py <in.kicad_pcb> <out.kicad_pcb> [--keep-zones-filled]

Text-level strip of a KiCad 9 board for routing: removes every top-level (segment ...), (arc ...) and (via ...)
and the (filled_polygon ...) fills inside zones, plus KiCad teardrop zones (fillets of the removed tracks / vias;
counted with the tracks).  Footprints, zone definitions, rule areas, graphics and the
outline stay byte-identical.  (Removing items through the pcbnew API corrupts KiCad 9's SWIG wrappers.)
Pure Python, no KiCad needed.
"""
import sys, os

DROP_TOP = (b"segment", b"arc", b"via")


def scan(buf, i):
    """index just past the s-expression starting at buf[i] == '('."""
    depth = 0; n = len(buf); q = False
    while i < n:
        c = buf[i]
        if q:
            if c == 0x5C:      # backslash escape inside strings
                i += 2; continue
            if c == 0x22:
                q = False
        elif c == 0x22:
            q = True
        elif c == 0x28:
            depth += 1
        elif c == 0x29:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced s-expression")


def head(buf, i):
    j = i + 1
    while buf[j] in b" \t\r\n":
        j += 1
    k = j
    while buf[k] not in b" \t\r\n()":
        k += 1
    return buf[j:k]


def children(buf, a, b):
    """(start, end) of direct child lists of the s-expression buf[a:b]."""
    out = []; i = a + 1; q = False
    while i < b - 1:
        c = buf[i]
        if q:
            if c == 0x5C:
                i += 2; continue
            if c == 0x22:
                q = False
        elif c == 0x22:
            q = True
        elif c == 0x28:
            e = scan(buf, i); out.append((i, e)); i = e; continue
        i += 1
    return out


def strip(buf, keep_fills=False):
    top = buf.index(b"(")
    end = scan(buf, top)
    kids = children(buf, top, end)
    out = [buf[:top + 1]]
    pos = top + 1
    nseg = nfill = 0
    for (a, e) in kids:
        h = head(buf, a)
        # KiCad teardrop zones ((attr (teardrop ...))) are fillets of the human tracks / vias: stale copper once those
        # are gone (a via teardrop is left floating), so they go with them
        if h in DROP_TOP or (h == b"zone" and not keep_fills and b"(teardrop" in buf[a:e]):
            out.append(buf[pos:a].rstrip(b" \t") if False else buf[pos:a])
            # drop the item and the whitespace line it sat on
            pos = e
            while pos < len(buf) and buf[pos] in b" \t":
                pos += 1
            if pos < len(buf) and buf[pos:pos + 2] == b"\r\n":
                pos += 2
            elif pos < len(buf) and buf[pos:pos + 1] == b"\n":
                pos += 1
            nseg += 1
            # also remove the indentation before the dropped item
            last = out[-1]
            k = len(last)
            while k > 0 and last[k - 1:k] in (b" ", b"\t"):
                k -= 1
            out[-1] = last[:k]
            continue
        if h == b"zone" and not keep_fills:
            out.append(buf[pos:a])
            zk = children(buf, a, e)
            zp = a
            parts = []
            for (za, ze) in zk:
                if head(buf, za) in (b"filled_polygon", b"fill_segments"):
                    seg = buf[zp:za]
                    k = len(seg)
                    while k > 0 and seg[k - 1:k] in (b" ", b"\t", b"\n", b"\r"):
                        k -= 1
                    parts.append(seg[:k]); zp = ze; nfill += 1
            parts.append(buf[zp:e])
            out.append(b"".join(parts))
            pos = e
            continue
    out.append(buf[pos:])
    return b"".join(out), nseg, nfill


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    buf = open(src, "rb").read()
    res, nseg, nfill = strip(buf, "--keep-zones-filled" in sys.argv)
    tmp = dst + ".tmp"
    open(tmp, "wb").write(res)
    os.replace(tmp, dst)
    print("stripped %d tracks/arcs/vias, %d zone fills" % (nseg, nfill))
