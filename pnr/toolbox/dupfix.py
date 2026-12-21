"""pnr/toolbox/dupfix.py - footprints with a duplicated reference (ideas100 I097).

The board extract keys footprints by reference, so a board whose footprints share a reference (test board S: 149
"STITCH1" GND stitching-via footprints) keeps only one of them; the others are missing from the router model and
the exact judge, while KiCad DRC sees them (I019 + I021 note: 169 of test board S's 196 KiCad errors are tracks on
STITCH1 pads).  add_duplicates() reads the .kicad_pcb, finds the footprint instances the extract dropped and adds
them as copies of the kept instance (same library id and rotation), translated: '<ref>#<k>'.
"""
import copy, json, os, re

FP = re.compile(r'^\t\(footprint "([^"]+)"', re.M)
AT = re.compile(r'^\t\t\(at ([-\d.]+) ([-\d.]+)(?: ([-\d.]+))?\)', re.M)
REF = re.compile(r'\(property "Reference" "([^"]*)"')
PADNET = re.compile(r'\(pad "([^"]*)"[^\n]*\n(?:\t\t\t[^\n]*\n)*?\t\t\t\(net \d+ "([^"]*)"\)')


def instances(pcb_text):
    out = []
    starts = [m.start() for m in FP.finditer(pcb_text)] + [len(pcb_text)]
    for a, b in zip(starts, starts[1:]):
        blk = pcb_text[a:b]
        lib = FP.match(blk).group(1)
        at = AT.search(blk)
        ref = REF.search(blk)
        if not at or not ref:
            continue
        out.append(dict(lib=lib, ref=ref.group(1), x=float(at.group(1)), y=float(at.group(2)),
                        rot=float(at.group(3) or 0.0), nets=sorted(PADNET.findall(blk))))
    return out


def _shift_poly(poly, dx, dy):
    if isinstance(poly, list):
        return [_shift_poly(p, dx, dy) for p in poly]
    if isinstance(poly, dict):
        return {k: _shift_poly(v, dx, dy) for k, v in poly.items()}
    return poly


def _shift_ring(r, dx, dy):
    return [[p[0] + dx, p[1] + dy] for p in r]


def add_duplicates(bd, pcb_path):
    """add the dropped duplicate-reference footprints to bd["fps"] (in place).  Returns the number added."""
    txt = open(pcb_path, encoding="utf-8").read()
    n = 0
    for k, ins in enumerate(instances(txt)):
        f = bd["fps"].get(ins["ref"])
        if f is None:
            continue
        if abs(f["x"] - ins["x"]) < 1e-3 and abs(f["y"] - ins["y"]) < 1e-3:
            continue
        if f.get("fpid") != ins["lib"] or abs((f.get("rot") or 0.0) - ins["rot"]) > 1e-6:
            continue
        if sorted((p["num"], p["net"] or "") for p in f["pads"] if p.get("net")) != ins["nets"]:
            continue                      # a real part with other nets: not a copy (left to the extract)
        dx, dy = ins["x"] - f["x"], ins["y"] - f["y"]
        g = copy.deepcopy(f)
        g["x"], g["y"] = ins["x"], ins["y"]
        for p in g["pads"]:
            p["x"] += dx; p["y"] += dy
            if p.get("poly"):
                p["poly"] = [dict(outer=_shift_ring(q["outer"], dx, dy), holes=[_shift_ring(h, dx, dy) for h in q.get("holes", [])])
                             for q in p["poly"]]
        bd["fps"]["%s#%d" % (ins["ref"], k)] = g
        n += 1
    return n


def patch_wb():
    """make wb.load_board add the duplicates (every Router the toolbox builds, windows included)."""
    import wb
    import paths
    if getattr(wb, "_dupfix", False):
        return
    orig = wb.load_board
    man = paths.manifest()

    def load_board(board):
        bd = orig(board)
        pcb = os.path.join(paths.board_dir(board), man[board]["pcb"])
        bd["_dupfix"] = add_duplicates(bd, pcb)
        return bd
    wb.load_board = load_board
    wb._dupfix = True
    wb._CTX.clear()
