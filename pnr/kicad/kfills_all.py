"""kfills_all.py (KiCad python) <board.kicad_pcb> <out.json> [--refill]   (ideas100 I064)

Dumps every copper zone's filled polygons per layer, {layer: {net: [[outer, [holes...]], ...]}} in mm (the
ideas8 dump_fills.py format).  --refill refills every zone with KiCad's own filler first (in memory, never saved):
used for the human boards, whose saved fill may be stale.  Read-only on the board file.
"""
import sys, os, json
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kq  # noqa: F401,E402

src, out = sys.argv[1], sys.argv[2]
b = pcbnew.LoadBoard(src)
zones = [z for z in b.Zones() if not z.GetIsRuleArea() and z.GetNetCode() > 0]
if "--refill" in sys.argv or (zones and not any(z.IsFilled() for z in zones)):
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
res = {}
S = 1e-6


def chain(c):
    return [[round(c.CPoint(j).x * S, 4), round(c.CPoint(j).y * S, 4)] for j in range(c.PointCount())]


for z in zones:
    if hasattr(z, "IsTeardropArea") and z.IsTeardropArea():
        continue
    net = z.GetNetname()
    for lay in z.GetLayerSet().Seq():
        if not pcbnew.IsCopperLayer(lay):
            continue
        ps = z.GetFilledPolysList(lay)
        if ps is None:
            continue
        ln = b.GetLayerName(lay)
        for i in range(ps.OutlineCount()):
            outer = chain(ps.Outline(i))
            holes = [chain(ps.Hole(i, h)) for h in range(ps.HoleCount(i))]
            res.setdefault(ln, {}).setdefault(net, []).append([outer, holes])
tmp = out + ".tmp"
json.dump(res, open(tmp, "w"))
os.replace(tmp, out)
print(os.path.basename(src), {l: {n: len(v) for n, v in d.items()} for l, d in res.items()})
