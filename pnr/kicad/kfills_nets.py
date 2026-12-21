"""kfills_nets.py (KiCad python) <filled.kicad_pcb> <out.json> <net> [<net> ...]

Dumps KiCad's own zone fill of the given nets (the board as apply.py saved it, zones refilled):
{net: [[layer name, [[outer ring], [hole ring], ...]], ...]} in mm.  Read only.
"""
import json, sys
import pcbnew

src, out = sys.argv[1:3]
nets = set(sys.argv[3:])
b = pcbnew.LoadBoard(src)
TM = pcbnew.ToMM
res = {}
for z in b.Zones():
    if z.GetIsRuleArea() or z.GetNetname() not in nets:
        continue
    for l in z.GetLayerSet().CuStack():
        if not z.HasFilledPolysForLayer(l):
            continue
        ps = z.GetFilledPolysList(l)
        for k in range(ps.OutlineCount()):
            rings = []
            o = ps.Outline(k)
            rings.append([[TM(o.CPoint(i).x), TM(o.CPoint(i).y)] for i in range(o.PointCount())])
            for h in range(ps.HoleCount(k)):
                H = ps.Hole(k, h)
                rings.append([[TM(H.CPoint(i).x), TM(H.CPoint(i).y)] for i in range(H.PointCount())])
            res.setdefault(z.GetNetname(), []).append([b.GetLayerName(l), rings])
json.dump(res, open(out, "w"))
