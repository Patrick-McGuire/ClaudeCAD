"""zonestats.py (KiCad python) <filled.kicad_pcb> <out.json>: per zone and layer, the filled island count and area."""
import json
import os
import sys

import pcbnew

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kq  # noqa: F401,E402  (switch off wx assert popups; without it a KiCad assert dialog hangs headless runs)

b = pcbnew.LoadBoard(sys.argv[1])
out = []
for z in b.Zones():
    if z.GetIsRuleArea():
        continue
    for lid in z.GetLayerSet().Seq():
        if not z.HasFilledPolysForLayer(lid):
            continue
        P = z.GetFilledPolysList(lid)
        n = P.OutlineCount()
        area = sum(P.Outline(i).Area() for i in range(n)) / 1e12 if n else 0.0
        holes = sum(P.HoleCount(i) for i in range(n))
        out.append(dict(net=z.GetNetname(), layer=b.GetLayerName(lid), prio=z.GetAssignedPriority(), islands=n,
                        holes=holes, area_mm2=round(area, 4)))
json.dump(sorted(out, key=lambda d: (d["net"], d["layer"], d["prio"], -d["area_mm2"])), open(sys.argv[2], "w"), indent=1)
