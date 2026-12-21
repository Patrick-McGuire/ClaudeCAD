"""apply.py (KiCad python) <stripped.kicad_pcb> <route.json> <out.kicad_pcb> [--no-fill]

Adds the routed tracks and vias to a stripped board (strip.py) and refills every zone with KiCad's own filler,
so the human zone definitions (nets, layers, priorities, clearances, thermals) are rebuilt exactly.
"""
import sys, os, json
import pcbnew
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kq  # noqa: F401,E402

src, route, dst = sys.argv[1:4]
b = pcbnew.LoadBoard(src)
r = json.load(open(route))
FM = pcbnew.FromMM
lid = {b.GetLayerName(l): l for l in b.GetEnabledLayers().CuStack()}



def net_of(name):
    n = b.FindNet(name) if name else None
    if n is None:
        raise SystemExit("unknown net %r" % name)
    return n


cu = list(b.GetEnabledLayers().CuStack())
for s in r["segments"]:
    t = pcbnew.PCB_TRACK(b)
    t.SetStart(pcbnew.VECTOR2I(FM(s["a"][0]), FM(s["a"][1])))
    t.SetEnd(pcbnew.VECTOR2I(FM(s["b"][0]), FM(s["b"][1])))
    t.SetWidth(FM(s["w"]))
    t.SetLayer(lid[s["layer"]])
    t.SetNet(net_of(s["net"]))
    b.Add(t)
    t.thisown = 0
for v in r["vias"]:
    t = pcbnew.PCB_VIA(b)
    t.SetPosition(pcbnew.VECTOR2I(FM(v["x"]), FM(v["y"])))
    t.SetViaType(pcbnew.VIATYPE_THROUGH)
    t.SetLayerPair(cu[0], cu[-1])
    t.SetWidth(FM(v["d"]))
    t.SetDrill(FM(v["drill"]))
    t.SetNet(net_of(v["net"]))
    b.Add(t)
    t.thisown = 0
if "--no-fill" not in sys.argv:
    f = pcbnew.ZONE_FILLER(b)
    f.Fill(b.Zones())
tmp = dst + ".tmp.kicad_pcb"
b.Save(tmp)
os.replace(tmp, dst)
print("applied %d segments, %d vias -> %s" % (len(r["segments"]), len(r["vias"]), dst))
