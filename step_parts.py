"""Read the Creo STEP assembly and write one STL + mass properties per solid instance.

python step_parts.py cad/ass_finale_asm.stp cad/parts
Output (CAD frame, mm, unit density):  out_dir/parts.json, out_dir/NN_<arm>_<part>.stl
"""
import sys, json, os
import numpy as np
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location
from OCP.TopAbs import TopAbs_SOLID
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Writer
from OCP.IFSelect import IFSelect_RetDone

step, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
doc = TDocStd_Document(TCollection_ExtendedString("doc"))
r = STEPCAFControl_Reader()
r.SetNameMode(True)
assert r.ReadFile(step) == IFSelect_RetDone
r.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())


def name(lab):
    a = TDataStd_Name()
    return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"


parts = []


def walk(lab, loc, path):
    if st.IsAssembly_s(lab):
        comps = Sequence_TDF_Label()
        st.GetComponents_s(lab, comps)
        for i in range(1, comps.Length() + 1):
            c = comps.Value(i)
            ref = TDF_Label()
            st.GetReferredShape_s(c, ref)
            walk(ref, loc.Multiplied(st.GetLocation_s(c)), path + [name(ref)])
        return
    shape = st.GetShape_s(lab)
    if shape.ShapeType() != TopAbs_SOLID:
        return
    shape = shape.Moved(loc)
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    c = p.CentreOfMass()
    M = p.MatrixOfInertia()
    I = np.array([[M.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    group = path[1] if len(path) > 2 else "ROOT"
    part = path[-2] if len(path) >= 2 else name(lab)
    idx = len(parts)
    fn = f"{idx:02d}_{group}_{part}.stl"
    BRepMesh_IncrementalMesh(shape, 1.0, False, 0.5, True)
    w = StlAPI_Writer(); w.ASCIIMode = False; w.Write(shape, os.path.join(outdir, fn))
    parts.append(dict(idx=idx, group=group, part=part, stl=fn, volume_mm3=p.Mass(),
                      com_mm=[c.X(), c.Y(), c.Z()], inertia_mm5=I.tolist()))


free = Sequence_TDF_Label()
st.GetFreeShapes(free)
for i in range(1, free.Length() + 1):
    walk(free.Value(i), TopLoc_Location(), [name(free.Value(i))])
json.dump(parts, open(os.path.join(outdir, "parts.json"), "w"), indent=1)
for q in parts:
    w, v = np.linalg.eigh(np.array(q["inertia_mm5"]))
    print(f"{q['idx']:2d} {q['group']:22s} {q['part']:13s} vol {q['volume_mm3'] / 1e3:8.1f} cm3 "
          f"com {np.round(q['com_mm'], 1)}  smallest-inertia axis {np.round(v[:, 0], 3)}")
