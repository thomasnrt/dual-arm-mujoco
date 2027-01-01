"""Find the flat inner face of each grabbing plate (PIECE_DOF6) -> parts/palms.json (CAD frame, mm)."""
import sys, json, os
import numpy as np

d = sys.argv[1]
parts = json.load(open(os.path.join(d, "parts.json")))
MID_X = 200.7


def read_stl(path):
    b = open(path, "rb").read()
    n = int.from_bytes(b[80:84], "little")
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")]))
    return a["v"].astype(float)


out = {}
for p in parts:
    if p["part"] != "PIECE_DOF6":
        continue
    v = read_stl(os.path.join(d, p["stl"]))
    cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2
    ok = area > 1e-9
    v, cr, area = v[ok], cr[ok], area[ok]
    nrm = cr / (2 * area[:, None])
    cen = v.mean(axis=1)
    inward = -np.sign(p["com_mm"][0] - MID_X)          # towards the robot's midline (CAD x)
    best = None
    for i in np.argsort(-area)[:400]:                  # candidate face normals
        n0 = nrm[i]
        if n0[0] * inward < 0.3:
            continue
        same = nrm @ n0 > 0.999
        a = area[same].sum()
        if best is None or a > best[0]:
            best = (a, n0)
    n0 = best[1]
    same = nrm @ n0 > 0.999
    h = cen[same] @ n0
    top = same.copy()
    top[same] = h > h.max() - 6.0                      # outermost plane along the normal
    n = (area[top, None] * nrm[top]).sum(0); n /= np.linalg.norm(n)
    c = (area[top, None] * cen[top]).sum(0) / area[top].sum()
    # plate edges: smallest bounding rectangle of the face in its own plane
    e1 = np.cross(n, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    pts = v[top].reshape(-1, 3) - c
    uv = np.stack([pts @ e1, pts @ e2], 1)
    best = None
    for a in np.radians(np.arange(0, 90, 0.25)):
        u = np.array([np.cos(a), np.sin(a)]); w = np.array([-u[1], u[0]])
        pu, pw = uv @ u, uv @ w
        A = (pu.max() - pu.min()) * (pw.max() - pw.min())
        if best is None or A < best[0]:
            best = (A, a, (pu.max() + pu.min()) / 2, (pw.max() + pw.min()) / 2,
                    (pu.max() - pu.min()) / 2, (pw.max() - pw.min()) / 2)
    _, a, cu, cw, hu, hw = best
    u3 = np.cos(a) * e1 + np.sin(a) * e2
    w3 = np.cross(n, u3)
    rc = c + cu * u3 + cw * w3
    out[p["group"]] = dict(normal=n.tolist(), centre_mm=rc.tolist(), edge_u=u3.tolist(),
                           half_mm=[hu, hw], area_mm2=float(area[top].sum()))
    print(p["group"], "n", np.round(n, 3), "centre", np.round(rc, 1), "(centroid", np.round(c, 1), ")",
          "edge", np.round(u3, 3), f"size {2 * hu:.1f} x {2 * hw:.1f} mm")
json.dump(out, open(os.path.join(d, "palms.json"), "w"), indent=1)
