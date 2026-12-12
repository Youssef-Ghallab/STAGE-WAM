"""Cell weights for the focused updates: the noise-normalized VFD of every task x phase cell.

  weight(cell) = mean_anchors(VFD_student_teacher) / mean_anchors(VFD_teacher_noise_floor)
VFD_student_teacher (pair run): mean over the last 3 sampler steps and both owners of w_k ||u_T - u_S||^2, w = t / (1 - t).
Floor (floor run): (1 + 1/sigma_k)^2 ||x0(z1) - x0(z2)||^2, weighted the same way. Writes cell_weights.json, cell_scores.json, cell_weights.md.

  python -m star.vfd.weights --pair pair_*.npz --floor floor_*.npz --out VFD
"""

import argparse
import json
from pathlib import Path

import numpy as np

D = 112

def load(paths):
    zs = [np.load(p, allow_pickle=True) for p in paths]
    out = {k: np.concatenate([z[k] for z in zs]) for k in ("vel", "task", "phase", "sample_id")}
    out["times"], out["sigmas"] = zs[0]["times"].astype(np.float64), zs[0]["sigmas"].astype(np.float64)
    if "x0" in zs[0].files:
        out["x0"] = np.concatenate([z["x0"] for z in zs])
    return out

def cell_scores(pair, floor, final_steps=3):
    order = {s: i for i, s in enumerate(pair["sample_id"])}
    idx = np.array([order[s] for s in floor["sample_id"]])
    pv, task, phase = pair["vel"][idx], floor["task"], floor["phase"]
    assert (pair["task"][idx] == task).all() and (pair["phase"][idx] == phase).all()
    t, sig = pair["times"], pair["sigmas"]
    K = len(t); w = t / (1 - t); sel = slice(K - final_steps, K); n = len(task)
    flat = pv.reshape(n, 2, 2, K, D).astype(np.float64)
    d_st = np.square(flat[:, :, 0] - flat[:, :, 1]).sum(-1)
    vfd_st = (w[sel] * d_st[:, :, sel]).mean(axis=(1, 2))
    x0 = floor["x0"].reshape(n, 2, K, D).astype(np.float64)
    d_tt = ((1 + 1 / sig) ** 2)[None, :] * np.square(x0[:, 0] - x0[:, 1]).sum(-1)
    vfd_fl = (w[sel][None, :] * d_tt[:, sel]).mean(axis=1)
    cells = {}
    for tk in sorted(set(task.tolist())):
        for ph in sorted(set(phase.tolist())):
            m = (task == tk) & (phase == ph)
            if m.any():
                cells[f"{tk}:{ph}"] = {"n": int(m.sum()), "vfd_st": float(vfd_st[m].mean()), "vfd_floor": float(vfd_fl[m].mean()),
                                       "weight": float(vfd_st[m].mean() / vfd_fl[m].mean())}
    return cells

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, nargs="+", required=True)
    ap.add_argument("--floor", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--final-steps", type=int, default=3)
    a = ap.parse_args()
    cells = cell_scores(load(a.pair), load(a.floor), a.final_steps)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cell_weights.json").write_text(json.dumps({k: round(v["weight"], 4) for k, v in cells.items()}, indent=1) + "\n")
    (a.out / "cell_scores.json").write_text(json.dumps(cells, indent=1) + "\n")
    tasks = sorted({int(k.split(":")[0]) for k in cells})
    phases = sorted({int(k.split(":")[1]) for k in cells})
    lines = ["| task | " + " | ".join(f"phase {p}" for p in phases) + " | mean |", "|---|" + "---|" * (len(phases) + 1)]
    for t in tasks:
        row = [cells[f"{t}:{p}"]["weight"] if f"{t}:{p}" in cells else float("nan") for p in phases]
        lines.append(f"| {t} | " + " | ".join(f"{x:.2f}" for x in row) + f" | {np.nanmean(row):.2f} |")
    (a.out / "cell_weights.md").write_text("VFD / teacher noise floor per cell (the refocusing weights)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
