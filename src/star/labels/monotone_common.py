"""Monotone relabelling helpers: fill short runs sandwiched between equal labels, agreement statistics."""


CHANGE_COST = 1e6  # one changed label outweighs any log-probability difference (at most ~14 per frame x 60 frames)

NEAREST_WEIGHT = 1e-3  # last tie-break: among equally likely values, stay closest to the judge's label

def sandwich_fill(labels, max_run):
    """Raise a run of at most max_run answered frames that are all lower than L, bounded by two answered frames labelled L.

    Label 0 (no answer) is skipped: it neither bounds nor counts toward a run, and is placed later by the monotone fit.
    """
    out, changed = list(labels), [False] * len(labels)
    answered = [i for i, v in enumerate(out) if v != 0]
    a = 0
    while a < len(answered):
        level = out[answered[a]]
        b = a + 1
        while b < len(answered) and out[answered[b]] < level:
            b += 1
        run = answered[a + 1:b]
        if run and b < len(answered) and out[answered[b]] == level and len(run) <= max_run:
            for k in run:
                out[k], changed[k] = level, True
            a = b
        else:
            a += 1
    return out, changed

def agreement(rows, key):
    labelled = [r for r in rows if r.get(key)]
    return {"frames": len(labelled),
            "exact": sum(r[key] == r["phase_id"] for r in labelled) / len(labelled),
            "within_one": sum(abs(r[key] - r["phase_id"]) <= 1 for r in labelled) / len(labelled)}
