"""A single-file HTML picker for the few-shot references (one row per task x phase; the selection is copied out as JSON).

  python -m star.labels.fewshot_page --candidates DIR/candidates.jsonl --output OUTDIR
"""

import argparse
import html
from collections import defaultdict
from pathlib import Path

from star import tasks
from star.labels.gallery_common import read_rows
from star.labels.page_common import TEMPLATE as OBJECT_TEMPLATE
from star.labels.page_common import sprite

SHORT = {0: "soup + sauce", 1: "cheese + butter", 2: "stove + moka", 3: "bowl in drawer", 4: "two mugs, plates", 5: "book in caddy",
         6: "mug + pudding", 7: "soup + cheese", 8: "two moka pots", 9: "mug in microwave"}

OBJECT_INTRO = OBJECT_TEMPLATE[OBJECT_TEMPLATE.index("<p class=\"intro\">For every task"):OBJECT_TEMPLATE.index("<div class=\"bar\"")]

LONG_INTRO = (
    "<p class=\"intro\">For every task and phase, pick the one frame that best shows that phase. LIBERO-Long uses its own phases per task: "
    "<b>8 for the two-object tasks, 6 for the others</b>. Before each frame it labels, the judge sees one pair per phase (third-person view, "
    "then wrist view). The amber <span class=\"tag\">suggested</span> card sits nearest the middle of that phase's window in its demo. "
    "<b>The windows come from the demo's gripper open/close commands and the moment each object starts to move; they only chose which "
    "frames to show and are not labels.</b> Prefer different demonstrations within a task, a clear grasp, and a clear state change "
    "(object at its goal, burner red, drawer or door closing). Click a picture to enlarge it.</p>\n"
    "<p class=\"intro\">Your choices save on this page as you go. A saved pick is a draft; tell Claude when it is final.</p>\n")

TEMPLATE = (OBJECT_TEMPLATE.replace("<title>Object Few-Shot Picker</title>", "<title>Long Few-Shot Picker</title>")
            .replace("<h1>LIBERO-Object few-shot references</h1>", "<h1>LIBERO-Long few-shot references</h1>")
            .replace(OBJECT_INTRO, LONG_INTRO)
            .replace('const DOC = "fewshot/object-selection";', 'const DOC = "fewshot/long-selection";'))

assert TEMPLATE.count("Long") >= 3 and "fewshot/long-selection" in TEMPLATE

def build(candidates_path, out_dir):
    if tasks.SUITE != "libero_10":
        raise SystemExit(f"fewshot_page: the picker is written for LIBERO-Long; {tasks.SUITE} ships a confirmed selection (configs/fewshot/)")
    rows = read_rows(candidates_path)
    (out_dir / "s").mkdir(parents=True, exist_ok=True)
    cells = defaultdict(list)
    for r in rows:
        cells[tuple(r["cell"])].append(r)
    chips, sections = [], []
    for task in sorted(tasks.TASKS):
        stage = "base stage" if task in tasks.BASE_TASKS else f"continual stage {tasks.STAGE_TASKS.index(task) + 1}"
        k = tasks.num_phases(task)
        chips.append(f"<a href='#task-{task}' data-task='{task}'>{task} {html.escape(SHORT[task])}</a>")
        train, judge = tasks.phase_descriptions(task), tasks.judge_phases(task)
        body = []
        for phase in range(1, k + 1):
            members = sorted(cells[(task, phase)], key=lambda r: r["candidate_rank"])
            sprite(members, out_dir / "s" / f"t{task}p{phase}.jpg")
            n = len(members)
            cards = []
            for j, r in enumerate(members):
                sid = html.escape(r["sample_id"])
                demo = r["source_demo"]
                start, end = r["window"]
                meta = f"{demo} · frame {r['source_frame']} of {r['num_frames']} · window {start}–{end - 1}"
                x = 100 * j / (n - 1) if n > 1 else 0
                bg = lambda y: f"background-image:url(s/t{task}p{phase}.jpg);background-size:{100 * n}% 200%;background-position:{x:.3f}% {y}%"
                cards.append(
                    f"<div class='card' data-meta='{html.escape(meta)}'>"
                    f"<div class='pair'>"
                    f"<button type='button' data-zoom aria-label='Enlarge {sid}'><span class='im' role='img' aria-label='third-person view, {html.escape(demo)} frame {r['source_frame']}' style='{bg(0)}'></span><span class='cap'>third-person</span></button>"
                    f"<button type='button' data-zoom aria-label='Enlarge {sid}'><span class='im' role='img' aria-label='wrist view, {html.escape(demo)} frame {r['source_frame']}' style='{bg(100)}'></span><span class='cap'>wrist</span></button>"
                    f"</div><span class='mono'>{html.escape(meta)}</span>"
                    f"<label class='pick'><input type='radio' id='c-{sid}' name='t{task}p{phase}' value='{sid}' data-suggested='{int(r['suggested'])}'{' checked' if r['suggested'] else ''}>"
                    f"<span>Use this one</span>{'<span class=tag>suggested</span>' if r['suggested'] else ''}</label></div>")
            body.append(
                f"<div class='row'><div><h3>Phase {phase} of {k}</h3>"
                f"<p><b>Prompt:</b> {html.escape(train[phase - 1])}</p>"
                f"<details><summary>What the judge reads</summary><p>{html.escape(judge[phase - 1])}</p></details></div>"
                f"<div class='strip'>{''.join(cards)}</div></div>")
        sections.append(f"<section class='task' id='task-{task}'><div class='task-head'><h2>Task {task}: {html.escape(tasks.TASKS[task])}</h2>"
                        f"<span class='mono'>{stage} · {k} phases</span></div>{''.join(body)}</section>")
    return TEMPLATE.replace("__CHIPS__", "".join(chips)).replace("__SECTIONS__", "".join(sections))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="directory: picker.html and s/*.jpg are written into it")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    page = build(args.candidates, args.output)
    (args.output / "picker.html").write_text(page)
    print(f"wrote {args.output / 'picker.html'} ({len(page.encode()) / 1e3:.0f} KB) and {len(list((args.output / 's').glob('*.jpg')))} sprites")

if __name__ == "__main__":
    main()
