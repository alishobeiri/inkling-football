"""Ask both coaches for one scoped outlet instruction and screen it in full medium games."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from football_loop import coach
from match_store import load_match, save
from outlet_context import report


def main():
    load_dotenv(ROOT / ".env")
    reliability = ROOT / "runs/reliability"
    base = reliability / "pressure-controls/central-clearance"
    review = reliability / "result-coaching/defensive-outlets"
    review.mkdir(parents=True, exist_ok=True)
    target = review / "fable.txt"
    if not target.exists():
        matches = [load_match(base / f"match-{seed}.json") for seed in (46, 50, 55)]
        probe = dict(matches[0], features={**matches[0]["features"], "outlet_coaching":{}})
        menus = set()
        for index in range(len(probe["decisions"])):
            text = report(probe, index, {"advice":""})[-1]["content"]
            if text.startswith("Own defensive third"):
                menus.add(text)
            if len(menus) == 8:
                break
        evidence = ("Your instruction will appear ONLY for the outfield ball carrier in our defensive third "
                    "with an opponent within five metres. All other choices, including finishing, are frozen. "
                    "Write a short sideline cue (at most 45 words) on how to choose among the listed options. "
                    "The held direction is a keypad bearing. The lane describes a few metres straight upfield. "
                    "In five of the reference policy's 26 concessions on the 48 development games, our last possession "
                    "before conceding was deeper than x=-0.62. The logged x coordinates use negative numbers toward our own "
                    "goal. These observations show a risk, not causation. Read the following actual example menus.\n" +
                    "\n".join(sorted(menus)))
        save(review / "coach-evidence.json", dict(match_seeds=[g["seed"] for g in matches], brief=evidence))
        target.write_text(coach(matches, review, evidence).strip()+"\n")
    folder = reliability / "result-coaching/defensive-outlets-brief"
    folder.mkdir(parents=True, exist_ok=True)
    advice = target.read_text().split("\n\nAstra's advice was changed", 1)[0].strip()
    if not advice or len(advice.split()) > 60:
        raise ValueError("Expected a compact standalone sideline instruction from the review")
    shutil.copyfile(base / "tactics.txt", folder / "tactics.txt")
    config = json.loads((base / "features.json").read_text())
    save(folder / "features.json", {**config, "outlet_coaching":{"advice":advice}})
    cmd = [str(ROOT / ".training/bin/python"), str(ROOT / "evaluate_inkling.py"), str(folder),
           "--view", "12", "--interval", "2", "--cache", str(reliability / "v03/hosted-actions.sqlite"), "--seeds"]
    screen = range(42, 50)
    reference = [load_match(base/f"match-{s}.json")["score"] for s in screen]
    reference_margin = sum(a-b for a,b in reference)
    save(folder / "screen.json", dict(seeds=list(screen),minimum_goal_difference_to_extend=reference_margin,
                                       full_cohort_size=48))
    subprocess.run([*cmd, *map(str, screen)], check=True)
    scores = [load_match(folder / f"match-{seed}.json")["score"] for seed in screen]
    if sum(a-b for a,b in scores) >= reference_margin:
        subprocess.run([*cmd, *map(str, (*range(50, 70), *range(1701, 1721)))], check=True)
    print("Outlet comparison finished", flush=True)


if __name__ == "__main__":
    main()
