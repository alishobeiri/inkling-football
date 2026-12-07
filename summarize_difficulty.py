"""Tabulate full matches played by a single frozen policy at the three native difficulty levels."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from match_store import load_match, save


def summarize(root):
    design=json.loads((root/"frozen.json").read_text())
    results=[]
    for level,scenario in design["scenarios"].items():
        folder=root/level
        settings=json.loads((folder/"settings.json").read_text())
        assert settings["scenario"]==scenario
        for name,expected in design["policy_sha256"].items():
            assert sha256((folder/name).read_bytes()).hexdigest()==expected
        scores=[]
        for seed in design["seeds"]:
            game=load_match(folder/f"match-{seed}.json")
            assert game["seed"]==seed and game["finished"] and game["frames"]==3001
            scores.append(game["score"])
        w=sum(a>b for a,b in scores)
        d=sum(a==b for a,b in scores)
        results.append(dict(level=level,setting=design["native_opponent_setting"][level],games=len(scores),
                            wins=w,draws=d,losses=len(scores)-w-d,win_rate=w/len(scores),
                            clean_sheets=sum(b==0 for a,b in scores),goals_for=sum(a for a,b in scores),
                            goals_against=sum(b for a,b in scores)))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    rows=summarize(args.folder)
    lines=["| Opponent | Games | W | D | L | Win rate | Clean sheets | Goals for–against |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['level'].title()} ({r['setting']:.2f}) | {r['games']} | {r['wins']} | {r['draws']} | "
                     f"{r['losses']} | {r['win_rate']:.0%} | {r['clean_sheets']} | {r['goals_for']}–{r['goals_against']} |")
    table="\n".join(lines)
    head="# Inkling win rate by opponent difficulty\n\n"
    intro=("The frozen personal-pressure policy played the same 20 fresh seeds at each level. "
           "Each match ran to full time. Win rate is wins divided by games played, including draws.\n\n")
    (args.folder/"results.md").write_text(head+intro+table+"\n")
    save(args.folder/"results.json",rows)
    print(table)
