"""Use only development branches to choose movements and get the two coaches' instruction."""
from collections import Counter
import json

from dotenv import load_dotenv
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import ROOT
from crowded_regain import choice
from football_loop import coach
from match_store import load_match
from probe_crowded_arrivals import OUT, STUDY, MOVES, files


def value(result):
    return result.get("gf",0)-result.get("ga",0)+.2*result.get("secure",0)-.15*result.get("danger",0)


def main():
    folder=STUDY/"coaching"
    folder.mkdir(exist_ok=True)
    groups=files()["development"]
    totals=Counter();counts=Counter()
    branches={}
    for p in groups:
        rows=json.loads((OUT/"development"/p.name).read_text())["records"]
        branches[p]=rows
        for r in rows:
            if r["original"]["early"] not in "123456789rRx":continue
            for m,outcome in r["outcomes"]["early"].items():
                totals[m]+=value(outcome)-value(r["usual"])
                counts[m]+=r["options"]["early"][m]!=r["original"]["early"]
    ranked=sorted(MOVES,key=lambda m:totals[m],reverse=True)
    approaches=[m for m in ranked if totals[m]>0][:2] or [ranked[0]]
    model=json.loads((STUDY/"warning.json").read_text())
    config=dict(model=model,approaches=approaches)
    games=[];examples=[]
    for p,records in branches.items():
        game=load_match(p)
        for r in records:
            t=r["tick"];key=r["original"]["early"]
            offer=choice(game["decisions"],t,key,config)
            if offer is None:continue
            text,tag=offer
            variants={key:r["usual"]}
            for m in approaches:variants[r["options"]["early"][m]]=r["outcomes"]["early"][m]
            if len({tuple(v.items()) for v in variants.values()})==1:continue
            examples.append(dict(observation=text,actions=variants))
            games.append(game);break
        if len(games)==4:break
    evidence=dict(approaches=approaches,action_value_delta=totals,changes=counts,
                  example_seeds=[g["seed"] for g in games],examples=examples)
    frozen_json(folder/"evidence.json",evidence)
    request=("Write a standalone instruction of at most 45 words exclusively for this defensive decision. "
             "Our outfielder @ is approaching a low contested ball in our half. The estimate of regaining it is uncertain. "
             "You see whether @ is already goal-side or beyond the ball, current heading, sprint and the projected opponent distance. "
             "The usual movement and alternatives are available. Briefly explain when to change the current run and when to keep it. "
             "Only movement buttons in the current menu apply. No new controls, numerical probabilities, scorekeeping or example-specific player names. "
             "Early alternatives have the following aggregate change against the identical starting state. Reward is nine-second goals for minus against, "
             "plus 0.2 per five-tick secure recovery in the first three seconds minus 0.15 per deep central opponent possession. "
             "Later recorded controls were fixed. Examples illustrate differing effects. Evidence "+json.dumps(evidence))
    if not (folder/"fable.txt").exists():
        load_dotenv(ROOT/".env")
        (folder/"fable.txt").write_text(coach(games,folder,request).strip()+"\n")
    print(approaches,totals)
    print((folder/"fable.txt").read_text().strip(),flush=True)


if __name__=="__main__":main()
