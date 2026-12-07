"""Ask the configured coaches to write one actionable pre-contact instruction from development data."""
import json
from dotenv import load_dotenv
from compare_dribble_pursuit import ROOT
from football_loop import coach
from lead_contact_policy import menu
from match_store import load_match,save
from probe_lead_receptions import OUT,files

if __name__=="__main__":
    load_dotenv(ROOT/".env")
    folder=OUT/"coaching";folder.mkdir(exist_ok=True)
    games=[];examples=[]
    for p in files()["development"]:
        records=json.loads((OUT/"development"/p.name).read_text())["records"]
        if not records:continue
        g=load_match(p);seen=set()
        for r in records:
            diff=max(a["own"] for a in r["arms"].values())-min(a["own"] for a in r["arms"].values())
            if diff<6 or r["phase"] in seen:continue
            offer=menu(g["decisions"],r["tick"],r["usual"],dict(kind="direction",method="menu",phase="both"))
            if not offer:continue
            seen.add(r["phase"]);text,tag=offer
            outcomes={k:{f:r["arms"][k][f] for f in ("gf","ga","secure","own","opp")} for k in tag["options"]}
            examples.append(dict(menu=text[1]["content"],outcomes=outcomes))
        if seen:games.append(g)
        if len(games)==3:break
    request=("Write one standalone paragraph beginning 'Before the touch' in at most 50 words. The controlled outfielder "
             "is protecting a clean lead, approaching a low ball in our half. It is loose or still on the opponent's foot. "
             "The choices are movements, measured in pitch metres. For each heading the model sees body-to-ball distance at "
             "the estimated contact time and rival clearance 1.5 metres along the possible exit. Both are approximate. "
             "Explain how to trade off winning contact and keeping possession on the next touch. Here 'own' and 'opp' are "
             "ticks of controlled possession in the next 3 s, 'secure' is 5 consecutive own ticks. After the first button, "
             "native replays held the remaining buttons fixed. These cherry-picked examples illustrate uncertainty; do not "
             "treat them as base rates. Keep advice usable for either loose ball or a current carrier. No other phase, button "
             "or numerical probability. Examples: "+json.dumps(examples))
    save(folder/"evidence.json",dict(seeds=[g["seed"] for g in games],examples=examples))
    if not (folder/"fable.txt").exists():
        (folder/"fable.txt").write_text(coach(games,folder,request).strip()+"\n")
    for name in ("astra","fable"):
        print(name,(folder/(name+".txt")).read_text().strip()[:900],flush=True)
