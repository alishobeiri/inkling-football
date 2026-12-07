"""Ask the two configured coaches to refine the instructions for contested own-half receptions."""
import json
from dotenv import load_dotenv

from audit_first_hard_concessions import folders
from compare_dribble_pursuit import ROOT
from football_loop import coach
from match_store import load_match,save
from receipt_outlet import choice
from test_receipt_outlet_matches import STUDY


if __name__=="__main__":
    load_dotenv(ROOT/".env")
    out=STUDY/"coaching";out.mkdir(exist_ok=True)
    games=[load_match(folders()["recent"][0]/f"match-{s}.json") for s in (18745,18746)]
    examples=[]
    for g in games:
        for i,r in enumerate(g["decisions"]):
            if r.get("target_comparison"):continue
            result=choice(g["decisions"],i,r["reply"],{"variant":"geometry"})
            if result:
                examples.append(result[0])
                break
    request=("Write at most 60 words of advice for the first tick an outfielder controls a contested ball in our own half. "
        "Inkling sees just two legal buttons: its proposed movement or sprint action, and a short pass along its existing "
        "heading. The estimated pass target and space are projections and a requested pass may never reach foot contact. "
        "The prompt gives defender distance along a short movement projection, cover behind, pass-lane clearance, and "
        "receiver space now and at arrival. In ten cherry-picked pre-concession receives where the short-pass action was available, "
        "trying it and letting Inkling react prevented nine goals within ten seconds. Across 89 ordinary receptions, requiring "
        "only a forward outlet with room cost two goals scored for one saved in fixed-continuation probes. Give a concise "
        "conditional rule to choose either action, protecting goal difference and good passing. Do not prescribe an automatic "
        "pass, nonexistent button, switch, pass target selection, or fixed numerical odds. Example menus: "+json.dumps(examples))
    save(out/"evidence.json",dict(request=request,seeds=[g["seed"] for g in games]))
    if not (out/"fable.txt").exists():(out/"fable.txt").write_text(coach(games,out,request).strip()+"\n")
    for m in ("astra","fable"):print(m,(out/f"{m}.txt").read_text(),flush=True)
