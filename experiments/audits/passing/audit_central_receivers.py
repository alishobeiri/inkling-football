"""Measure open-play threats after opponent-to-opponent transfers in the defensive third."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist

from compare_clean_defenses import frozen_json
from fit_crowded_regain_warning import OUT as STUDY, fixtures
from incoming_central_pass import cover
from match_store import load_match,save
from qualify_inkling import file_hash
from shot_preparation import metres

OUT=STUDY/"opponent-receivers"


def group(s):
    return "central" if abs(metres(s["ball"])[1])<=16 else "wide"


def one(path):
    g=load_match(path);rows=g["decisions"]+[dict(state=g["final_state"])]
    last=None;last_tick=None;events=[];first_goal=next((i for i,r in enumerate(rows) if r["state"]["score"][1]),None)
    for i,r in enumerate(rows):
        s=r["state"]
        if s["score"][1]:break
        if s["mode"]!="normal" or s["possession"][0]==0:
            last=last_tick=None;continue
        side,n=s["possession"]
        if side!=1:continue
        if last is not None and n!=last and i-last_tick<=35 and s["ball"][0]<-.38:
            prev=rows[last_tick]["state"]
            distance=dist(metres(s["ball"]),metres(prev["ball"]))
            if distance>=3:
                goal=None
                for j in range(i+1,min(i+61,len(rows))):
                    q=rows[j]["state"]
                    if q["score"][1]>s["score"][1]:goal=j;break
                    if q["score"]!=s["score"] or q["mode"]!="normal" or q["possession"][0]==0:break
                events.append(dict(seed=g["seed"],release=last_tick,arrival=i,receiver=n,source=last,
                    width=group(s),distance=round(distance,1),cover_at_release=cover(prev,n),cover_at_receipt=cover(s,n),goal=goal))
        last,last_tick=n,i
    return dict(seed=g["seed"],first_goal=first_goal,events=events)


def main():
    OUT.mkdir(exist_ok=True)
    paths={p.name:p for ps in fixtures().values() for p in ps}
    sha=file_hash(next(iter(paths.values())).parent/"features.json")
    for root in (STUDY/"full-matches",STUDY/"opening-tactics/prospective"):
        for verified in root.glob("screen-*/current/verified-decisions.json"):
            d=verified.parent
            assert file_hash(d/"features.json")==sha
            for r in json.loads(verified.read_text()):
                assert r["verified_decisions"]==3001
                paths[f"match-{r['seed']}.json"]=d/f"match-{r['seed']}.json"
    assert len(paths)==320
    frozen_json(OUT/"design.json",dict(seeds=sorted(int(n[6:-5]) for n in paths),sha256=sha,
        method="Before the first concession collect every normal-play opponent-to-opponent transfer of at least three metres ending in our defensive third. The previous opponent possession must occur within 3.5 seconds without us taking control or a restart. A goal is linked only within six simulated seconds and without an intervening restart or own possession. Mark a goal lane screened when an outfielder is within 2.5 metres of the line segment from the receiver to goal. Receiver identity at release is annotated retrospectively."))
    with ProcessPoolExecutor(3) as pool:matches=list(pool.map(one,paths.values()))
    counts={};links=set()
    for g in matches:
        for e in g["events"]:
            marked=e["cover_at_release"];chased=e["cover_at_receipt"]
            for key in ("all",e["width"],e["width"]+("_screened" if marked["screen"] else "_open_lane"),
                        e["width"]+("_within_3m" if marked["gap"]<=3 else "_space"),
                        e["width"]+("_covered_on_receipt" if chased["screen"] else "_open_on_receipt")):
                c=counts.setdefault(key,Counter());c.update(receptions=1,followed_by_goal=e["goal"] is not None)
            if e["goal"] is not None:
                assert e["goal"]==g["first_goal"];links.add((e["seed"],e["goal"]))
    save(OUT/"observations.json",matches)
    report=dict(matches=len(matches),games_conceding=sum(g["first_goal"] is not None for g in matches),
                first_goals_linked=len(links),buckets=counts)
    save(OUT/"report.json",report);print(json.dumps(report),flush=True)


if __name__=="__main__":main()
