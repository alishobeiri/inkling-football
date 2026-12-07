"""Measure how long Inkling actually kept the ball after requested passes in full matches."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from circulation import briefing
from match_store import load_match,save
from possession_pass import retain
from regain_distribution import opportunity
from replay_possession_pass import OUT
from test_circulation import OUT as CIRCULATION


def measure(path,planned):
    out=Counter()
    for p in sorted(path.glob("match-*.json")):
        g=load_match(p)
        rows=g["decisions"]
        for i,r in enumerate(rows):
            if planned:
                if r["reply"]!="p":
                    continue
                cue=briefing(g,i)
                if not cue or cue[2]["phase"] not in ("release","draw","opening"):
                    continue
                target=cue[2]["target"]
            elif not opportunity(rows,i):
                continue
            out["all_opportunities"]+=1
            if i+50>=len(rows):
                out["under_five_seconds_left"]+=1
                continue
            if planned:
                dx=(r["state"]["ours"][target][0]-r["state"]["ball"][0])*54.4
                out["backward"]+=dx < -3
                out["square"]+= -3 <= dx <=3
                out["forward"]+=dx > 3
            v=retain(rows[i:i+151])
            out.update(cases=1,**v)
    return out


if __name__=="__main__":
    sets={"settled_planned_pass":(CIRCULATION/"confirmation/draw",True)}
    for label,which in (("any_outlet","hosted"),("open_outlet","visible-outlet")):
        stage=CIRCULATION/"risky-regains"/which/"development"
        for path in stage.iterdir():
            if path.is_dir():
                sets[label+"_"+path.name]=(path,False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={k:pool.submit(measure,*v) for k,v in sets.items()}
        table={k:j.result() for k,j in jobs.items()}
    save(OUT/"observed-full-matches.json",table)
    print(table)
