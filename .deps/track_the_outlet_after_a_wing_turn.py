"""Follow Inkling's actual passes after the wing coach offers a supporting teammate."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep
import re

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from hard_evals import check, read, signature, verified_game
from manage_a_clean_lead_on_the_wing import OUT as MATCHES
from match_store import save
from replay_box_entry_choices import fixtures


OUT=MATCHES/"outlet-review"


def result(states, start, window):
    initial=states[start]
    end=states[min(len(states)-1,start+window)]
    return dict(gf=end["score"][0]-initial["score"][0],ga=end["score"][1]-initial["score"][1],
                opponent_gained=int(any(z["mode"]=="normal" and z["possession"][0]==1
                    for z in states[start+1:start+window+1])))


def recipient(states,buttons,t,n,end):
    for i in range(t+1,end):
        z=states[i]
        if z["mode"]!="normal" or z["score"]!=states[t]["score"]:
            return "stoppage"
        side,shirt=z["possession"]
        if side==1:
            return "opponent"
        if side==0 and shirt!=n:
            return shirt
        if buttons[i] in ("p","l","h","s") and side==0 and i>t+1:
            return "another kick"
    return "unresolved"


def inspect(job):
    from football_loop import state
    group,path=job
    [record]=read(MATCHES/group/path.name.replace("match-","seed-"))["records"]
    check(signature(path)==record["source_sha256"],"Different reference tape")
    if not record.get("changes"):
        return dict(seed=record["seed"],offers=0,turns=[],first=None)
    game=verified_game(path.parent,record["seed"])
    rows=game["decisions"]
    start=record["tick"]
    buttons=[r["reply"] for r in rows[:start]]+list(record["buttons"])
    check(len(buttons)==len(rows),"Incomplete full match")
    normal=[r["state"] for r in rows]+[game["final_state"]]
    observed=normal[:start+1]
    with simulator_slot():
        env,keys,ids=setup(game,path)
        try:
            env.reset()
            for i,k in enumerate(buttons):
                raw=env.step(ids[keys[k]])[0][0]
                if i==start-1:
                    check(state(raw,12,game["features"])==normal[start],"Changed prefix")
                if i>=start:
                    observed.append(state(raw,12,game["features"]))
        finally:
            env.close()
    check(state_hash(observed[-1])==record["end"] and observed[-1]["score"]==record["challenger"],
          "Published full match failed replay")
    first=record["first_changed_frame"]
    comparison=None
    if first is not None:
        check(observed[first]==normal[first],"Different initial pitch")
        comparison={str(h):{arm:result(z,first,h) for arm,z in (("usual",normal),("wing",observed))}
                    for h in (50,120) if first+h<len(observed)}
    turns=[]
    for vote in record["changes"]:
        t=vote["tick"]
        key=vote["key"]
        text=vote["votes"]["message"]
        target=re.search(r"(?:^|\s)"+re.escape(key)+r"=(?:short ground pass|face [^|,]+ for a short pass), likely #(\d+)",text)
        if not target:
            continue
        shirt=int(target.group(1))
        owner=observed[t]["active"]
        kick=t if key=="p" else None
        if kick is None:
            for j in range(t+1,min(t+11,len(buttons))):
                z=observed[j]
                if z["mode"]!="normal" or z["possession"]!=[0,owner] or z["active"]!=owner:
                    break
                if buttons[j] in ("p","l","h","s"):
                    if buttons[j]=="p":
                        kick=j
                    break
        actual=None if kick is None else recipient(observed,buttons,kick,owner,min(kick+41,len(buttons)))
        turns.append(dict(tick=t,action=key,offered_receiver=shirt,kick_tick=kick,
                          observed_recipient=actual,intended_received=actual==shirt))
    return dict(seed=record["seed"],offers=len(record["changes"]),turns=turns,first=comparison)


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(code=signature(Path(__file__)),match_design=signature(MATCHES/"design.json"),
        method="Replay every coached wing game. Follow the chosen supporting receiver, whether a short pass "
        "was actually requested within ten ticks and the next teammate or opponent to possess within forty. "
        "At the first changed action only, compare goals and opponent possession from the identical initial "
        "state under the two independently reacting players."))
    groups=fixtures()
    with ProcessPoolExecutor(2) as pool:
        for group in ("public","archived"):
            while not (MATCHES/(group+"-scorecard.json")).exists():
                sleep(5)
            records=list(pool.map(inspect,[(group,p) for p in groups[group]]))
            counts=Counter()
            first={}
            for rec in records:
                for turn in rec["turns"]:
                    actual=turn["observed_recipient"]
                    counts.update(offers_chosen=1,aimed_first=int(turn["action"]!="p"),
                                  kicked=int(turn["kick_tick"] is not None),correct=int(turn["intended_received"]),
                                  intercepted=int(actual=="opponent"),different_teammate=int(type(actual)==int and not turn["intended_received"]))
                for h,arms in (rec["first"] or {}).items():
                    for name,values in arms.items():
                        first.setdefault(h,{}).setdefault(name,Counter()).update(dict(cases=1,**values))
            save(OUT/(group+".json"),dict(counts=counts,first_changes=first,games=records))
            print(group,counts,first,flush=True)


if __name__=="__main__":
    main()
