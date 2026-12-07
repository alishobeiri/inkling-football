"""Learn who receives control after a real switch, including passes our defenders intercept."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path

from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from evaluate_incoming_receiver_switch import OUT as BASE
from finish_ground_outlet_matches import setup
from hard_evals import check, read, signature, verified_game
from incoming_receiver_switch import incoming
from learn_switch_recipient import DEST as PREVIOUS, fit
from match_store import save
from shot_preparation import metres
from switch_recipient_forecast import probabilities


OUT = BASE / "native-handoff-forecast"


def labels(args):
    from football_loop import state

    phase, path = args
    dest = OUT/phase/path.name
    if dest.is_file():
        return read(dest)
    seed = int(path.stem[6:])
    samples = read(BASE/"interception-risk"/phase/path.name)
    ticks = {r["tick"]:r for r in samples}
    game = verified_game(path.parent,seed)
    rows, fs = game["decisions"],game["features"]
    records = []
    with simulator_slot():
        env, keys, ids = setup(game,path)
        try:
            raw = env.reset()[0]
            for i,r in enumerate(rows):
                if i in ticks:
                    s = r["state"]
                    check(state(raw,12,fs)==s,"Different state before switch")
                    pred = incoming(rows[i-1]["state"],s,fs["defend_wide_delivery"])
                    check(pred is not None,"Lost flight")
                    rec = ticks[i]
                    runner = pred["index"]-11
                    target = min((dist(metres(p),metres(s["theirs"][runner])),j) for j,(p,on) in
                                 enumerate(zip(s["ours"],s["ours_active"])) if j and on)[1]
                    snap = env.get_state()
                    after = state(env.step(ids[keys["w"]])[0][0],12,fs)
                    env.set_state(snap)
                    check(state(env.step(ids[keys["w"]])[0][0],12,fs)==after,"Native switch diverged")
                    env.set_state(snap)
                    records.append(dict(seed=seed,tick=i,runner=runner,nearest=target,actual=after["active"],
                                        usual=rows[i+1]["state"]["active"],offered=rec["offered"],state=s))
                raw = env.step(ids[r["action"]])[0][0]
            check(state(raw,12,fs)==game["final_state"],"Full match diverged after restoring branches")
        finally:
            env.close()
    save(dest,records)
    return records


def evaluate(rows, model):
    c = Counter()
    for r in rows:
        s = r["state"]
        p = probabilities(s,model)
        ordered = sorted(p,key=p.get,reverse=True)
        nearest_ball = min((dist(metres(s["ours"][j]),metres(s["ball"])),j) for j,on in enumerate(s["ours_active"])
                           if j and on and j!=s["active"])[1]
        c.update(cases=1, exact=ordered[0]==r["actual"], nearest_to_ball=nearest_ball==r["actual"],
                 top_two=r["actual"] in ordered[:2], would_select_marker=r["nearest"]==r["actual"])
        if p[r["nearest"]]>=.65:
            c.update(confident=1,confident_selected=r["actual"]==r["nearest"],
                     original_selected=r["usual"]==r["nearest"])
    return dict(c)


def main():
    source = read(BASE/"interception-risk/design.json")["fixtures"]
    splits = {k:source[k][:limit] for k,limit in (("train",60),("public",40),("held",40))}
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json", dict(fixtures=splits,old_model=signature(PREVIOUS/"model.json"),
        method="Observe a real switch in every forecasted opponent flight, including when our team intercepts. "
        "Fit the existing conditional shirt ranking on 60 archived training matches. Hold the 65% threshold "
        "fixed. In each of two independent sets of 40 require better exact assignment than the closest other "
        "outfielder to the ball and at least 10 confident switch opportunities, at least 70% actually selecting "
        "the nearest marker. Compare the existing deflection model on identical states."))
    reports = {}
    for phase, files in splits.items():
        (OUT/phase).mkdir(exist_ok=True)
        with ProcessPoolExecutor(3) as pool:
            rows = [r for rs in pool.map(labels,[(phase,Path(f)) for f in files]) for r in rs]
        if phase=="train":
            frozen_json(OUT/"model.json",fit([(r["state"],None,r["actual"]) for r in rows]))
        offered = [r for r in rows if r["offered"]]
        reports[phase]={name:{label:evaluate(data,model) for label,data in (("all",rows),("offered",offered))}
                        for name,model in (("flight",read(OUT/"model.json")),("deflection",read(PREVIOUS/"model.json")))}
        save(OUT/"results.json",reports)
        print(phase,reports[phase]["flight"]["offered"],flush=True)
    ok=all((q:=reports[k]["flight"]["offered"])["exact"]>q["nearest_to_ball"] and
           q.get("confident",0)>=10 and q.get("confident_selected",0)>=.7*q["confident"] for k in ("public","held"))
    save(OUT/"decision.json",dict(advance=ok))


if __name__=="__main__":
    main()
