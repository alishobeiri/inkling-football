"""Select a single observable condition on development positions and test it on unseen positions."""
from collections import Counter
import json
from math import dist, hypot
import sys

from probe_possession_choices import OUT
from match_store import load_match, save
from passing_targets import held_key
from tactical_context import xy


def visible(s, target):
    n=s["active"]
    p=xy(s["ours"][n])
    v=xy(s["ours_direction"][n])
    opponents=[(xy(q),xy(w)) for j,(q,w,on) in enumerate(zip(s["theirs"],s["theirs_direction"],s["theirs_active"])) if j and on]
    gap=min(dist(p,q)*54.4 for q,w in opponents)
    closest=min(dist((p[0]+v[0]*t,p[1]+v[1]*t),(q[0]+w[0]*t,q[1]+w[1]*t))*54.4
                for q,w in opponents for t in range(1,9))
    tests=dict(own_half=p[0]<0, midfield=abs(p[0])<.3, crowded=gap<3,
               closing=gap-closest>=1, stride_collision=closest<1.5,
               running=hypot(*v)*54.4>.5, sprint_held="sprint" in s["sticky"],
               already_back=held_key(s) in ("1","4","7"))
    if target is not None:
        receiver=xy(s["ours"][target])
        room=min(dist(receiver,q)*54.4 for q,w in opponents)
        tests.update(short_outlet=dist(p,receiver)*54.4<=12, receiver_space=room>=7,
                     pressure_relief=room-gap>=4)
    return {k for k,val in tests.items() if val}


def samples(stage):
    design=json.loads((OUT/"design.json").read_text())
    from pathlib import Path
    samples=[]
    for src in design["fixtures"][stage]:
        path=Path(src)
        g=load_match(path)
        records=json.loads((OUT/stage/path.name.replace("match-","seed-")).read_text())["records"]
        for record in records:
            for mode,(_,target) in record["cues"].items():
                if mode=="cross":continue
                s=g["decisions"][record["tick"]]["state"]
                samples.append((mode,visible(s,target),record))
    return samples


def score(samples,mode,rule):
    out={"usual":Counter(),mode:Counter()}
    matches=set()
    for m,inputs,record in samples:
        if m!=mode or rule not in inputs:continue
        matches.add(record["seed"])
        for a,c in out.items():
            o=record["outcomes"][a]
            c.update(n=1,lost=o["lost"] is not None,gf=o["gf"],ga=o["ga"],
                     target=o["recipient"] is not None and o["recipient"]==record["cues"][mode][1])
    for c in out.values():c["matches"]=len(matches)
    return out


def passes(mode,values,least):
    u,o=values["usual"],values[mode]
    return (o["n"]>=least and o["matches"]>=6 and o["lost"]<u["lost"] and o["gf"]>=u["gf"]
            and o["ga"]<=u["ga"] and (mode!="back" or o["target"]>u["target"]))


def main(stage):
    data=samples(stage)
    fn=OUT/"conditions-development.json"
    if stage=="development":
        opts=sorted(set.union(*(tests for _,tests,_ in data)))
        groups={mode:{rule:score(data,mode,rule) for rule in opts} for mode in ("retreat","back")}
        selected={}
        for mode,values in groups.items():
            viable=[k for k,v in values.items() if passes(mode,v,16)]
            if viable:
                def quality(k):
                    a,b=values[k]["usual"],values[k][mode]
                    return (a["lost"]-b["lost"],b["gf"]-a["gf"],b["target"]-a["target"],b["n"])
                selected[mode]=max(viable,key=quality)
        save(fn,dict(groups=groups,selected=selected))
        print(selected,{m:groups[m][rule] for m,rule in selected.items()},flush=True)
    else:
        selected=json.loads(fn.read_text())["selected"]
        groups={mode:score(data,mode,rule) for mode,rule in selected.items()}
        winners={mode:rule for mode,rule in selected.items() if passes(mode,groups[mode],12)}
        save(OUT/"conditions-reserved.json",dict(groups=groups,development_conditions=selected,passed=winners))
        print(winners,groups,flush=True)


if __name__=="__main__":main(sys.argv[1])
