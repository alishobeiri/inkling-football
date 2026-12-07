"""Report paired full-match results and defensive-menu use from verified game logs."""
from collections import Counter
import json
import sys
from random import Random
from statistics import mean

from collect_hard_defense_rl import FRESH,OUT
from match_analysis import score_totals
from match_store import load_match,save


def intervals(differences):
    rng=Random(93017)
    samples=sorted(mean(rng.choices(differences,k=len(differences))) for _ in range(5000))
    return [round(samples[i],3) for i in (124,4874)]


def compare(data,group):
    a=data["trained"];b=data[group];margin=[];goals_for=[];goals_against=[];clean=[]
    for (gf,ga),(other,against) in zip(a,b,strict=True):
        goals_for.append(gf-other);goals_against.append(ga-against)
        margin.append(gf-ga-other+against)
        clean.append(int(gf>0 and ga==0)-int(other>0 and against==0))
    return dict(delta_goals_for=sum(goals_for),delta_goals_against=sum(goals_against),delta_clean_wins=sum(clean),
                goal_margin_delta=sum(margin),paired_mean_margin_interval=intervals(margin),
                better=sum(d>0 for d in margin),equal=margin.count(0),worse=sum(d<0 for d in margin))


if __name__=="__main__":
    stage=sys.argv[1] if len(sys.argv)>1 else "fresh"
    seeds={"fresh":FRESH,"confirmation":list(range(18725,18745))}[stage]
    scores={};stats={};counts={};menus={}
    for mode in ("usual","menu","trained"):
        folder=OUT/stage/mode
        verified=json.loads((folder/"verified-decisions.json").read_text())
        assert set(r["seed"] for r in verified)==set(seeds)
        scores[mode]=[];usage=Counter();menus[mode]={};actions=Counter()
        for seed in seeds:
            game=load_match(folder/f"match-{seed}.json")
            scores[mode].append(game["score"])
            for r in game["decisions"]:
                tag=r.get("target_comparison",{})
                if tag.get("hard_defense_rl"):
                    usage.update(cues=1,changed=r["reply"]!=tag["original"])
                    actions[r["action"]]+=1
                    ident=(seed,r["frame"],json.dumps(r["state"],sort_keys=True),tuple(tag["keys"]))
                    menus[mode][ident]=r["action"]
        assert scores[mode]==json.loads((folder/"summary.json").read_text())["scores"]
        stats[mode]=score_totals(scores[mode]);counts[mode]=dict(usage,actions=dict(actions))
    result=dict(seeds=seeds,scores=scores,stats=stats,usage=counts,paired={m:compare(scores,m) for m in ("usual","menu")})
    common=menus["menu"].keys() & menus["trained"].keys()
    switches=Counter((menus["menu"][q],menus["trained"][q]) for q in common if menus["menu"][q]!=menus["trained"][q])
    result["same_state_model_comparison"]=dict(same_state_and_menu=len(common),changed=sum(switches.values()),
        changes=[dict(before=a,after=b,count=n) for (a,b),n in switches.most_common()])
    save(OUT/("result.json" if stage=="fresh" else "confirmation-result.json"),result)
    print(stats,counts,result["paired"],flush=True)
