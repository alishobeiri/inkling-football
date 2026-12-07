"""Let a controlled midfielder protect a central runner while another player faces the ball."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_spaced_clean_results import OUT as CONFIRM,SOURCE
from crowded_regain import MOVEMENT
from evaluate_inkling import DecisionCache
from fit_clean_win_value import probability
from fit_incoming_receiver import sources
from lead_reception import ahead,unit
from match_store import load_match,save
from play_crowded_warning import read
from player_context import ROLES
from probe_incoming_receiver_policy import engine,starts
from read_attacking_turnovers import OUT as STUDY,formation
from sampling_protocol import MENU_SUFFIX
from shot_preparation import metres
from tactical_context import direction
from test_spaced_random_seeds import OUT as RANDOM

OUT=STUDY/"midfield-cover"
SYSTEM=("You control @. Our goal is left. We just lost the ball in the attacking half. "
        "Check who can reach the carrier, and whether a central runner is becoming free. "
        "A midfielder can recover with the runner when another player can press. "
        "If @ can win the ball now, weigh the tackle against leaving the runner. Choose one displayed button."+MENU_SUFFIX)


def offer(rows,i,key,cfg,previous=None):
    s=rows[i]["state"];side,owner=s["possession"];n=s["active"]
    if (not n or s["mode"]!="normal" or s["score"][1] or side!=1 or key not in MOVEMENT or
            ROLES[s["ours_roles"][n]] not in ("DM","CM","LM","RM","AM")):return
    if previous is None:
        if rows[i-1]["state"]["possession"][0]==1:return
        for j in range(i-1,max(-1,i-41),-1):
            z=rows[j]["state"]
            if z["score"]!=s["score"] or z["mode"]!="normal":return
            if z["possession"][0]>=0:break
        else:return
        if z["possession"][0]!=0 or z["ball"][0]<=0:return
        x=formation(s)
        if x is None or probability(x,cfg["head"])<cfg["cut"]:return
    elif i-previous["launch"]>6 or previous["shirt"]!=n or previous["carrier"]!=owner:return
    carrier=metres(s["theirs"][owner]);me=metres(s["ours"][n])
    closest,other=min((dist(metres(p),carrier),j) for j,(p,on) in enumerate(zip(s["ours"],s["ours_active"])) if on and j not in (0,n))
    if closest>dist(me,carrier)+1:return
    candidates=[]
    for j,(q,on) in enumerate(zip(s["theirs"],s["theirs_active"])):
        if not on or not j or j==owner or previous is not None and j!=previous["runner"]:continue
        p=metres(q);v=metres(s["theirs_direction"][j]);run=ahead(p,v,4)
        if run[0]>carrier[0]+1 or abs(run[1])>23:continue
        screen=ahead(run,unit(-54.4-run[0],-run[1]),2.5);gap=dist(me,screen)
        if gap>18:continue
        other_gap=min((dist(metres(o),screen) for k,(o,playing) in enumerate(zip(s["ours"],s["ours_active"])) if k not in (0,n) and playing),default=40.)
        if other_gap<4 or other_gap+3<gap:continue
        candidates.append((min(other_gap,15)-.7*gap-.12*run[0],j,screen,gap))
    if not candidates:return
    _,runner,spot,gap=max(candidates);alt=direction(spot,me)
    if alt==key or alt not in MOVEMENT or gap<1:return
    labels=[f"{key}={MOVEMENT[key]}, planned button",f"{alt}={MOVEMENT[alt]}, recover goal-side of their #{runner}"]
    if (n+s["steps_left"])%2:labels.reverse()
    text=(f"@ #{n} ({ROLES[s['ours_roles'][n]]}) is {dist(me,carrier):.1f} m from their carrier #{owner}. "
          f"Our #{other} is {closest:.1f} m away. Their central runner #{runner} has a route ahead. "
          f"@ is {gap:.1f} m from his projected goal-side shoulder. "+" | ".join(labels))
    return text,dict(original=key,alternative=alt,options=[key,alt],launch=i if previous is None else previous["launch"],shirt=n,carrier=owner,runner=runner)


def eligible(path):
    game=load_match(path);cfg=read(STUDY/"model.json")
    return bool(starts(game["decisions"],game["seed"],cfg,offer))


def main(expand=False):
    assert read(STUDY/"report.json")["qualified"]
    folder=OUT/"larger-sample" if expand else OUT
    folder.mkdir(exist_ok=True);archive=sources()
    method="At a high-risk attacking-half turnover offer the active midfielder his planned movement or tracking a central runner. Another player must be as close to the carrier and no other outfielder much closer to the runner. Permit up to six further decisions while the same players and live conditions persist. Evaluate within fifteen seconds. Require at least five changed starts, no more goals conceded and no lower net goals, and a strict reduction in concessions or opposition central box entries, in both independent groups."
    groups={"development":archive["tune"][:50],"confirmation":archive["held"][:50]}
    if expand:
        observed=read(OUT/"development.json");assert not observed["passed"] and observed["n"]==5
        groups={"extra-development":archive["train"]+archive["tune"][50:]+archive["held"],
                "extra-confirmation":sorted(SOURCE.glob("screen-*/warning/match-*.json"))+sorted(CONFIRM.glob("*-*/warning/match-*.json"))+sorted(RANDOM.glob("independent/selected/match-*.json"))}
        assert len(groups["extra-development"])==270 and len(groups["extra-confirmation"])==140
        original={p.name for p in archive["tune"][:50]};all_new=[p.name for paths in groups.values() for p in paths]
        assert not original.intersection(all_new) and len(all_new)==len(set(all_new))
        method+=" The first fifty games yielded only five openings and four changes. Keep that screen as unqualified. Exclude it completely. Freeze 270 additional original-player games followed by 140 disjoint selected-player games and increase the minimum to ten changed decisions per set. Screen files for live eligibility alone before loading the simulator; all matching games contribute."
    frozen_json(folder/"design.json",dict(groups={k:[p.name for p in v] for k,v in groups.items()},system=SYSTEM,method=method))
    p=next(iter(groups.values()))[0];cache=DecisionCache(CACHE,"",(p.parent/"sampler-checkpoint.txt").read_text().strip())
    cfg=read(p.parent/"features.json")["passing_target_comparison"]
    for k in ("hard_defense_rl","receipt_outlet"):
        if cfg.get(k,{}).get("sampler"):
            msg=cfg[k+"_system"];cache.specialists[msg]=DecisionCache(CACHE,msg,cfg[k]["sampler"])
    try:
        for phase,ps in groups.items():
            if expand:
                with ProcessPoolExecutor(4) as pool:
                    ps=[p for p,yes in zip(ps,pool.map(eligible,ps),strict=True) if yes]
                frozen_json(folder/(phase+"-eligible.json"),[p.name for p in ps])
            rs=collect(ps,phase,cache,folder,__file__);totals={}
            for arm in ("current","read"):
                c=Counter()
                for r in rs:c.update({k:r["arms"][arm][k] for k in ("gf","ga","box","regained","followups")})
                totals[arm]=c
            changed=sum(r["chosen"]!=r["tag"]["original"] for r in rs);a,b=totals.values()
            passed=changed>=(10 if expand else 5) and b["ga"]<=a["ga"] and b["gf"]-b["ga"]>=a["gf"]-a["ga"] and (b["ga"]<a["ga"] or b["box"]<a["box"])
            result=dict(n=len(rs),changed=changed,totals=totals,passed=passed)
            save(folder/(phase+".json"),result);print(phase,result,flush=True)
            if not passed:break
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()


if __name__=="__main__":
    if sys.argv[1:2]==["--engine"]:
        folder=OUT/"larger-sample" if sys.argv[3].startswith("extra-") else OUT
        engine(Path(sys.argv[2]),sys.argv[3],folder,SYSTEM,offer,ongoing=True,model_path=STUDY/"model.json",observe_counter=True)
    else:main("--larger" in sys.argv)
