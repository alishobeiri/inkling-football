"""Measure the teacher's actual kick contacts and turnovers on the same hard opponents as Inkling."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from audit_short_pass_aim import observer
from benchmark_reference_hard import OUT
from evaluate_inkling import simulator_slot,DIFFICULTIES
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from play_closing_motion import OUT as MATCHES
from play_crowded_warning import read

def summarize(frames,touches):
    result=Counter();live=False;seen_home=seen_away=False;last_x=0
    for mode,score,side,n,x in frames:
        if mode:live=False;continue
        if side==1:
            if live and seen_home and last_x<0:result["home_turnover"]+=1
            live=False
        elif side==0:
            if not live:seen_home=seen_away=False;live=True
            if x<0 and not seen_home:seen_home=True;result["spells_in_own_half"]+=1
            if seen_home and x>=0 and not seen_away:seen_away=True;result["crossed_halfway_in_control"]+=1
            last_x=x
        result["our_half_ticks"]+=x<0
        result["normal_ticks"]+=1
    for j,(t,ms,side,n,fn,typ) in enumerate(touches):
        if not (0<=t<len(frames)) or side or n==0 or typ!=0 or fn not in (4,5,6):continue
        mode,score,_,_,x=frames[t]
        if mode or x>=0:continue
        key={4:"short",5:"long",6:"loft"}[fn];result[key+"_kicked"]+=1
        for k,at,tm,num,act,kind in touches[j+1:]:
            if k>=len(frames) or k>t+50:break
            if tm==0 and num==n:continue
            if any(z[0] or z[1]!=score for z in frames[t:k+1]):break
            if tm==0:
                result[key+"_teammate_touch"]+=1
                result[key+"_advanced_8m"]+=(frames[k][4]-x)*54.4>=8
            else:result[key+"_opponent_touch"]+=1
            break
    return result
def one(job):
    seed,name,*study=job;out=OUT/(study[0] if study else "buildup")/name/f"seed-{seed}.json"
    if out.exists():
        prior=read(out)
        if study!=["shot-creation"] or prior.get("shot_function")==8:return prior
    api=observer()
    from football_loop import football,state
    if name=="inkling":
        p=MATCHES/"screen-1/current"/f"match-{seed}.json";g=load_match(p);buttons=[r["action"] for r in g["decisions"]]
    else:
        g=read(OUT/f"seed-{seed}.json");buttons=g["actions"]
    with TemporaryDirectory() as tmp,simulator_slot():
        if name=="inkling":env,keys,ids=setup(g,p)
        else:env=football.create_environment(env_name=DIFFICULTIES["hard"],representation="raw",other_config_options=dict(game_engine_random_seed=seed,episode_number=seed%2,action_set="default",render_resolution_x=960,render_resolution_y=540))
        path=Path(tmp)/"touches";frames=[];controlled=[];widths=[]
        try:
            raw=env.reset()[0];assert api.football_audit_open(bytes(path))==0
            for i,b in enumerate(buttons):
                if name=="inkling" and i%100==0:assert state(raw,12,g["features"])==g["decisions"][i]["state"]
                frames.append((int(raw["game_mode"]),tuple(map(int,raw["score"])),int(raw["ball_owned_team"]),int(raw["ball_owned_player"]),float(raw["ball"][0])))
                if study:controlled.append(int(raw["active"]))
                if study==["shot-creation"]:widths.append(float(raw["ball"][1])*83.6)
                api.football_audit_step(i);obs,_,done,_=env.step(ids[b] if name=="inkling" else b);raw=obs[0];assert done==(i==3000)
            assert list(raw["score"])==g["score"]
        finally:
            api.football_audit_open(None);env.close()
        touches=[tuple(map(int,l.split()[1:])) for l in path.read_text().splitlines() if l.startswith("T ")]
        if study==["shot-creation"]:
            from compare_hard_chance_creation import classify
            result=classify(frames,touches,widths)
        elif study:
            from compare_hard_pass_aim import classify
            result=classify(frames,touches,buttons,controlled)
        else:result=summarize(frames,touches)
    save(out,result);return result
def main():
    seeds=read(OUT/"design.json")["seeds"];results={}
    with ProcessPoolExecutor(4) as pool:
        for name in ("inkling","reference"):
            (OUT/"buildup"/name).mkdir(parents=True,exist_ok=True)
            c=sum((Counter(r) for r in pool.map(one,[(s,name) for s in seeds])),Counter());results[name]=dict(c)
            print(name,results[name],flush=True)
    save(OUT/"buildup.json",results)
if __name__=="__main__":main()
