"""Compare other exits from the same first touch in the left penalty area."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import json
import sqlite3
import sys

from branch_return_run import collect
from build_referee_touch_observer import OUT as LIB
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from finish_ground_outlet_matches import setup
from match_store import load_match,save
from protect_lead_pass import decide
from render_ground_outlet_shape import OUT as PARENT,PATH,SEED
from sampling_protocol import MENU_SUFFIX,policy_id

OUT=PARENT/"other-first-touch-exits"
SYSTEM=("You control @ in our penalty area, facing back towards our goal. A central turnover can give "
        "the opponent a shot. Read the pressure, take an available exit, and choose one shown button."+MENU_SUFFIX)


def run_engine():
    lib=LIB.with_name("referee-pass-observer");sys.path.insert(0,str(lib))
    import _gameplayfootball as native
    assert Path(native.__file__).resolve()==lib/"_gameplayfootball.so"
    from football_loop import state
    api=ctypes.CDLL(native.__file__);api.football_audit_open.argtypes=[ctypes.c_char_p]
    api.football_audit_step.argtypes=[ctypes.c_int]
    game=load_match(PATH);rows=game["decisions"];fs=game["features"]
    alternate=json.loads((PARENT/"confirmation/seed-17182.json").read_text())["records"][0]["actions"]
    checkpoint=(PATH.parent/"sampler-checkpoint.txt").read_text().strip()
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,view):
        rec=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),view)).fetchone()
        if rec:return json.loads(rec[0])["key"]
        print(json.dumps([system,view]),flush=True);return json.loads(input())
    def choose(pair):return ask(pair[0]["content"],pair[1]["content"])
    start=518;results=[]
    with TemporaryDirectory() as tmp,simulator_slot():
        env,keys,ids=setup(game,PATH)
        try:
            raw=env.reset()[0]
            for r in rows[:start]:raw=env.step(ids[r["action"]])[0][0]
            snap=env.get_state();initial=state(raw,12,fs);assert rows[start]["state"]==initial
            for mode,seq in (("lob",None),("inside",None),("near_side_short","3p333333"),
                             ("near_touchline_carry","22222"),("ground_to_keeper","7p777777"),
                             ("clear_up_near_side","3s333333"),("inkling",None)):
                env.set_state(snap);s=initial;hist=rows[:start].copy();actions=[];first=None
                possession=[0,0];initial_phase=True;choice=None;kicked=False;trace=Path(tmp)/mode
                assert api.football_audit_open(bytes(trace))==0
                for j in range(start,start+130):
                    hist.append(dict(frame=j,state=s));age=j-start
                    if s["active"]!=6 or s["possession"]!=[0,6] or s["mode"]!="normal":initial_phase=False
                    if mode=="lob":
                        key=rows[j]["reply"];assert s==rows[j]["state"]
                    elif mode=="inside":
                        key=alternate[j]
                    elif seq and age<len(seq) and initial_phase:
                        key=seq[age]
                    else:
                        key=decide(dict(game,decisions=hist),j,choose)
                        if mode=="inkling" and initial_phase and age<8:
                            if age==0:
                                assert key=="h"
                                key=ask(SYSTEM,"@ has just trapped the ball near our left goal. The opponent is closing. "
                                     "The pass inside crosses traffic. #2 is near the touchline with a marker, and the keeper is available behind. "
                                     "2=carry toward the near touchline | 3=turn towards a wide exit | 7=turn toward the keeper for a ground return | h=lob now")
                                choice=key
                            elif choice in ("2","3","7") and not kicked and age<=3:
                                options={choice:"continue moving toward the touchline" if choice=="2" else "hold that heading",
                                         key:keys[key].replace("_"," ")}
                                if choice=="3":options.update(p="try the short outlet wide",s="clear towards the near touchline")
                                if choice=="7":options["p"]="play a short ground return toward the keeper"
                                if len(options)>1:key=ask(SYSTEM,"You are still under pressure. "+" | ".join(f"{k}={v}" for k,v in options.items()))
                                kicked=key in ("p","h","l","s")
                            elif kicked and choice in ("3","7") and key!=choice:
                                key=ask(SYSTEM,f"Your ball is being played. {choice}=keep the heading through contact | {key}={keys[key].replace('_',' ')}")
                    hist[-1].update(reply=key,action=keys[key]);actions.append(key)
                    api.football_audit_step(j);raw=env.step(ids[keys[key]])[0][0];s=state(raw,12,fs)
                    team,n=s["possession"]
                    if first is None and s["mode"]!="normal":first=dict(tick=j+1,mode=s["mode"])
                    if first is None and team>=0 and (team,n)!=(0,6):first=dict(tick=j+1,team=team,shirt=n)
                    if team>=0 and s["mode"]=="normal":possession[team]+=1
                    if s["score"]!=initial["score"]:break
                api.football_audit_open(None)
                ts=[x.split() for x in trace.read_text().splitlines()]
                kicks=[dict(tick=int(x[1]),shirt=int(x[4]),action=int(x[5]),target=int(x[8]))
                       for x in ts if x[0]=="P" and x[3]=="0" and int(x[1])<start+25]
                shots=[dict(tick=int(x[1]),team=int(x[3]),shirt=int(x[4])) for x in ts if x[0]=="T" and x[5:7]==["8","0"]]
                results.append(dict(mode=mode,buttons="".join(actions),first=first,controlled_ticks=possession,
                                    initial_score=initial["score"],final_score=s["score"],end=j+1,kicks=kicks,shots=shots))
        finally:env.close();api.football_audit_open(None);db.close()
    save(OUT/"trial"/f"seed-{SEED}.json",dict(records=results))


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(seed=SEED,start=518,description="Restore the same observed first touch in our penalty area. Compare the two actual archived trajectories, four prescribed short openings that then return to hosted Inkling, and a new free-choice menu in which hosted Inkling decides every button. End at the next goal or after 13 seconds. Count the first player to gain possession, actual pass targets, control ticks and deliberate shots for and against."))
    db=DecisionCache(CACHE,"",(PATH.parent/"sampler-checkpoint.txt").read_text().strip())
    try:records=collect([PATH],"trial",db,OUT,__file__)
    finally:db.db.close()
    assert len(records)==7
    print([(r["mode"],r["buttons"][:8],r["first"],r["controlled_ticks"],r["shots"]) for r in records],flush=True)


if __name__=="__main__":
    run_engine() if sys.argv[1:2]==["--engine"] else main()
