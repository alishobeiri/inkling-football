"""Replay the first interrupted-pass correction in every eligible fixture through full time."""
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE,ROOT
from evaluate_inkling import DecisionCache,simulator_slot
from match_analysis import score_totals
from match_store import load_match,save
from phase_controls import native_controls,keys_for,options
from replay_follow_through_full_time import underlying
from sampling_protocol import policy_id
from test_interrupted_pass_aim import OUT as PARENT,files,opening,follow

OUT=PARENT/"full-time"
RECENT=("focal","official_other","development","confirmation","test_new","training_early","training_later")


def cases(stage):
    groups=RECENT if stage=="current" else (stage,)
    result={}
    for group in groups:
        es=json.loads((PARENT/(group+".json")).read_text())["events"]
        paths={int(p.stem[6:]):p for p in files(group)}
        for r in sorted(es,key=lambda r:r["event"]["tick"]):
            seed=r["event"]["seed"]
            if seed not in result:result[seed]=(paths[seed],r)
            else:assert result[seed][0]==paths[seed]
    return result


def engine(path,stage):
    from football_loop import football,state
    g=load_match(path);fs=g["features"];rs=g["decisions"]
    p,case=cases(stage)[g["seed"]];assert p==path
    e=case["event"];i=e["tick"];early=case["outcomes"]["wide"];base=underlying(fs)
    aset,ids,_=native_controls(*options(fs));keys=keys_for(*options(fs))
    db=sqlite3.connect(f"file:{CACHE.resolve()}?mode=ro",uri=True);checkpoint=(p.parent/"sampler-checkpoint.txt").read_text().strip()

    @lru_cache(maxsize=8192)
    def ask(system,text):
        hit=db.execute("SELECT result FROM decisions WHERE policy=? AND observation=?",(policy_id(checkpoint,system),text)).fetchone()
        if hit:return json.loads(hit[0])["key"]
        print(json.dumps([system,text]),flush=True);return json.loads(input())

    def pick(pair):return ask(pair[0]["content"],pair[1]["content"])
    with simulator_slot():
        env=football.create_environment(env_name=json.loads((path.parent/"settings.json").read_text())["scenario"],
                representation="raw",other_config_options=dict(action_set=aset,game_engine_random_seed=g["seed"],
                episode_number=g["seed"]%2,render_resolution_x=960,render_resolution_y=540))
        try:
            raw=env.reset()[0]
            for r in rs[:i]:raw=env.step(ids[r["action"]])[0][0]
            s=state(raw,12,fs);assert s==rs[i]["state"]
            hist=rs[:i].copy();initial=s["score"];first_score=None;changed=0
            for j in range(i,len(rs)):
                hist.append(dict(frame=j,state=s));key=base(dict(g,decisions=hist),j,pick)
                if j==i:
                    assert key==rs[j]["reply"]
                    button=opening(hist,j,key,e,ask)
                elif j<=i+8:button=follow(hist,i,j,key,e,ask)
                else:button=key
                if j-i<len(early["buttons"]):assert button==early["buttons"][j-i]
                changed+=button!=key
                hist[-1].update(reply=button,action=keys[button])
                raw,_,done,_=env.step(ids[keys[button]]);s=state(raw[0],12,fs)
                if first_score is None and s["score"]!=initial:first_score=dict(tick=j+1,score=s["score"])
                if done:break
            assert done and len(hist)==3001 and j==len(rs)-1
            expected=[initial[0]+early["gf"],initial[1]+early["ga"]]
            assert (first_score["score"] if first_score and first_score["tick"]<=i+130 else initial)==expected
        finally:env.close();db.close()
    out=dict(seed=g["seed"],tick=i,start_score=initial,usual=g["score"],wide=s["score"],changed=changed,
             first_score=first_score,frame_count=j+1)
    save(OUT/stage/path.name.replace("match-","seed-"),dict(records=[out]))


def run(stage):
    from dotenv import load_dotenv
    load_dotenv(ROOT/".env");OUT.mkdir(exist_ok=True)
    frozen_json(OUT/"design.json",dict(method="In each fixture with an eligible earlier replay, isolate its first correction. Reproduce the exact native state and the first eight hosted buttons, then resume that fixture's original hosted policy all the way to the final whistle. Assert the original 13-second score outcome also reproduces before counting the final score. Results are conditional on an opportunity and each fixture counts once. The two historical cohorts use earlier prompts from the same checkpoint. The current cohort comprises matches with an opportunity from six separate 20-game sets. Seek an increase in clean wins or reduction in concessions without fewer wins, more concessions, or greater than 10% loss of scoring on pooled eligible full-time matches before fresh unconditional games."))
    items=cases(stage);ps=[p for p,_ in items.values()]
    cp=(ps[0].parent/"sampler-checkpoint.txt").read_text().strip();assert all((p.parent/"sampler-checkpoint.txt").read_text().strip()==cp for p in ps)
    db=DecisionCache(CACHE,"",cp)
    try:rs=collect(ps,stage,db,OUT,__file__)
    finally:db.db.close()
    assert len(rs)==len(ps)
    scores={m:score_totals([r[m] for r in rs]) for m in ("usual","wide")}
    save(OUT/(stage+".json"),dict(eligible_matches=len(rs),scores=scores,events=rs))
    print(stage,len(rs),scores,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--engine":engine(Path(sys.argv[2]),sys.argv[3])
    else:
        for stage in sys.argv[1:]:run(stage)
