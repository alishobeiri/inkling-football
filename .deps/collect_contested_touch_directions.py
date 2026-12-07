"""Branch all eight movement buttons from ordinary contested arrivals, then let Inkling react."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from contested_touch_direction import observe,vector
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from lead_contact_policy import decide
from match_store import load_match,save
from play_crowded_warning import read
from play_uncertain_regain_outlet import TRIAL as PREVIOUS
from qualify_inkling import file_hash
from sampling_protocol import policy_id,defense_sampler
from short_pass_projection import UNIT
from study_second_defender import LEDGER
from test_counterattack_outlet_context import cached_player

OUT=LEDGER/'direction-before-a-contested-touch'
PARENT=PREVIOUS/'player'
WINDOW=20


def fixtures(group):
    folders=[PREVIOUS/f'{group}-{n}/challenger' for n in (1,2)]
    result=[]
    for d in folders:
        assert file_hash(d/'features.json')==file_hash(PARENT/'features.json')
        verified=read(d/'verified-decisions.json')
        assert len(verified)==20 and all(r['verified_decisions']==3001 for r in verified)
        result.extend(d/f"match-{r['seed']}.json" for r in verified)
    return result


def openings(rows):
    for start,end in ((0,1000),(1000,2000),(2000,2980)):
        for t in range(start,end):
            r=rows[t]
            if f:=observe(r['state'],r['reply']):
                yield t,f
                break


def outcomes(states,initial):
    ours=initial['score'][0];theirs=initial['score'][1]
    s=states[-1];gf=s['score'][0]-ours;ga=s['score'][1]-theirs
    defends=s['possession'][0]==1 and s['ball'][0]<0 and s['mode']=='normal'
    retained=s['mode']=='normal' and s['possession'][0]==0
    gained=False;lost=False
    for z in states:
        if z['mode']!='normal' or z['score']!=initial['score']:break
        gained|=z['possession'][0]==0
        lost|=gained and z['possession'][0]==1 and z['ball'][0]<0
    return dict(secure=bool(gf or (retained and not ga)),exposed=bool(ga or (defends and not gf)),
                gained=gained,lost_after_gaining=lost,gf=gf,ga=ga)


def engine(path,group):
    from football_loop import state
    game=load_match(path);rows=game['decisions'];fs=game['features'];cp=(PARENT/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pol=policy_id(defense_sampler(fs,system,cp),system)
        result=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pol,text)).fetchone()
        if result:return json.loads(result[0])['key']
        print(json.dumps([system,text]),flush=True);return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    records=[]
    try:
        with simulator_slot():
            env,keys,ids=setup(game,path)
            try:
                raw=env.reset()[0];cursor=0
                for t,f in openings(rows):
                    for z in rows[cursor:t]:raw=env.step(ids[z['action']])[0][0]
                    start=rows[t]['state'];assert state(raw,12,fs)==start
                    snap=env.get_state();arms={}
                    for k in dict.fromkeys((f['original'],*UNIT)):
                        env.set_state(snap);raw=env.unwrapped.observation()[0]
                        history=rows[:t];branch=dict(game,decisions=history)
                        states=[];buttons=[]
                        for i in range(t,t+WINDOW):
                            s=state(raw,12,fs);r=dict(frame=i,state=s);history.append(r)
                            if k==f['original']:
                                assert rows[i]['state']==s;key=rows[i]['reply']
                            else:
                                key=decide(branch,i,choose)
                                if i==t:assert key==f['original'];key=k
                            r.update(reply=key,action=keys[key]);buttons.append(key)
                            raw=env.step(ids[r['action']])[0][0]
                            states.append(state(raw,12,fs))
                        env.set_state(snap)
                        for j,key in enumerate(buttons):
                            raw=env.step(ids[keys[key]])[0][0];assert state(raw,12,fs)==states[j]
                        arms[k]=dict(**outcomes(states,start),buttons=''.join(buttons),end_hash=state_hash(states[-1]),
                                     features=vector(f,k))
                    records.append(dict(seed=game['seed'],tick=t,original=f['original'],arms=arms))
                    env.set_state(snap);raw=env.unwrapped.observation()[0];cursor=t
            finally:env.close()
    finally:db.close()
    save(OUT/group/path.name.replace('match-','seed-'),dict(records=records))


def main():
    OUT.mkdir(exist_ok=True);groups={g:fixtures(g) for g in ('screen','confirmation')}
    seeds={g:[int(p.stem[6:]) for p in ps] for g,ps in groups.items()}
    assert len(set(sum(seeds.values(),[])))==80
    frozen_json(OUT/'design.json',dict(parent=str(PARENT.relative_to(LEDGER)),parent_hash=file_hash(PARENT/'features.json'),
        seeds=seeds,method='Train on the first forty promoted hard fixtures; reserve the second forty for checking the frozen model and hosted choices. Sample the first eligible two-player challenge in each third of the match with the sheet still clean, including retained and lost possessions without looking ahead. Branch all eight movements plus the original action. All subsequent actions on alternative paths use the frozen player, replay every resulting button and native state. Learn the probability of our control and of opponent control in our half two seconds later, crediting goals for or against during that window. The eventual promotion decision uses complete new hard kickoffs.'))
    def run(group):
        ps=groups[group];cache=cached_player(ps[0].parent)
        try:rs=collect(ps,group,cache,OUT,__file__)
        finally:
            cache.db.close()
            for c in cache.specialists.values():c.db.close()
        summary=dict(fixtures=len(ps),positions=len(rs),branches=sum(len(r['arms']) for r in rs))
        frozen_json(OUT/(group+'.json'),summary);print(group,summary,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,groups))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
