"""Collect one intervention per hard fixture with exact simulator replay through full time."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import sqlite3
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from fit_counterattack_exposure import OUT as PRIOR
from lead_contact_policy import decide
from match_store import load_match, save
from play_crowded_warning import read
from qualify_inkling import file_hash
from regain_pass_or_carry import FEATURES, opening
from sampling_protocol import policy_id, defense_sampler
from study_second_defender import LEDGER, files
from test_counterattack_outlet_context import cached_player

OUT=LEDGER/'ground-pass-or-carry-to-full-time'
KICK=PRIOR/'can-the-player-kick/kick-estimate/models.json'


def first(rows):
    kick=read(KICK)['models']['raw']
    for t in range(750,min(len(rows),2701)):
        if tag:=opening(rows,t,rows[t]['reply'],kick):
            return t,tag


def engine(path,group):
    from football_loop import state
    g=load_match(path);rows=g['decisions'];fs=g['features'];dest=OUT/group/path.name.replace('match-','seed-')
    assert len(rows)==3001 and g['finished']
    case=first(rows)
    if not case:
        save(dest,dict(records=[],score=g['score']));return
    t,tag=case
    original=tag['original'];alt=tag['carry'] if original==tag['passing'] else tag['passing']
    cp=(path.parent/'sampler-checkpoint.txt').read_text().strip()
    db=sqlite3.connect(f'file:{CACHE.resolve()}?mode=ro',uri=True)
    @lru_cache(maxsize=8192)
    def ask(system,text):
        pol=policy_id(defense_sampler(fs,system,cp),system)
        found=db.execute('SELECT result FROM decisions WHERE policy=? AND observation=?',(pol,text)).fetchone()
        if found:return json.loads(found[0])['key']
        print(json.dumps([system,text]),flush=True)
        return json.loads(input())
    def choose(messages):return ask(messages[0]['content'],messages[1]['content'])
    try:
        with simulator_slot():
            env,keys,ids=setup(g,path)
            try:
                raw=env.reset()[0]
                for r in rows[:t]:raw=env.step(ids[r['action']])[0][0]
                assert state(raw,12,fs)==rows[t]['state']
                snap=env.get_state();history=rows[:t];game=dict(g,decisions=history)
                buttons=[];checks={};short={}
                for i in range(t,len(rows)):
                    s=state(raw,12,fs)
                    if (i-t)%150==0:checks[i]=state_hash(s)
                    if i-t in (50,150,300):
                        short[i-t]=[rows[i]['state']['score'],s['score']]
                    row=dict(frame=i,state=s);history.append(row)
                    key=decide(game,i,choose)
                    if i==t:assert key==original;key=alt
                    row.update(reply=key,action=keys[key]);buttons.append(key)
                    batch,_,done,_=env.step(ids[row['action']]);raw=batch[0]
                    assert done==(i==3000)
                final=state(raw,12,fs)
                for controls,expected in [(buttons,final),([r['reply'] for r in rows[t:]],g['final_state'])]:
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
                    for i,k in enumerate(controls,t):
                        if i in checks:
                            assert state_hash(state(raw,12,fs))==(checks[i] if controls is buttons else state_hash(rows[i]['state']))
                        batch,_,done,_=env.step(ids[keys[k]]);raw=batch[0]
                        assert done==(i==3000)
                    assert state(raw,12,fs)==expected
                result=dict(seed=g['seed'],tick=t,tag=tag,alternate_button=alt,current=g['score'],
                            alternate=final['score'],short=short,end_hash=state_hash(final),
                            buttons=''.join(buttons),verified_alternative_ticks=len(buttons))
            finally:env.close()
    finally:db.close()
    save(dest,dict(records=[result]))


def gather(item):
    group,ps=item
    cache=cached_player(ps[0].parent)
    try:rs=collect(ps,group,cache,OUT,__file__)
    finally:
        cache.db.close()
        for c in cache.specialists.values():c.db.close()
    summary=dict(matches=len(ps),pairs=len(rs),alternate_ticks=sum(r['verified_alternative_ticks'] for r in rs),
                 ordinary_pass=sum(r['tag']['original']==r['tag']['passing'] for r in rs))
    frozen_json(OUT/(group+'.json'),summary)
    print(group,summary,flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    stages=files();fs=read(LEDGER/'selection.json')
    profile=LEDGER/fs['player']
    for ps in stages.values():
        for p in {p.parent for p in ps}:
            assert file_hash(p/'features.json')==fs['feature_sha256']==file_hash(profile/'features.json')
            assert file_hash(p/'sampler-checkpoint.txt')==file_hash(profile/'sampler-checkpoint.txt')
    frozen_json(OUT/'design.json',dict(seeds={k:[int(p.stem[6:]) for p in v] for k,v in stages.items()},
        feature_sha256=fs['feature_sha256'],features=list(FEATURES),opening_sha256=file_hash(Path(__file__).resolve().parents[1]/'regain_pass_or_carry.py'),
        method='At the first live own-half pressured regain between ticks 750 and 2700, compare one actual carrying direction against one onside ground pass. Keep the ordinary action as one of the two. Both paths use the same frozen Inkling for every later decision to full time. Replay each alternative and ordinary continuation from the same native snapshot. A game with no opportunity keeps its ordinary full score. Fit only on the first 40, evaluate the frozen model and actual hosted replies on the next two disjoint forties. Qualification requires holding or improving wins, clean wins, goals against, and goal difference, with fewer conceded or more clean wins, on each held forty. Require fresh kickoff tests for promotion.'))
    with ThreadPoolExecutor(3) as pool:list(pool.map(gather,stages.items()))


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:engine(Path(sys.argv[2]),sys.argv[3])
    else:main()
