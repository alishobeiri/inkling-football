"""Test whether an earlier first-touch button can rescue losses that every later button shared."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import sys

from action_availability import inactive_buttons
from compare_clean_defenses import frozen_json
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from match_store import load_match,save
from play_crowded_warning import read
from player_context import ACTION_KEYS
from study_second_defender import files
from test_controls_after_regain import OUT as PARENT

OUT=PARENT/'four-ticks-earlier'


def test(path,stage):
    from football_loop import state
    dest=OUT/stage/path.name
    if dest.exists():return read(dest)
    late=[r for r in read(PARENT/stage/path.name) if all(a['lost'] for a in r['results'].values())]
    if not late:save(dest,[]);return []
    g=load_match(path);rows=g['decisions'];results=[]
    with simulator_slot():
        env,keys,ids=setup(g,path)
        try:
            raw=env.reset()[0];cursor=0
            for r in late:
                t=r['tick']-4;n=r['tag']['shirt'];s=rows[t]['state'];original=rows[t]['reply']
                assert s['possession']==[0,n] and rows[t-1]['state']['possession']!=[0,n]
                if s['active']!=n:
                    results.append(dict(seed=g['seed'],tick=t,shirt=n,controlled=False))
                    continue
                for row in rows[cursor:t]:raw=env.step(ids[row['action']])[0][0]
                assert state(raw,12,g['features'])==s
                cursor=t;snap=env.get_state();opts=[k for k in ACTION_KEYS if k!='t' and k not in inactive_buttons(s)]
                if original not in opts:opts.append(original)
                arms={}
                for k in opts:
                    env.set_state(snap);lost=False;linked=False;end_of_play=False;gf=ga=0;clean_exit=False
                    for j in range(54):
                        b=k if j==0 else rows[t+j]['reply'];raw=env.step(ids[keys[b]])[0][0]
                        gf,ga=[int(x)-y for x,y in zip(raw['score'],s['score'])]
                        if end_of_play:continue
                        if raw['game_mode']!=0 or gf or ga:
                            end_of_play=True;continue
                        if not lost:
                            side,owner=raw['ball_owned_team'],raw['ball_owned_player']
                            if side==1:lost=True
                            elif side==0:
                                linked|=owner!=n;clean_exit|=raw['ball'][0]>=0
                    end=state(raw,12,g['features'])
                    if k==original:
                        assert end==rows[t+54]['state']
                        assert state_hash(end)==r['results'][r['tag']['original']]['end'] and lost
                    arms[k]=dict(lost=lost,linked=bool(linked),controlled_exit=bool(clean_exit),stopped=end_of_play,gf=gf,ga=ga,
                                 home_at_horizon=end['possession'][0]==0 and end['mode']=='normal',end=state_hash(end))
                results.append(dict(seed=g['seed'],tick=t,shirt=n,controlled=True,original=original,arms=arms))
                env.set_state(snap);raw=env.unwrapped.observation()[0]
        finally:env.close()
    save(dest,results);return results


def main():
    OUT.mkdir(exist_ok=True)
    frozen_json(OUT/'design.json',dict(method='Select dated positions in which every measured on-ball button on the fifth consecutive ownership observation still allowed a turnover before the next stoppage. Rewind four ticks to the first observation of that same possession. Check whether Inkling already controlled the owner. Try every available on-ball action and replay the same archived follow-up buttons to the identical absolute end time. Separate staying live in home possession, completing an outlet and stoppages. This outcome-selected mechanical check identifies possible earlier interventions and is never scored as a playable policy.'))
    for stage in ['train','validation']:
        (OUT/stage).mkdir(exist_ok=True)
        with ProcessPoolExecutor(2) as pool:
            events=[r for batch in pool.map(partial(test,stage=stage),files()[stage]) for r in batch]
        c=Counter()
        for r in events:
            c['lost_every_late_button']+=1
            if not r['controlled']:continue
            c['owner_controlled_at_earlier_tick']+=1
            arms=r['arms'];orig=arms[r['original']]
            c['any_early_nonloss']+=any(not a['lost'] for a in arms.values())
            c['any_early_live_retention']+=any(not a['lost'] and a['home_at_horizon'] and not a['stopped'] for a in arms.values())
            c['any_early_outlet_before_loss']+=any(a['linked'] for a in arms.values())
            c['original_outlet_before_loss']+=orig['linked']
            c['any_early_outlet_and_no_loss']+=any(a['linked'] and not a['lost'] for a in arms.values())
            c['any_early_controlled_exit']+=any(a['controlled_exit'] for a in arms.values())
        save(OUT/(stage+'.json'),dict(fixtures=40,counts=c))
        print(stage,c,flush=True)


if __name__=='__main__':
    main()
