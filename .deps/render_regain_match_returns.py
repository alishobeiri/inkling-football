"""Render two held-out native examples, one favoring a pass and one favoring a carry."""
from pathlib import Path
import subprocess

from bootstrap_support_role import wait
from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup,state_hash
from finish_regain_pass_or_carry import OUT
from football_loop import state
from match_store import load_match,save
from play_crowded_warning import read
from player_context import KEY_TO_ACTION
from render_receiver_place_decision import render_pair
from score_regain_match_policy import HELD,all_paths


def gd(score):
    return score[0]-score[1]


def main():
    pool={-1:[],1:[]};paths=all_paths()
    for group in HELD:
        wait(OUT/(group+'.json'))
        for p in paths[group]:
            for r in read(OUT/group/p.name.replace('match-','seed-'))['records']:
                factor=1 if r['tag']['passing']==r['alternate_button'] else -1
                short=(gd(r['short']['150'][1])-gd(r['short']['150'][0]))*factor
                terminal=(gd(r['alternate'])-gd(r['current']))*factor
                if short*terminal>0:
                    direction=1 if short>0 else -1
                    pool[direction].append((r['seed'],p,r))
    clips=[]
    for sign in (1,-1):
        if not pool[sign]:continue
        seed,p,r=min(pool[sign],key=lambda x:x[0])
        tag=r['tag'];t=r['tick'];g=load_match(p);rows=g['decisions']
        normal=tag['original'];scores={normal:r['current'],r['alternate_button']:r['alternate']}
        modes=('pass','carry');buttons=[tag['passing'],tag['carry']]
        arms={};snapshots={}
        with simulator_slot():
            env,keys,ids=setup(g,p)
            try:
                raw=env.reset()[0]
                for row in rows[:t]:raw=env.step(ids[row['action']])[0][0]
                assert state(raw,12,g['features'])==rows[t]['state'];snap=env.get_state()
                for name,key in zip(modes,buttons):
                    sequence=''.join(row['reply'] for row in rows[t:t+160]) if key==normal else r['buttons'][:160]
                    assert sequence[0]==key
                    env.set_state(snap);raw=env.unwrapped.observation()[0]
                    checks={};states=[]
                    for j,k in enumerate(sequence):
                        s=state(raw,12,g['features']);states.append(s)
                        if key==normal:assert rows[t+j]['state']==s
                        if j in (50,150):assert s['score']==r['short'][str(j)][0 if key==normal else 1]
                        checks[str(j)]=state_hash(s)
                        raw=env.step(ids[keys[k]])[0][0]
                    arms[name]=dict(buttons=sequence,checks=checks);snapshots[name]=states
            finally:env.close()
        first=next(i for i in range(1,151) if sign*(gd(snapshots['pass'][i]['score'])-gd(snapshots['carry'][i]['score']))>0)
        end=first+8
        dest=OUT/('pass-helped.mp4' if sign>0 else 'carry-helped.mp4')
        title=f"@ #{tag['actor']} wins the ball. Pass toward #{tag['receiver']} or carry {KEY_TO_ACTION[tag['heading']].replace('_',' ')}?"
        render_pair(p,dict(seed=seed,tick=t,arms=arms),modes,
                    ('Pass first, then Inkling plays','Carry first, then Inkling plays'),dest,headline=title,
                    mark_decision=True,post_ticks=end,decision_label='FIRST DIFFERENT BUTTON')
        clips.append(dict(video=dest.name,seed=seed,tick=t,lead_at=first,score=tag['score'],
                          full_time={m:scores[k] for m,k in zip(modes,buttons)},buttons=buttons))
    save(OUT/'paired-replays.json',dict(selection='Lowest-numbered held seed in each direction for which the fifteen-second and full-time goal differences favor the same action. The first button is assigned for the paired experiment; every following button is chosen by the frozen Inkling.',clips=clips))
    if len(clips)==2:
        parts=OUT/'regain-replay-parts.txt'
        parts.write_text(''.join("file '"+c['video']+"'\n" for c in clips))
        dest=OUT/'pass-or-carry-replays.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','1','-i',str(parts),
                        '-c','copy','-movflags','+faststart',str(dest)],check=True)


if __name__=='__main__':
    main()
