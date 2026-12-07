"""Render the first tactical divergence in a pair where the ordinary player soon surrendered its lead."""
from pathlib import Path
from finish_ground_outlet_matches import state_hash
from match_store import load_match,save
from play_crowded_warning import read
from render_receiver_place_decision import render_pair
from study_second_defender import OUT


def main():
    seed=719240701
    folder=OUT/'narrow-lead-full-matches'
    name=f'match-{seed}.json'
    new=next(folder.glob('screen-*/support/'+name))
    idx=int(new.parent.parent.name[-1])-1
    old=Path(read(folder/'design.json')['baseline_folders'][idx])/name
    games=[load_match(p) for p in (old,new)]
    for p in (old,new):
        assert any(r['seed']==seed and r['verified_decisions']==3001 for r in read(p.parent/'verified-decisions.json'))
    a,b=[g['decisions'] for g in games]
    tick=next(i for i,(u,v) in enumerate(zip(a,b)) if u['reply']!=v['reply'])
    assert tick==753 and all(u['state']==v['state'] for u,v in zip(a[:tick+1],b[:tick+1]))
    start=a[tick]['state']['score']
    eq=next(i for i in range(tick+1,len(a)) if a[i]['state']['score'][0]==a[i]['state']['score'][1])
    assert eq-tick==83 and start==[1,0] and b[eq]['state']['score']==[1,0]
    limit=eq-tick+9
    arms={}
    for name_,rows in [('current',a),('reminder',b)]:
        arms[name_]=dict(buttons=''.join(r['reply'] for r in rows[tick:tick+limit+1]),
                         checks={str(age):state_hash(rows[tick+age]['state']) for age in range(limit+1)})
    dest=OUT/'protecting-a-one-goal-lead.mp4'
    tag=b[tick]['second_defender']
    header=f"One goal up. Our #{tag['challenger']} challenges, @ #{tag['actor']} covers."
    render_pair(old,dict(seed=seed,tick=tick,arms=arms),('current','reminder'),
                ('Current player','One-goal-lead reminder'),dest,headline=header,
                mark_decision=True,post_ticks=limit,decision_label='FIRST DIFFERENT BUTTON')
    save(OUT/'protecting-a-one-goal-lead.json',dict(seed=seed,tick=tick,equalizer=eq,score_at_divergence=start,
        ordinary_at_equalizer=a[eq]['state']['score'],reminder_at_equalizer=b[eq]['state']['score'],
        full_time=[g['score'] for g in games],first_buttons=[a[tick]['reply'],b[tick]['reply']],role=tag,
        selection='Shortest gap between the first changed button and the original equalizer among paired matches where only the current player surrendered its first lead.',
        displayed_frames_verified=limit+1,video=dest.name))
    print(tag['actor'],tag['challenger'],[r[tick]['action'] for r in (a,b)],flush=True)


if __name__=='__main__':main()
