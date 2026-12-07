"""Offer the price of an interception when the same first-touch pass and carry are available."""
from collections import Counter
from math import dist
from pathlib import Path
import sys

from branch_return_run import collect
from compare_clean_defenses import frozen_json
from compare_dribble_pursuit import CACHE
from confirm_secure_regain_pass import summary
from counterattack_exposure import cover,pass_interception,threat
from evaluate_inkling import DecisionCache
from fit_counterattack_exposure import OUT as LEARN
from pass_delivery_value import routes
from passing_targets import held_key
from play_crowded_warning import read
from probe_incoming_receiver_policy import engine
from sampling_protocol import MENU_SUFFIX
from short_pass_projection import UNIT,projected
from shot_preparation import metres
from study_second_defender import OUT as STUDY
from test_first_touch_pass_or_carry import offer as plain, FIXTURES, OUT as PRIOR

OUT=LEARN/'first-touch-outlets'
SYSTEM=('You control @, attacking right. Compare the attack each first touch can start with the counterattack '
        'it could allow. The cover count is outfielders within 6 m of the direct route to our goal. '
        'Goal and box percentages describe similar turnovers only if the ball is lost. Choose one button.'+MENU_SUFFIX)


def loss_point(s,button,passes):
    if button in passes:
        return pass_interception(s,button,passes[button])
    head=held_key(s) if button=='5' else button
    pos=metres(s['ours'][s['active']]);velocity=metres(s['ours_direction'][s['active']])
    opps=[i for i,on in enumerate(s['theirs_active']) if on]
    if head in UNIT:
        ux,uy=UNIT[head]
        places=[(step,(pos[0]+velocity[0]+(step-1)*.65*ux,pos[1]+velocity[1]+(step-1)*.65*uy))
                for step in (2,4,6)]
    else:
        places=[(0,metres(s['ball']))]
    gap,shirt,where,when=min((dist(projected(s,'theirs',n,step),p),n,p,step)
                             for step,p in places for n in opps)
    return dict(rival=shirt,point=where,ticks=when,gap=gap,facts=cover(s,where,when))


def offer(rows,i,original,model):
    p=plain(rows,i,original,None)
    if p is None:return
    text,tag=p
    keys=tag['options'];s=rows[i]['state'];passes=routes(s)
    header,labels=text.split(keys[0]+'=',1)
    options=(keys[0]+'='+labels).split(' | ')
    estimates={}
    for n,(key,label) in enumerate(zip(keys,options,strict=True)):
        assert label.startswith(key+'=')
        at=loss_point(s,key,passes)
        f=at['facts'];goal,box=threat(f,model)
        options[n]=(label+f". If lost here: {f['depth']:.0f} m from our goal, {f['narrow']} covering; "
                    f"their box entry {100*box:.0f}%, goal {100*goal:.1f}%")
        estimates[key]=dict(point=[round(a,2) for a in at['point']],rival=at['rival'],cover=f['narrow'],
                            goal=round(goal,5),box=round(box,5))
    return header+' | '.join(options),dict(**tag,at_loss=estimates)


def cached_player(folder):
    cache=DecisionCache(CACHE,'',(folder/'sampler-checkpoint.txt').read_text().strip())
    cache.register_specialists(read(folder/'features.json'))
    return cache


def run_phase(name,folders,script=__file__,output=OUT):
    results=[]
    for folder in folders:
        proofs=read(folder/'verified-decisions.json')
        paths=[folder/f"match-{r['seed']}.json" for r in proofs if r['verified_decisions']==3001]
        assert len(paths)==20
        cache=cached_player(folder)
        try:
            results.extend(collect(paths,name,cache,output,script))
        finally:
            cache.db.close()
            for c in cache.specialists.values():c.db.close()
    return results


def groups():
    return {'replayed':[FIXTURES/f'screen-{i}/current' for i in (1,2)],
            'separate':[STUDY/f'narrow-lead-independent/first-{i}/current' for i in (1,2)]}


def qualifies(data):
    a,b=data['totals'].values()
    return (data['changed']>=12 and b['ga']<=a['ga'] and b['gf']-b['ga']>=a['gf']-a['ga']
            and b['own_half_loss']<=a['own_half_loss'] and b['advanced']>=a['advanced']
            and (b['gf']>a['gf'] or b['ga']<a['ga'] or b['safe_outlet']>a['safe_outlet']))


def main():
    OUT.mkdir(exist_ok=True)
    sets=groups()
    seedsets={name:sorted(r['seed'] for folder in folders for r in read(folder/'verified-decisions.json')) for name,folders in sets.items()}
    old=read(LEARN/'design.json')['seeds']
    assert len({s for vs in seedsets.values() for s in vs})==80
    assert not {s for vs in seedsets.values() for s in vs}.intersection(s for vs in old.values() for s in vs)
    frozen_json(OUT/'design.json',dict(seeds=seedsets,system=SYSTEM,
        method='Hold the available first-touch buttons, their order and the pass/carry geometry fixed. Add projected interception position, outfield cover, and the consequences of similar losses. Compare independently reacting fifteen-second continuations in the original 40 fixtures and another 40. Check the original fixture bank against the earlier menu and native trajectory hashes. To progress require clean defense and preserved goal difference, progress and possession in both groups.'))
    totals={}
    oldrows={(r['seed'],r['tick']):r for f in PRIOR.glob('group-*/seed-*.json') for r in read(f)['records']}
    details=Counter()
    for name,folders in sets.items():
        rows=run_phase(name,folders)
        if name=='replayed':
            assert {(r['seed'],r['tick']) for r in rows}==set(oldrows)
            for r in rows:
                old=oldrows[(r['seed'],r['tick'])]
                assert old['tag']['options']==r['tag']['options'] and old['arms']['current']==r['arms']['current']
                if old['chosen']==r['chosen']:assert old['arms']['read']==r['arms']['read']
                details['changed_from_plain_menu']+=r['chosen']!=old['chosen']
        total=summary(rows)
        totals[name]=dict(**total,qualified=qualifies(total))
        frozen_json(OUT/(name+'.json'),totals[name])
        print(name,totals[name],flush=True)
    report=dict(groups=totals,relative_to_plain=details,qualified=all(g['qualified'] for g in totals.values()))
    frozen_json(OUT/'decision.json',report)
    print('Qualified',report['qualified'],flush=True)


if __name__=='__main__':
    if sys.argv[1:2]==['--engine']:
        engine(Path(sys.argv[2]),sys.argv[3],output=OUT,system_prompt=SYSTEM,offer_fn=offer,
               model_path=LEARN/'model.json',observe_possession=True,observe_progress=True,
               possession_ticks=50,before_first_concession=False)
    else:main()
