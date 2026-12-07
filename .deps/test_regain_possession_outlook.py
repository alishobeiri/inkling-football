"""Train both outlets' five-second probabilities and judge the resulting prompt at full time."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import sys
import numpy as np

from bootstrap_support_role import wait
from collect_first_touch_action_values import OUT as OLD,sources as archive
from compare_clean_defenses import frozen_json
from finish_regain_pass_or_carry import KICK,OUT,PRIOR
from fit_first_touch_danger import fit
from match_store import load_match,save
from play_crowded_warning import read
from regain_action_value import features
from regain_outlook import OUTCOMES,SYSTEM,outlook,message
from sampling_protocol import displayed_keys
from phase_controls import prompt_keys
from score_regain_match_policy import POLICY,HELD,all_paths,assess,data
from test_counterattack_outlet_context import cached_player

DEST=OUT/'five-second-outlook'


def training_examples(path,group,config):
    g=load_match(path);result=[]
    for r in read(OLD/group/f"seed-{g['seed']}.json")['records']:
        xs,_=features(g['decisions'],r['tick'],r['tag'],config)
        for k,x in xs.items():
            if k not in '123456789pl':continue
            arm=r['arms'][k]
            result.append((x,[arm[event] for event in OUTCOMES]))
    return result


def train():
    config=dict(kick=read(KICK)['models']['raw'],exposure=read(PRIOR/'model.json'))
    old=archive();paths=all_paths()
    old_ids={p.name for k in ('train','check') for p in old[k]}
    assert len(old_ids)==80 and not old_ids.intersection(p.name for k in HELD for p in paths[k])
    items=[]
    with ProcessPoolExecutor(3) as pool:
        for group in ('train','check'):
            items.extend(r for batch in pool.map(partial(training_examples,group=group,config=config),old[group]) for r in batch)
    config['heads']={event:fit([(x,int(y[i])) for x,y in items]) for i,event in enumerate(OUTCOMES)}
    config['rates']={event:float(np.mean([y[i] for _,y in items])) for i,event in enumerate(OUTCOMES)}
    config['training_actions']=len(items)
    frozen_json(DEST/'model.json',config)
    return config


def infer(path,openings,model):
    seed=int(path.stem[6:]);r=openings[seed]
    if not r['tag']:return dict(seed=seed,probabilities={},text=None)
    g=load_match(path);tag=r['tag']
    qs=outlook(g['decisions'],r['tick'],tag,model)
    text=message(tag,qs);assert list(displayed_keys(text,prompt_keys(SYSTEM)))==tag['options']
    return dict(seed=seed,probabilities=qs,text=text)


def main():
    DEST.mkdir(exist_ok=True);wait(POLICY/'reserved-openings.json')
    frozen_json(DEST/'design.json',dict(system=SYSTEM,method='Train three fixed-penalty logistic models on independently reacting five-second action branches in two older groups of forty hard matches. Exclude all validation, confirmation and reserved seeds. Forecast each button’s probability of an own-half loss, a teammate controlling the ball and advancing eight metres. Keep the same opening, buttons, order, score and spatial description as the plain prompt. Choose with the ordinary hosted Inkling, then evaluate its selected branch at the final whistle of every held fixture.'))
    model=train();paths=all_paths()
    cache=cached_player(paths['train'][0].parent)
    try:
        for name in ('train','separate',*HELD):
            openings={r['seed']:r for r in read(POLICY/(name+'-openings.json'))}
            with ProcessPoolExecutor(2) as pool:
                packets=list(pool.map(partial(infer,openings=openings,model=model),paths[name]))
            def choose(p):
                tag=openings[p['seed']]['tag']
                if tag:
                    p['choice']=cache.choose(p['text'],SYSTEM)
                    assert p['choice'] in tag['options']
                else:p['choice']=None
                return p
            with ThreadPoolExecutor(6) as pool:picks=list(pool.map(choose,packets))
            frozen_json(DEST/(name+'-choices.json'),picks)
        groups={}
        for name in ('train','separate',*HELD):
            picks={p['seed']:p['choice'] for p in read(DEST/(name+'-choices.json'))}
            groups[name]=assess(data(name),picks)
            print(name,groups[name],flush=True)
        frozen_json(DEST/'decision.json',dict(qualified=all(groups[k]['qualified'] for k in HELD),groups=groups))
    finally:
        cache.db.close()
        for specialized in cache.specialists.values():specialized.db.close()


if __name__=='__main__':
    main()
