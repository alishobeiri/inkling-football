"""Ask hosted Inkling both receiver descriptions at the same archived decision points."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from match_store import load_match,save
from compare_dribble_pursuit import CACHE
from evaluate_inkling import DecisionCache
from fit_delivery_alternatives import outcome
from measure_delivery_alternatives import OUT,fixtures
from pass_delivery_value import offer as rough,SYSTEM
from pass_recipient_forecast import offer as ranked
from play_crowded_warning import read


def collect(stage,path,models):
    g=load_match(path);rows=g['decisions'];items=[]
    for r in read(OUT/stage/path.name)['records']:
        i=r['tick'];o=r['original'];options=[fn(rows,i,o,m) for fn,m in zip((rough,ranked),models)]
        if options[1]:assert options[0] and options[0][1]['options']==options[1][1]['options']
        if options[0]:items.append(dict(stage=stage,seed=g['seed'],tick=i,original=o,menus=options,arms=r['arms']))
    return items


def main():
    home=OUT/'receiver-at-contact';models=[read(p/'full-hard-matches/player/features.json')['lead_contact']['pass_delivery'] for p in (OUT,home)]
    fs=fixtures();cache=DecisionCache(CACHE,'',(fs['screen'][0].parent/'sampler-checkpoint.txt').read_text().strip());records=[]
    try:
        for stage in ('screen','confirm'):
            with ThreadPoolExecutor(3) as pool:rows=[r for batch in pool.map(lambda p:collect(stage,p,models),fs[stage]) for r in batch]
            texts=sorted({menu[0] for r in rows for menu in r['menus'] if menu})
            with ThreadPoolExecutor(6) as pool:keys=dict(zip(texts,pool.map(lambda t:cache.choose(t,SYSTEM),texts),strict=True))
            for r in rows:
                choices={k:(keys[m[0]] if m else r['original']) for k,m in zip(('geometry','ranked'),r['menus'])}
                for m,k in zip(r['menus'],choices.values()):assert not m or k in m[1]['options']
                results={k:outcome(r['arms'][action]) for k,action in dict(original=r['original'],**choices).items()}
                records.append(dict(stage=stage,seed=r['seed'],tick=r['tick'],original=r['original'],choices=choices,
                                    shared=bool(r['menus'][1]),results=results))
    finally:cache.db.close()
    summary={}
    for group in ('screen','confirm'):
        rs=[r for r in records if r['stage']==group]; summary[group]=dict(opportunities=len(rs),shared=sum(r['shared'] for r in rs),
                 changed_between_contexts=sum(r['choices']['ranked']!=r['choices']['geometry'] for r in rs),
                 totals={k:sum((Counter(r['results'][k]) for r in rs),Counter()) for k in ('original','geometry','ranked')})
    save(home/'same-positions.json',dict(groups=summary,records=records));print(summary,flush=True)

if __name__=='__main__':main()
