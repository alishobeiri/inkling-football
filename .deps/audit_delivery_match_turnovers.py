"""Find whether scoring attacks after our own-half turnovers fall across the paired games."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
from match_store import load_match,save
from own_half_possessions import own_half_outcomes
from passing_reward import passing_stats
from play_crowded_warning import read
from play_delivery_alternatives import OUT,PREVIOUS,BLOCK
from review_loft_concessions import origin


def one(path):
    g=load_match(path);rows=g['decisions']+[dict(state=g['final_state'])];goals=Counter(); passes=passing_stats(g)
    for i in range(1,len(rows)):
        a,b=rows[i-1]['state']['score'],rows[i]['state']['score']
        if a[1]==b[1]:continue
        z=origin(rows,i);goals[z['kind']]+=1
        if not a[1]:goals['first_from_'+z['kind']]+=1
    return dict(possession=own_half_outcomes(g),goals=goals,passes=passes)


def main():
    result={}
    independent='--independent' in sys.argv
    root=OUT.parent/'independent-validation' if independent else OUT
    cohorts={'third':read(root/'design.json')['seeds']} if independent else read(root/'design.json')['groups']
    for stage,seeds in cohorts.items():
        if not (root/('results.json' if independent else stage+'.json')).exists():continue
        arms={'current':[],'forecast':[]}
        for j,block in enumerate(seeds,1):
            for k in arms:
                folder=(PREVIOUS/f'{BLOCK}-{j}' if stage=='screen' and k=='current' else root/f'{stage}-{j}')/k
                arms[k].extend(folder/f'match-{s}.json' for s in block)
        with ProcessPoolExecutor(3) as pool:
            result[stage]={}
            for a,ps in arms.items():
                rows=list(pool.map(one,ps));result[stage][a]={k:sum((Counter(r[k]) for r in rows),Counter()) for k in rows[0]}
    save(root/'turnovers.json',result);print(result,flush=True)

if __name__=='__main__':main()
