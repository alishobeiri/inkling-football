"""Count when the new heading is undone while the same challenge is still live."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys

from match_store import load_match,save
from passing_targets import held_key
from second_defender import contest
from short_pass_projection import UNIT
from study_second_defender import OUT


def one(path):
    rows=load_match(path)['decisions']
    c=Counter()
    for i,r in enumerate(rows[:-2]):
        tag=r.get('second_defender')
        k=r['reply']
        if not tag or 'intent' in tag or k==tag['original'] or k not in UNIT:
            continue
        role='step' if k==tag['step'] else 'cover'
        c['changed_direction']+=1
        nxt=rows[i+1]
        after=rows[i+2]['state']
        changed=nxt['reply']=='x' or (nxt['reply'] in UNIT and nxt['reply']!=k)
        f=contest(nxt['state'])
        same=bool(f and f['actor']==tag['actor'] and f['rival']==tag['rival']
                  and f['challenger']==tag['challenger'] and r['state']['score']==nxt['state']['score'])
        c['next_changed_button']+=changed
        c['same_challenge']+=same
        c['same_challenge_next_changed']+=same and changed
        if same and f[role]==k:
            c['same_run_still_aligned']+=1
            c['aligned_next_changed']+=changed
            c['aligned_next_restored_ordinary']+=bool(changed and nxt['reply']==tag['original'])
        c['first_heading_applied']+=held_key(nxt['state'])==k
        c['same_actor_two_ticks']+=after['active']==tag['actor']
    return c


def main(kind):
    d=OUT/(kind+'-full-matches')
    ps=sorted(d.glob('screen-*/support/match-*.json'))
    assert len(ps)==40
    with ProcessPoolExecutor(3) as pool:
        total=sum(pool.map(one,ps),Counter())
    save(d/'continued-runs.json',dict(fixtures=len(ps),counts=total))
    print(kind,total,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
