"""Independently check defensive improvement when attacking offside calls stay level or fall."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json
from compare_situational_long import OUT,SEEDS,prepare,arm
from compare_clean_defenses import frozen_json,eligible
from compare_hard_archives import first_changes
from match_store import save

def acceptable(entry,base):
    return (bool(entry['first_changes']) and eligible(entry['score'],base['score']) and entry['passing']['offsides']<=base['passing']['offsides']
            and any(entry['passing'][k]>=base['passing'][k] for k in ('mean_spell_s','completion','share_pct')))
def spec():
    frozen_json(OUT/'match-results-gate.json',dict(description="The main study requires strictly fewer offsides to claim an offside improvement. Independently allow a defensive candidate to be tested on untouched medium seeds if attacking offsides are equal or lower, it wins at least as often, records at least as many clean wins, concedes no more, scores at least 90% as many, strictly improves clean wins or concessions, and maintains at least one possession measure. Candidate screening on development is exploratory. Apply the criteria unchanged to fresh confirmation and report an offside tie explicitly. The original stricter study always takes precedence if it finds a winner."))
def main():
    spec();screen=json.loads((OUT/'development.json').read_text())
    if screen['selected']:
        print('Strict offside candidate takes precedence:',screen['selected']);return
    ds=screen['results'];candidates=[m for m in ('support','attack') if acceptable(ds[m],ds['usual'])]
    pick=max(candidates,key=lambda m:(ds[m]['score']['clean_wins'],-ds[m]['score']['goals_against'],-ds[m]['passing']['offsides'],ds[m]['score']['goals_for']),default=None)
    save(OUT/'defensive-development.json',dict(selected=pick))
    if not pick:print('No defensive candidate');return
    stage='confirmation';root=prepare(stage)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={m:pool.submit(arm,stage,m) for m in ('usual',pick)};rs={m:j.result() for m,j in jobs.items()}
    rs[pick]['first_changes']=first_changes(root/'medium/usual',root/'medium'/pick,SEEDS[stage])
    passed=acceptable(rs[pick],rs['usual']);save(OUT/'defensive-confirmation.json',dict(selected=pick if passed else None,compared=pick,results=rs))
    print(stage,pick,passed,{m:([v['score'][k] for k in ('wins','clean_wins','goals_for','goals_against')],v['passing']['offsides']) for m,v in rs.items()},flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['design']:spec()
    else:main()
