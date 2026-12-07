import sys, subprocess, time, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from football_loop import coach,coach_evidence
from match_store import save,load_match
from dotenv import load_dotenv
load_dotenv(ROOT/'.env')
baseline=ROOT/'runs/11v11-local-match'
out=ROOT/'runs/11v11-coached-rematch'
folder=baseline/'round-01'
game=load_match(folder/'match-01.json')
assert game['frames']==668
e=coach_evidence(game)
e['segment']='opening 20 in-game minutes'
save(folder/'coaching-evidence.json', e)
print('Baseline first 20:',game['score'],e['right_choices'],flush=True)
tactics=folder/'fable.txt'
if not tactics.is_file():
    final=coach([game],folder,'The baseline and rematch are 20-minute openings on seed 42, playing for a win. The user observed repeated right regardless of the state. The new decision report explicitly shows who has the ball, the keypad bearings from @ to ball and goals, held movement, and the change in ball distance. Provide compact if/then tactics that change with those facts. Include how to defend when the ball is behind, support a teammate, and choose a pass or shot when carrying. Use only findings supported by the trace.')
    tmp=tactics.with_suffix('.tmp');tmp.write_text(final.strip()+'\n');tmp.replace(tactics)
print('Astra and Fable complete. Starting the 20-minute rematch.',flush=True)
save(out/'coaches.json',dict(drafter='gpt-6.2-astra',editor='claude-fable-5-2',evidence=str(folder/'coaching-evidence.json'),tactics=str(tactics),paired_seed=42))
with (out/'match.log').open('a') as log:
    p=subprocess.Popen(['/usr/bin/caffeinate','-i',str(ROOT/'.football/bin/python'),'-u',str(ROOT/'.deps/record_full_match.py'),str(out),'--hosted','--tactics-file',str(tactics),'--twenty-minutes'],stdout=log,stderr=subprocess.STDOUT)
    (out/'match.pid').write_text(str(p.pid)+'\n')
    sys.exit(p.wait())
