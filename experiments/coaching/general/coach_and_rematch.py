"""Review the completed baseline with Astra and Fable, then record one paired rematch."""
import os, json, subprocess, sys, time
from pathlib import Path
from tempfile import NamedTemporaryFile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
from football_loop import coach, coach_evidence
from match_store import load_match, save


def atomic_text(path, value):
    with NamedTemporaryFile('w',dir=path.parent,delete=False) as tmp:
        tmp.write(value.rstrip()+'\n')
    Path(tmp.name).replace(path)

def main():
    first=ROOT/'runs/11v11-local-match'
    second=ROOT/'runs/11v11-coached-rematch'
    second.mkdir(exist_ok=True)
    folder=first/'round-01'
    match=folder/'match-01.json'
    while not (match.is_file() and (first/'gameplay.mp4').is_file()):
        time.sleep(10)
    first_game=load_match(match)
    assert first_game['finished'], 'Full-time trace required for coaching'
    print('Baseline is complete. Preparing coach evidence.',flush=True)
    save(folder/'coaching-evidence.json',coach_evidence(first_game))
    load_dotenv(ROOT/'.env')
    tactics=folder/'fable.txt'
    if not tactics.is_file():
        for attempt in range(3):
            try:
                final=coach([first_game],folder)
                if not final.strip(): raise RuntimeError('Empty final tactics')
                atomic_text(tactics,final)
                break
            except (RuntimeError,OSError) as e:
                print('Coach request:',str(e)[:600],flush=True)
                if attempt==2:raise
                time.sleep(10*(attempt+1))
    print('Astra draft and Fable final tactics saved. Starting hosted rematch.',flush=True)
    (second/'coaches.json').write_text(json.dumps(dict(drafter='gpt-6.2-astra',editor='claude-fable-5-2',
        evidence=str(folder/'coaching-evidence.json'),tactics=str(tactics),paired_seed=first_game['seed']))+'\n')
    if not (second/'gameplay.mp4').exists():
        with (second/'match.log').open('a') as log:
            worker=subprocess.Popen(['/usr/bin/caffeinate','-i',str(ROOT/'.football/bin/python'),'-u',
                str(ROOT/'.deps/record_full_match.py'),str(second),'--hosted','--tactics-file',str(tactics)],
                stdout=log,stderr=subprocess.STDOUT)
            (second/'match.pid').write_text(str(worker.pid)+'\n')
            print('Rematch worker:',worker.pid,flush=True)
            status=worker.wait()
            if status: raise RuntimeError(f'Rematch worker exited {status}')
    for run in (first, second):
        check=subprocess.run([str(ROOT/'.football/bin/python'),str(ROOT/'.deps/verify_full_match.py'),str(run)],
                             capture_output=True,text=True)
        if check.returncode:
            raise RuntimeError(check.stderr[-1200:])
        obj=json.loads(check.stdout)
        save(run/'verification.json',obj)
        print(run.name,obj['score'],obj['verified_decisions'],flush=True)
    print('Both matches completed and verified.',flush=True)

if __name__=='__main__': main()
