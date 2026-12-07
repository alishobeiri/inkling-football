"""Show two genuine hard-game forks in which opposite defensive choices secured the ball."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess

from evaluate_inkling import simulator_slot
from finish_ground_outlet_matches import setup, state_hash
from football_loop import state
from match_store import load_match, save
from play_crowded_warning import read
from render_receiver_place_decision import render_pair
from study_second_defender import OUT, files

CASES = [(1054369211, 965, 'cover'), (1174483130, 339, 'step')]


def main():
    paths = {int(p.stem[6:]):p for p in files()['train']}
    manifest = []
    with TemporaryDirectory(dir=OUT) as name:
        work = Path(name)
        for n, (seed, tick, better) in enumerate(CASES, 1):
            p = paths[seed]
            record = next(r for r in read(OUT/'matched-roles/train'/f'seed-{seed}.json')['records'] if r['tick']==tick)
            tag = record['tag']
            arms = {role:dict(record['arms'][tag[role]], checks={}) for role in ('step','cover')}
            assert arms[better]['secured'] and sum(int(a['secured']) for a in arms.values()) == 1
            g = load_match(p)
            with simulator_slot():
                env, keys, ids = setup(g,p)
                try:
                    obs = env.reset()[0]
                    for row in g['decisions'][:tick]:
                        obs = env.step(ids[row['action']])[0][0]
                    snap = env.get_state()
                    for arm in arms.values():
                        env.set_state(snap)
                        assert state(env.unwrapped.observation()[0],12,g['features']) == g['decisions'][tick]['state']
                        for j,k in enumerate(arm['buttons'],1):
                            obs = env.step(ids[keys[k]])[0][0]
                            if j <= 50:
                                arm['checks'][str(j)] = state_hash(state(obs,12,g['features']))
                        assert state_hash(state(obs,12,g['features'])) == arm['end_hash']
                finally:
                    env.close()
            case = dict(seed=seed,tick=tick,arms=arms)
            header = f"Our #{tag['challenger']} challenges. Where should @ #{tag['actor']} go?"
            render_pair(p, case, ('step','cover'), ('Step toward the ball','Cover the route to goal'),
                        work/f'{n}.mp4', headline=header, mark_decision=True, post_ticks=50,decision_label='DEFENDER CHOOSES')
            manifest.append(dict(seed=seed,tick=tick,controlled=tag['actor'],challenging=tag['challenger'],
                                 secured_arm=better, hosted_first=record['chosen'], decision=record['context'],
                                 arms={k:{f:a[f] for f in ('secured','first_shirt','first_tick','secure_tick','end_hash')} for k,a in arms.items()}))
        (work/'clips.txt').write_text(''.join(f"file '{i}.mp4'\n" for i in range(1,3)))
        dest = OUT/'cover-or-step.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','1','-i',str(work/'clips.txt'),
                        '-c','copy','-movflags','+faststart',str(work/'reel.mp4')],check=True)
        meta = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
            '-show_entries','stream=codec_name,width,height,nb_read_frames,duration','-of','json',str(work/'reel.mp4')]))['streams'][0]
        assert meta['codec_name']=='h264' and int(meta['nb_read_frames'])==272
        (work/'reel.mp4').replace(dest)
        save(OUT/'cover-or-step-video.json', dict(clips=manifest, video=meta, length_per_decision_ticks=50))
        print(meta,flush=True)


if __name__ == '__main__':
    main()
