"""Select and render a complete hard clean win with a multi-player buildup to a goal."""
from pathlib import Path
import json
import subprocess
import sys
from match_store import load_match,save
from measure_delivery_alternatives import OUT
from play_crowded_warning import read
from qualify_inkling import ROOT


def attacks(g):
    rs=g['decisions']+[dict(state=g['final_state'])];result=[]
    for i in range(1,len(rs)):
        if rs[i]['state']['score'][0]==rs[i-1]['state']['score'][0]:continue
        start=i-1
        while start>0 and i-start<250:
            old=rs[start-1]['state']
            if old['mode']!='normal' or old['possession'][0]==1 or old['score']!=rs[i-1]['state']['score']:break
            start-=1
        touches=[];passes=[]
        for j in range(start,i):
            r=rs[j];side,shirt=r['state']['possession']
            if side!=0:continue
            if not touches or shirt!=touches[-1][1]:touches.append([j,shirt])
            if r.get('reply') in ('p','h','l') and (not passes or shirt!=passes[-1][1]):passes.append([j,shirt,r['action']])
        if len(touches)>=3 and len(passes)>=2:result.append(dict(goal=i,touches=touches,requests=passes))
    return result


def main():
    selected='--pass-risk' in sys.argv
    spec=OUT/'full-hard-matches' if selected else OUT/'receiver-at-contact/full-hard-matches'
    stage='fresh' if selected else 'screen';r=read(spec/(stage+'.json'));candidates=[]
    for p in r['pairs']:
        a,b=p['current'],p['forecast']
        if not p['changes'] or b[1] or b[0]<2 or a[0]-a[1]>=b[0]:continue
        path=next(spec.glob(f"{stage}-*/forecast/match-{p['seed']}.json"));g=load_match(path)
        for chain in attacks(g):candidates.append((len(set(n for _,n in chain['touches'])),len(chain['requests']),-p['seed'],path,p,chain))
    if not candidates:return
    _,_,_,path,p,chain=max(candidates,key=lambda x:x[:3]);out=path.with_suffix('.mp4')
    if not out.is_file():subprocess.run([str(ROOT/'.football/bin/python'),str(ROOT/'replay.py'),str(path)],check=True)
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(out)]))['streams'][0]
    assert stream['codec_name']=='h264' and int(stream['nb_frames'])==3011
    save(OUT/('pass-risk-full-match-video.json' if selected else 'full-match-video.json'),dict(seed=p['seed'],original=p['current'],score=p['forecast'],chain=chain,stream=stream,path=str(out.relative_to(OUT)),
        selection='Clean win with at least two goals and a higher goal difference than the incumbent on the same seed. Among qualifying open-play goals, select the buildup involving the most distinct teammates before the opponent next controls the ball.'))
    print(p['seed'],p['forecast'],chain,out,flush=True)

if __name__=='__main__':main()
