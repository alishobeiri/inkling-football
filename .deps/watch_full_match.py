"""Serve just this match on loopback and append newly recorded video to open players."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import json, sys

run = Path(sys.argv[1]).resolve()
live = run / 'gameplay-in-progress.mp4'
final = run / 'gameplay.mp4'
page = b"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling 2 Mini | Match replay</title>
<style>body{margin:0;background:#121713;color:#f4f5ef;font:16px system-ui,sans-serif}main{max-width:960px;margin:5vh auto;padding:0 18px}h1{font-size:clamp(20px,3vw,32px);font-weight:600}video{display:block;width:100%;aspect-ratio:960/604;background:#080a08}p{font-variant-numeric:tabular-nums;color:#b6c5b6;line-height:1.55}a{color:#c9e9c8}small{display:block;color:#a0aba0}</style>
<main><h1>Inkling 2 Mini &middot; 11 vs 11</h1><video id="game" controls muted playsinline></video>
<p id="status" aria-live="polite">Loading the recording&hellip;</p><small id="notice"></small></main>
<script>
const game=document.querySelector('#game'), statusLine=document.querySelector('#status'), notice=document.querySelector('#notice');
const mime='video/mp4; codecs="avc1.64001F"';
let source, buffer, offset=0, busy=false, useFallback=false, lastBytes=-1, interrupted=false;
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function fallback(s){
  if(s.complete){if(!game.src.includes('/movie?final'))game.src='/movie?final=1';return;}
  if(lastBytes===s.bytes)return;
  if(lastBytes>=0 && !game.ended && game.readyState>=3 && game.duration-game.currentTime>0.25)return;
  const at=game.currentTime||0,play=lastBytes<0||!game.paused||game.ended;
  lastBytes=s.bytes;game.src='/movie?size='+s.bytes;
  game.addEventListener('loadedmetadata',()=>{game.currentTime=Math.min(at,game.duration||at);if(play)game.play().catch(()=>{});},{once:true});
}
async function poll(){
  if(busy)return;busy=true;
  try{
    const s=await (await fetch('/status',{cache:'no-store'})).json();
    if(s.complete){
      if(!game.src.includes('/movie?final')){
        const old=game.currentTime||0;
        game.src='/movie?final=1';
        game.addEventListener('loadedmetadata',()=>{if(old<game.duration)game.currentTime=old;if(!interrupted)game.play().catch(()=>{});},{once:true});
      }
      statusLine.textContent=(s.segment?'20-minute result':'Full time')+'  |  Inkling '+s.score[0]+' - '+s.score[1]+' CPU  |  '+s.decisions+' decisions';
      notice.textContent=s.segment?'The recording ends at the comparison cutoff.':'Full match available.';
      return;
    }
    if(useFallback){await fallback(s);}
    else if(source.readyState==='open' && buffer){
      if(offset>s.bytes){location.reload();return;}
      while(offset<s.bytes){
        const response=await fetch('/bytes?from='+offset,{cache:'no-store'});
        if(!response.ok)throw Error('video read');
        const chunk=await response.arrayBuffer();if(!chunk.byteLength)break;
        await new Promise((resolve,reject)=>{buffer.addEventListener('updateend',resolve,{once:true});buffer.addEventListener('error',reject,{once:true});buffer.appendBuffer(chunk);});
        offset+=chunk.byteLength;
        if(buffer.buffered.length){source.duration=buffer.buffered.end(buffer.buffered.length-1);}
      }
      if(s.complete && offset>=s.bytes && !buffer.updating)source.endOfStream();
    }
    const end=game.buffered.length?game.buffered.end(game.buffered.length-1):0;
    const available=Number.isFinite(end)?Math.floor(end):0;
    statusLine.textContent=(s.complete?'Full time':s.decisions?'Recording':'Waiting for kickoff')+'  |  Inkling '+s.score[0]+' - '+s.score[1]+' CPU  |  '+s.decisions+' decisions  |  '+Math.floor(available/60)+':'+String(available%60).padStart(2,'0')+' available';
    if(!interrupted && game.paused && available>0)game.play().catch(()=>{});
    notice.textContent=s.complete?'Full match available.':"Playback pauses at the latest frame while Inkling chooses its next action.";
  }catch(e){notice.textContent='Waiting for the next recording update.';}finally{busy=false;}
}
game.addEventListener('pause',()=>{if(!game.ended && game.readyState>=3)interrupted=true;});
game.addEventListener('play',()=>{interrupted=false;});
if(window.MediaSource&&MediaSource.isTypeSupported(mime)){
  source=new MediaSource();game.src=URL.createObjectURL(source);
  source.addEventListener('sourceopen',()=>{if(!buffer){buffer=source.addSourceBuffer(mime);poll();}},{once:true});
}else{useFallback=true;}
poll();setInterval(poll,2500);
</script></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send_data(self, body, mime, status=200, extra=None):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        for k,v in (extra or {}).items(): self.send_header(k,v)
        self.end_headers()
        try: self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError): pass
    def do_GET(self):
        u=urlsplit(self.path)
        if u.path=='/':
            return self.send_data(page,'text/html; charset=utf-8')
        if u.path=='/status':
            journal=run/'decisions.jsonl'
            rows=journal.read_text().splitlines() if journal.exists() else []
            if rows and not rows[-1].endswith('}'):rows.pop()
            score=json.loads(rows[-1])['score'] if rows else [0,0]
            game_path=run/'round-01/match-01.json'
            finished=final.exists() and game_path.exists()
            segment=False
            decisions=len(rows)
            if finished:
                game=json.loads(game_path.read_text())
                score=game['score'];segment=bool(game.get('segment'));decisions=len(game['decisions'])
            size=final.stat().st_size if finished else (live.stat().st_size if live.exists() else 0)
            return self.send_data(json.dumps(dict(complete=finished,bytes=size,segment=segment,
                                                 decisions=decisions,score=score)).encode(),'application/json')
        if u.path=='/bytes':
            try: start=int(parse_qs(u.query)['from'][0])
            except (ValueError,KeyError,IndexError): return self.send_error(400)
            if start<0:return self.send_error(400)
            with live.open('rb') as src:
                src.seek(start)
                return self.send_data(src.read(1024*1024),'application/octet-stream')
        if u.path=='/movie':
            file=final if 'final=' in u.query and final.exists() else live
            size=file.stat().st_size
            lo,hi=0,size-1
            r=self.headers.get('Range')
            if r:
                try:
                    a,b=r.removeprefix('bytes=').split('-')
                    if a:lo=int(a);hi=min(int(b),hi) if b else hi
                    else:lo=max(0,size-int(b))
                    if not 0<=lo<=hi<size:raise ValueError()
                except ValueError: return self.send_error(416)
            self.send_response(206 if r else 200);self.send_header('Content-Type','video/mp4')
            self.send_header('Content-Length',str(hi-lo+1));self.send_header('Cache-Control','no-store')
            self.send_header('Accept-Ranges','bytes')
            if r:self.send_header('Content-Range',f'bytes {lo}-{hi}/{size}')
            self.end_headers()
            with file.open('rb') as src:
                src.seek(lo)
                remaining=hi-lo+1
                try:
                    while remaining:
                        data=src.read(min(remaining,1024*1024))
                        if not data:break
                        self.wfile.write(data);remaining-=len(data)
                except (BrokenPipeError,ConnectionResetError):pass
            return
        self.send_error(404)

ThreadingHTTPServer(('127.0.0.1',int(sys.argv[2]) if len(sys.argv)>2 else 8095),Handler).serve_forever()
