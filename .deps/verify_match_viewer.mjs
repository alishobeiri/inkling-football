import {spawn} from 'node:child_process';
import {mkdtemp,readFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const wait=ms=>new Promise(r=>setTimeout(r,ms));
const dir=await mkdtemp(join(tmpdir(),'inkling-watch-'));
const chrome=spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',['--headless=new','--disable-background-networking','--disable-extensions','--no-first-run','--no-default-browser-check','--autoplay-policy=no-user-gesture-required','--remote-debugging-port=0','--user-data-dir='+dir,'http://127.0.0.1:8095/'],{stdio:'ignore'});
let socket;
try{
 let port;
 for(let i=0;i<100;i++){try{port=(await readFile(join(dir,'DevToolsActivePort'),'utf8')).split('\n')[0];break;}catch{await wait(100);}}
 if(!port)throw Error('Chrome failed to start');
 let target;
 for(let i=0;i<40;i++){target=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(t=>t.url.includes(':8095'));if(target)break;await wait(200);}
 socket=new WebSocket(target.webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
 let id=0;
 function val(expression){return new Promise((resolve,reject)=>{const call=++id;const handler=e=>{const o=JSON.parse(e.data);if(o.id===call){socket.removeEventListener('message',handler);resolve(o.result?.result?.value);}};socket.addEventListener('message',handler);socket.send(JSON.stringify({id:call,method:'Runtime.evaluate',params:{expression,returnByValue:true}}));});}
 let first=null;
 for(let i=0;i<40;i++){
   const v=await val('(()=>{const v=document.querySelector("video");return {end:v.buffered.length?v.buffered.end(v.buffered.length-1):0,time:v.currentTime,ready:v.readyState,error:v.error?.message,status:document.querySelector("#status").textContent}})()');
   if(v?.error)throw Error(v.error);
   if(first===null&&v?.end>0){first=v;console.log('Player opened',JSON.stringify(v));}
   if(first&&v.end>first.end&&v.time>first.time){console.log('Open player grew',JSON.stringify(v));break;}
   if(i===39)throw Error('Player did not advance: '+JSON.stringify(v));
   await wait(1000);
 }
}finally{socket?.close();chrome.kill('SIGTERM');}
