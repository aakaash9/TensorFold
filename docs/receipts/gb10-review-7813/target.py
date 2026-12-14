"""Run the unmodified TensorFold benchmark clients on one 1M context server at a time."""
import threading, contextlib, datetime, fcntl, json, os, pathlib, socket, subprocess, sys, time, urllib.request
root=pathlib.Path.cwd()
sys.path.insert(0,str(root/'base'/'tools'))
import bench_cache, bench_concurrent
os.environ.update(HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
endpoint='http://127.0.0.1:8888'
model=os.environ['name']
rev=os.environ['rev']
snapshot=pathlib.Path(os.environ['model'])
idnum=(root/"which").read_text().strip()
lock=open(root/'trace-panel.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
def log(*args):
    print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def avail():
    return int(next(l.split()[1] for l in pathlib.Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1048576
def guard(proc, stop, meter):
    while not stop.wait(.25):
        meter[0]=min(meter[0],avail())
        if meter[0] < 6 and proc.poll() is None:
            log('Memory floor reached, terminating this test')
            proc.terminate()
            return
def idle():
    if avail() < 90: raise RuntimeError("insufficient idle memory")
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',8888))
    for attempt in range(8):
        procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        if not procs: return
        time.sleep(2)
    raise RuntimeError('GPU busy')
@contextlib.contextmanager
def serve(key,mode,widths,cache):
    for n in widths:
        idle()
        log('START',key,mode,'request parallel',n)
        cmd=[str(root/key/'zig-out/native/bin/tensorfold-native'),'serve',str(snapshot),'--host','127.0.0.1','--port','8888','--context','1048576','--parallel',str(n),'--no-update-check','--name',model,'--chat-template',str(snapshot/'tokenizer-compat/chat_template.jinja')]
        if 'EXL3' in model:cmd=cmd[:-2]
        if idnum=='7871' and key.endswith('head'):cmd+=['--drafter',os.environ['DRAFT']]
        if not cache:cmd+=['--prompt-cache-gib','0']
        file=root/f'{key}-{mode}-{n}.server.log'
        with open(file,'w') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            stop=threading.Event()
            meter=[avail()]
            watch=threading.Thread(target=guard,args=(proc,stop,meter),daemon=True)
            watch.start()
            try:
                deadline=time.monotonic()+300
                while time.monotonic()<deadline:
                    if proc.poll() is not None:break
                    try:
                        with urllib.request.urlopen(endpoint+'/health',timeout=2) as r:
                            if r.status==200:break
                    except OSError: pass
                    time.sleep(.5)
                else:raise RuntimeError("startup timed out")
                if proc.poll() is not None:
                    txt=file.read_text(errors='replace')
                    log('refused',n,txt[-500:])
                    if len(widths)==1 or not any(k in txt.lower() for k in ('fit','memory','budget','larger','available','capacity','parallel')):raise RuntimeError('Unexpected refusal')
                    continue
                if not any('1048576' in row and 'context' in row for row in file.read_text().splitlines()):raise RuntimeError('unconfirmed context')
                if avail()<10:
                    log('insufficient headroom for qualification',n,avail())
                    continue
                log('READY',key,n,'cache',cache,'available GiB',round(avail(),2))
                yield n
                return
            finally:
                if proc.poll() is None:proc.terminate()
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                stop.set()
                watch.join(timeout=2)
                log('STOP',key,n,proc.returncode,'minimum available GiB',round(meter[0],2))
    raise RuntimeError('no admitted width')
import hashlib,collections,re
cold='cold' in sys.argv
cases=[(17,16,0.8),(41,32,0.8),(79,24,0.6),(64,32,0)]
if idnum=='7813':cases.extend([(519,8,0.8),(519,8,0.8)])
if cold:cases=[(2048,16,0),(8192,16,0)]
for arm in ['base','head']:
    key=arm if cold else 'trace'+arm
    tag=os.environ['profile']+('-cold' if cold else '-probe')
    file=root/f'{key}-{tag}-1.server.log'
    out=root/f'{key}-{tag}.json'
    records=[]
    with serve(key,tag,[1],False):
        for size,count,temp in cases:
            for draft in ([True] if cold else [False,True]):
                if size>500 and not cold and not draft and any(x['size']==size for x in records): continue
                prompt=([8029,13053,20956,9197,198]*((size+4)//5))[:size] if size>500 else list(range(1000,1000+size))
                item=dict(name='ids',kind='completion',prompt=prompt)
                start=file.stat().st_size
                r=bench_concurrent.stream(endpoint,model,item,count,temp,1234,draft)
                time.sleep(.15)
                assert r['complete'] and r['tokens']==count and r['prompt_tokens']==size and r['cached_tokens']==0 and r['token_sha256'] and r['output_sha256'],str(r)[:220]
                rec={k:r[k] for k in ('tokens','prompt_tokens','token_sha256','output_sha256','cached_tokens','ttft_s')}
                lines=file.read_bytes()[start:].decode(errors='replace').splitlines()
                trace=[x for x in lines if x.startswith(('CHECK ','ACCEPT ','PAIR ','WRAP ','MTPPATH '))]
                packed=collections.Counter(x for x in lines if x.startswith('PACK '))
                rec.update(size=size,temperature=temp,draft=draft,seed=1234,trace=trace,packed=packed)
                records.append(rec)
                out.write_text(json.dumps(records,indent=1))
                log(arm,size,temp,draft,rec['token_sha256'][:12],len(trace),sum(packed.values()),round(rec['ttft_s'],2))
log("complete",tag)
