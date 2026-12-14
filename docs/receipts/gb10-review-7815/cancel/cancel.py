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
prompt='Write a Python module that implements an LRU cache with a doubly linked list and a dictionary. Include type hints, docstrings and a few unit tests. Reply with the code only.'
def fetch(salt,length,cut=False):
    body=dict(model=model,messages=[dict(role='user',content=prompt)],temperature=0,seed=1234,max_tokens=length,ignore_eos=True,stream=True,stream_options={'include_usage':True},cache_salt=salt,chat_template_kwargs={'enable_thinking':False},draft=False)
    req=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    parts=[]
    with urllib.request.urlopen(req,timeout=120) as f:
        for l in f:
            if not l.startswith(b'data: ') or l[6:].strip()==b'[DONE]':continue
            c=json.loads(l[6:])
            for v in c.get('choices',[]):
                z=v.get('delta') or {}
                if z.get('content'):parts.append(z['content'])
            if cut and parts:break
            if c.get('usage'):usage=c['usage']
    assert parts
    if cut:return dict(disconnected=True)
    assert usage['completion_tokens']==length
    return dict(output_sha256=hashlib.sha256(''.join(parts).encode()).hexdigest(),cached=usage.get('prompt_tokens_details',{}).get('cached_tokens',0))
for k in ('cancelbase','cancelhead'):
    file=root/f'{k}-cancel-1.server.log'
    out=[]
    with serve(k,'cancel',[1],True):
        for salt,size,cut in [('w',16,False),('w',512,True),('w',16,False),('cold',16,False)]:
            start=file.stat().st_size
            r=fetch(salt,size,cut)
            time.sleep(3)
            end=file.stat().st_size
            time.sleep(.75)
            assert file.stat().st_size==end, "server trace still active"
            lines=file.read_bytes()[start:].decode(errors='replace').splitlines()
            trace=[l for l in lines if l.startswith(('SNAP ','ACCEPT ','CHECK '))]
            log(k,salt,r,len(trace),[l[:24] for l in trace if l.startswith('SNAP ')][:6])
            r['trace']=trace
            out.append(r)
            (root/f'{k}.json').write_text(json.dumps(out,indent=1))
    assert out[1]['disconnected'] and out[2]['cached']>0 and out[-1]['cached']==0
    assert out[0]['output_sha256']==out[2]['output_sha256']==out[3]['output_sha256']
    assert any(l.startswith('SNAP restore') for l in out[2]['trace'])
