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
mode=sys.argv[1]
if mode=="fast":os.environ['TF_QWEN4_FAST_PROJ']='1'
else:os.environ.pop('TF_QWEN4_FAST_PROJ',None)
kind=sys.argv[2]
cases=[(1,4,0,False),(3,4,0,False),(5,4,0,False),(7,4,0,False),(8,4,0,False),(9,4,0,False),(15,4,0,False),(16,4,0,False),(17,4,0,False),(41,12,0,True),(63,8,0.8,True),(63,8,0.8,False)]
if kind=='cold':cases=[(2048,16,0,True)]
results={}
prefix='trace' if kind=='trace' else ''
for arm in (['base','head'] if mode=='default' else ['head','base']):
    key=prefix+arm
    rows=[]
    tag=mode+'-'+kind
    file=root/f'{key}-{tag}-1.server.log'
    with serve(key,tag,[1],False):
        for size,count,temp,draft in cases:
            item=dict(name='ids',kind='completion',prompt=list(range(1000,1000+size)))
            r=bench_concurrent.stream(endpoint,model,item,count,temp,1234,draft)
            assert r['complete'] and r['tokens']==count and r['prompt_tokens']==size and r['cached_tokens']==0 and r['token_sha256'] and r['output_sha256'],str(r)[:240]
            record={k:r[k] for k in ('tokens','prompt_tokens','token_sha256','output_sha256','cached_tokens','ttft_s')}
            record.update(temperature=temp,draft=draft,seed=1234)
            rows.append(record)
            log(key,size,count,temp,draft,r['token_sha256'][:12],round(r['ttft_s'],3))
    trace=[x for x in file.read_text().splitlines() if x.startswith('CHECK ')]
    extra=[x for x in file.read_text().splitlines() if x.startswith(('ACCEPT ','GDNSTATE ','GDNROUTE ','FRAME ','WRAP ','PAIR ','PACK ','MTPPATH '))]
    results[arm]=dict(trace=trace,requests=rows,extra=extra)
    (root/f'{key}-{tag}.json').write_text(json.dumps(results[arm],indent=1))
    if kind=='trace':
        groups=collections.Counter(x.split()[1] for x in trace)
        log(key,groups)
        assert set(groups)=={'recurrent','conv','ple','kv','logits'},groups
        assert all(re.fullmatch(r'CHECK \w+ \d+ \d+ [a-f0-9]{64}',x) for x in trace)
        assert all(any(x.startswith('CHECK '+k+' ') and int(x.split()[3])>0 for x in trace) for k in groups)
        assert rows[-1]['token_sha256']==rows[-2]['token_sha256']
    else:assert not trace
for a,b in zip(results['base']['requests'],results['head']['requests'],strict=True):
    assert all(a[k]==b[k] for k in a if k!='ttft_s')
if kind=='trace':
    for tag in ('ACCEPT ','GDNSTATE ','FRAME '):
        comp=[[x for x in results[a]['extra'] if x.startswith(tag)] for a in ('base','head')]
        assert comp[0]==comp[1],tag
        log(tag,len(comp[0]))
for a,b in zip(results['base']['trace'],results['head']['trace'],strict=True):
    assert a==b,(a,b)
log('PASS',mode,kind,len(cases),len(results['base']['trace']))
