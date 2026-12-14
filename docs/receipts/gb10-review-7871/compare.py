"""Recheck the saved comparisons offline with Python 3.10 or later."""
from pathlib import Path
import collections,json,sys,re,hashlib,os
if not __debug__: raise SystemExit('run without -O')
d=Path(__file__).resolve().parent
os.chdir(d)
def txt(n):return (d/n).read_text().strip()
def obj(n):return json.loads(txt(n))
def eq(xs):
    assert len(xs)>=2 and all(all(x) for x in xs) and len(set(xs))==1,xs[:2]
def sig(r):return tuple(r[k] for k in ('prompt_tokens','completion_tokens','token_sha256','text_sha256'))
def token(r):return tuple(r[k] for k in ('prompt_tokens','tokens','token_sha256','output_sha256'))
meta=obj('test.json')
n=str(meta['pr'])
src=obj('source.json')
for arm,sha in [('base',meta['base']),('head',meta['local_merge'])]:
    rec=src[arm]
    assert rec['commit']==sha and not rec['errors'] and not rec['extras'] and rec['entries']>=20000
for kernel in ('qwen4_hc','qwen4_projection'):
    images=dict(line.split()[1:] for line in txt('confirmation.txt').splitlines() if line.startswith(kernel+' '))
    for arm in ('base','head'):assert images[arm]==images['trace'+arm]
    if n=='7818':assert images['head']==images['contract']
def receipt(file):
    perf=obj(file)
    for arm in ('base','head'):
        assert perf['git'][arm+'_sha']==src[arm]['commit']
        assert perf['environment'][arm+'_binary_sha256']==txt(arm+'.sha').split()[0]
    assert perf['order']==['base','head','head','base']
    assert perf['control']['diverged'] and perf['draft_check']['equal']
    matched=0
    for k,r in perf['prompts'].items():
        if r.get('token_equal') is None:
            assert all('skipped' in r[arm] for arm in ('base','head'))
            continue
        eq([(r[arm]['token_sha256'],r[arm]['output_sha256']) for arm in ('base','head')])
        matched+=1
    assert matched==4
    rates=[[r['agg_tok_s'] for r in perf['rounds'] if r['arm']==arm] for arm in ('base','head')]
    a,b=rates
    assert len(a)==len(b)==2
    assert abs((sum(b)/sum(a)-1)*100-perf['summary']['gain_pct'])<0.001
    assert abs((max(a)/min(a)-1)*100-perf['summary']['base_noise_pct'])<0.001
    print(file,perf['summary'])
def panels(p,arms,width):
    events=txt('events.txt')
    for w in range(1,width+1):
        checks=[]
        for a in arms:
            label=f'{p}-{a}-{w}'
            record=obj(f'panel/{label}.json')
            rows=record['rows']
            assert len(rows)==(7 if w==1 else 8)
            assert 'PASS '+label in events and record['memory']['samples'] and record['free']>6
            if w==1:
                assert any(r['case']=='warm' and r['cached_tokens']>0 for r in rows) and any(r['sampled'] for r in rows)
                if a=='lanes' or (a=='head' and n=='7813'):assert any((r['speculative'] or {}).get('accepted',0)>0 for r in rows)
            else:assert events.count('disconnect:')>=len(arms)
            refs={r['case']:sig(r) for r in rows if r['serial']}
            for r in rows:eq([sig(r),refs['code' if r['case']=='warm' else r['case']]])
            checks.append(sorted((r['case'],r['sampled'],r['serial'],sig(r)) for r in rows))
        assert all(c==checks[0] for c in checks)
        print(p,w,'lanes',len(checks[0]),'matched per arm')
if n in ('7815','7818'):
    panels(meta['profile'],['base','head'],2)
    a,b=[obj(f'trace{k}-default-trace.json') for k in ['base','head']]
    assert a['trace']==b['trace'] and len(a['requests'])==12
    assert all(re.fullmatch(r'CHECK \w+ \d+ \d+ [a-f0-9]{64}',x) for x in a['trace'])
    groups=collections.Counter(x.split()[1] for x in a['trace'])
    assert groups['conv']==groups['recurrent']==groups['ple']>0 and groups['kv']>=groups['conv'] and groups['logits']>0
    print('Matched hashes',dict(groups))
    for l,r in zip(a['requests'],b['requests'],strict=True):eq([token(l),token(r)])
    def lines(r,p):return [x for x in r['extra'] if x.startswith(p+' ')]
    for tag in ['FRAME','GDNSTATE','ACCEPT']:assert lines(a,tag)==lines(b,tag)
    partial=[x for x in lines(b,'ACCEPT') if int(x.split()[4]) and 0<int(x.split()[3])<int(x.split()[2])]
    print('Partial target commits',len(partial))
    assert partial
    if n=='7815':
        frames={x.split()[1]:x.split()[2:] for x in lines(b,'FRAME')}
        assert frames.keys()==set('partial failure_reset zero full wrap abort resume'.split())
        assert frames['partial']==frames['failure_reset']==frames['zero'] and frames['wrap']==frames['abort']
        assert len(set(x[-1] for x in frames.values()))==4
        print('Frame, KV and snapshot payloads matched across all 7 checkpoints')
    else:
        count=len(lines(b,'GDNSTATE'))
        routes=collections.Counter(lines(b,'GDNROUTE'))
        assert count and routes['GDNROUTE kernel']>0
        print('GDN frame pairs',count,'launch counts',dict(routes))
        summary=txt('gdn.contract.log').splitlines()[-1]
        assert '0 fail' in summary and '0 missed' in summary and '0 limit problems' in summary and 'SUMMARY 0 kernels' not in summary
        print(summary)
    x,y=[obj(f'{k}-default-cold.json')['requests'][0] for k in ('base','head')]
    eq([token(x),token(y)])
    assert x['prompt_tokens']==2048 and x['cached_tokens']==y['cached_tokens']==0
    print('Cold 2K',x['ttft_s'],y['ttft_s'])
else:
    import evaltargets
    for p in meta['profiles']:
        panels(p,['base','stock','lanes'] if n=='7871' else ['base','head'],1 if n=='7871' and p!='balanced' else 2)
        evaltargets.compare(p)
files=sorted(d.glob('*-receipt.json'))
assert len(files)=={'7813':1,'7815':2,'7818':4,'7871':4}[n]
for f in files:receipt(f.name)

if n=='7813':
    records=obj('tracehead-exl3-probe.json')
    counts=collections.Counter()
    extra=[v for r in records for v in r['trace']]
    pairs=[v for v in extra if v.startswith('PAIR ')]
    assert len(pairs)==32 and all(len(v.split()[3])==64 for v in pairs)
    for r in records:
        for pack,count in r['packed'].items():
            _,bits,rows,col,width,y=pack.split()
            assert int(rows)>1 and int(col)+int(y)<=int(width)
            counts[int(bits)]+=count
    assert counts[12] and counts[14] and counts[0]
    for r,mode in zip(records[-2:],[1,0]):
        assert r['size']==519
        assert [k for k in r['trace'] if k.startswith('MTPPATH ')]==[f'MTPPATH {at} {n} {mode}' for at,n in [(0,128),(128,128),(256,128),(384,128),(512,6)]]
        wraps=[v for v in r['trace'] if v.startswith('WRAP ')]
        assert len(wraps)==3 and all(int(v.split()[1])+int(v.split()[2])>int(v.split()[3]) for v in wraps)
    seq=lambda r:[t for t in r['trace'] if t.startswith(('CHECK ','ACCEPT '))]
    assert seq(records[-1])==seq(records[-2])
    print('32 joint FP16 projection checks and six wraps passed, pitched checks by half-bit width',dict(counts))
    cold=[obj(f'{k}-exl3-cold.json') for k in ('base','head')]
    for x,y in zip(*cold,strict=True):
        eq([token(x),token(y)])
        assert x['cached_tokens']==y['cached_tokens']==0
        print('Cold',x['size'],x['ttft_s'],y['ttft_s'])
    assert [x['size'] for x in cold[0]]==[2048,8192]

    assert len(cold[0])==2
    if (d/'memory').exists():
        for a in ('base','head'):
            for w in (1,2):
                name='exl3-'+a+'-'+str(w)
                q=obj('memory/'+name+'.json')
                assert 'PASS '+name in txt('memory/events.txt')
                assert q['memory']['samples'] and q['free']>6
                assert sorted(sig(r) for r in q['rows'])==sorted(sig(r) for r in obj('panel/'+name+'.json')['rows'])
if n=='7871':
    import runpy
    runpy.run_path(str(d/'archive-check.py'))
print('PASS equality')

expected={'balanced':'TFQ-Balanced@71e11fe3','balanced-repeat':'TFQ-Balanced@71e11fe3','exl3':'EXL3-5.05bpw@b1c8344a','ultra':'TFQ-Ultra@4671d4bc'}
for name,tag in expected.items():
    env=obj(name+'-receipt.json')['environment']
    assert tag in env['checkpoint_id'] and env['draft'] and env['chip']=='gb10'
assert len({obj(name+'-receipt.json')['receipt_sha256'] for name in expected})==4
assert txt('head.sha').split()[0] in txt('rebuild.txt')
assert txt('head-first.sha').split()[0] in txt('rebuild.txt')
for row in txt('rebuild.txt').splitlines():
    if row.startswith(('.text ','.nv_fatbin ')): assert row.split()[1]==row.split()[2]
for rec,delta in [('prior-first',57470976),('prior-compare',57344000),('head-oracle',57344000)]:
    assert 'additional lane explicit=56305280 bytes, observed free-memory delta='+str(delta)+' bytes' in txt(rec+'.log')
print('PASS target identities, section digests and memory reconciliation')
