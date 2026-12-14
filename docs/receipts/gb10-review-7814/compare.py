"""Check GB10 raw comparisons locally. Run with Python 3.10+ and assertions on."""
import collections, json, hashlib, re, sys
from pathlib import Path
if not __debug__: raise SystemExit("Do not run with -O")
d=Path(__file__).resolve().parent
def txt(name): return (d/name).read_text().strip()
def obj(name): return json.loads(txt(name))
def label(r): return tuple(r[k] for k in ['case','sampled','serial'])
def sig(r): return tuple(r[k] for k in ('prompt_tokens','completion_tokens','token_sha256','text_sha256'))
def eq(values):
    assert all(all(v) for v in values) and len(set(values))==1
n=txt('which')
src=obj('source.json')
assert n in ('7814','7816')
for k in ['base','head']:
    r=src[k]
    assert r['entries']>20000 and not r['errors'] and not r['extras']
    assert r['commit']==txt(('base' if k=='base' else n)+'.id')
assert (d/'kernels.ok').exists()
summary=txt('contract.log').splitlines()[-1]
assert '0 fail' in summary and '0 missed' in summary and '0 limit problems' in summary,summary
print(n,summary)
probe=txt('probe.log')
assert ('exact 256 cases, output guards intact' in probe if n=='7816' else 'id_diffs=0 weight_diffs=0 invalid_ids=0 signed_zero_and_NaN_ties=pass' in probe)
print(probe.splitlines()[-1])
for kernel in ('qwen4_hc','qwen4_projection'):
    ids=dict(line.split()[1:] for line in txt('confirmation.txt').splitlines() if line.startswith(kernel+' '))
    assert ids['base']==ids['tracebase']
    assert ids['head']==ids['tracehead']==ids['contract']
if n=='7814':
    assert 'SUMMARY 0 kernels' not in summary
    expected={}
    for arm in ('base','head'):
        suite=obj(arm+'-concurrent.json')
        assert len(suite['cells'])==2
        for c in suite['cells']:
            assert c['streams']==3 and c['failed']==0 and c['alone']['equal']==6 and c['serial']['equal']==3 and c['timing_valid']
            assert all(r['overlapped'] for r in c['reps'])
            hs=[(r['token_sha256'],r['output_sha256'],r['tokens'],r['prompt_tokens']) for rep in c['reps'] for r in rep['evidence']]
            assert len(hs)==6 and all(all(z) for z in hs)
            assert hs==expected.setdefault(c['temperature'],hs)
    assert set(expected)=={0,1}
    print('Three lanes, 12 requests per arm matched solo, serial and main')
else:
    for tag in ('downinj_bf16','downinj_f16','upmix_bf16','upmix_f16'):
        assert any(line.startswith('PASS shapes') and tag in line for line in txt('contract.log').splitlines())

events=txt('events.txt')
modes=['default','fast'] if n=='7816' else ['default']
profile='ultra' if n=='7816' else 'balanced'
for mode in modes:
    for phase in ['trace','cold','perf']:
        assert (d/f'{phase}-{mode}.ok').exists(),(mode,phase)
    print(mode)
    traces=[obj(f'trace{arm}-{mode}-trace.json') for arm in ('base','head')]
    lines=traces[0]['trace']
    assert lines and lines==traces[1]['trace']
    groups=collections.Counter()
    lengths=collections.Counter()
    for line in lines:
        marker,tag,pos,size,h=line.split()
        assert marker=='CHECK' and re.fullmatch('[0-9a-f]{64}',h) and int(size)>0
        groups[tag]+=1
        lengths[tag]+=int(size)
    assert set(groups)==({'logits','ids','weights','router'} if n=='7814' else {'logits','kv','ple','conv','recurrent'})
    if n=='7814':
        assert groups['ids']==groups['weights']==groups['router']
        assert lengths['ids']==2*lengths['weights'] and lengths['ids']*16==lengths['router']
    else:
        assert groups['conv']==groups['recurrent']==groups['ple']>0
        # MTP keeps KV only. Check that every target commit also recorded its KV prefix.
        assert groups['kv']>=groups['conv']
        seq=[x.split()[1] for x in lines]
        for i,x in enumerate(lines):
            if seq[i]=='conv':
                assert seq[i:i+4]==['conv','recurrent','ple','kv']
                assert len({z.split()[2] for z in lines[i:i+4]})==1
        print('Target commits',groups['conv'],'drafter KV-only commits',groups['kv']-groups['conv'])
    print('Matching byte digests',dict(groups),'bytes',dict(lengths))
    print('Logit rows',sum(int(l.split()[2]) for l in lines if l.startswith('CHECK logits ')))
    for a,b in zip(traces[0]['requests'],traces[1]['requests'],strict=True):
        assert a['token_sha256'] and a['output_sha256'] and a['cached_tokens']==0
        assert all(a[k]==b[k] for k in a if k!='ttft_s')
    assert len(traces[0]['requests'])==12
    for w in (1,2):
        checks=[]
        for arm in ('base','head'):
            assert (d/f'panel-{mode}-{w}-{arm}.ok').exists()
            panel=obj(f'panel-{mode}/{profile}-{arm}-{w}.json')
            rows=panel['rows']
            assert len(rows)==(7 if w==1 else 8)
            assert panel['memory']['samples'] and panel['memory']['min_available_GiB']>6
            if w==2:assert f'panel-{mode}-2-{arm}.out disconnect:' in events
            else:
                warm=next(r for r in rows if r['case']=='warm')
                assert warm['cached_tokens']>0 and any(r['sampled'] for r in rows)
                assert any((r['speculative'] or {}).get('accepted',0)>0 for r in rows)
                print(arm,'warm reuse',warm['cached_tokens'])
            refs={r['case']:sig(r) for r in rows if r['serial']}
            for r in rows:
                eq([sig(r),refs['code' if r['case']=='warm' else r['case']]])
            checks.append(sorted((label(r),sig(r)) for r in rows))
        assert checks[0]==checks[1]
        print('Lanes',w,'matched',len(checks[0]))
    cold=[obj(f'{arm}-{mode}-cold.json')['requests'][0] for arm in ('base','head')]
    eq([(r['tokens'],r['prompt_tokens'],r['output_sha256'],r['token_sha256']) for r in cold])
    assert all(r['prompt_tokens']==2048 and r['cached_tokens']==0 for r in cold)
    print('Cold 2048 TTFT',[round(r['ttft_s'],3) for r in cold])
    perf=obj(f'{mode}-receipt.json')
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
    print('ABBA',perf['summary'])
if n=='7816':
    for arm in ('base','head'):
        a,b=[obj(f'trace{arm}-{mode}-trace.json') for mode in modes]
        assert a['trace']==b['trace']
        for w in (1,2):
            one,two=[obj(f'panel-{mode}/{profile}-{arm}-{w}.json')['rows'] for mode in modes]
            assert sorted((label(r),sig(r)) for r in one)==sorted((label(r),sig(r)) for r in two)
    print('Default and fast state, logits and panel output hashes matched on both revisions.')
print('PASS exactness')
