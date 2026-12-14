import json,sys,collections
from pathlib import Path
def view(r):
    results={}
    pending={}
    partial=0
    clean=0
    discarded=0
    rollback=0
    target=False
    last_target=max(i for i,line in enumerate(r['trace']) if line.startswith('ACCEPT ') and not line.endswith(' 0'))
    for line_index,row in enumerate(r['trace']):
        parts=row.split()
        if parts[0]=='ACCEPT':
            _,pos,rows,take,frame=map(int,['0']+parts[1:])
            target=bool(frame)
            if not target: continue
            if take<rows:
                partial+=int(take>0)
                rollback+=1
            for idx,val in pending.items():
                if (idx<=pos+take or line_index==last_target) and idx<r["size"]+r["tokens"]:
                    results['logits',idx]=val
                else: discarded+=1
            pending.clear()
            clean+=1
        if parts[0]!='CHECK': continue
        _,k,at,sz,h=parts
        idx=int(at)
        if k=='logits': pending[idx]=(sz,h)
        elif target:
            assert results.get((k,idx),(sz,h))==(sz,h),'rollback changed committed state'
            results[k,idx]=(sz,h)
    return results,(partial,rollback,discarded,clean)
def compare(p):
    a,b=[json.loads(Path('trace'+key+'-'+p+'-probe.json').read_text()) for key in ['base','head']]
    assert len(a)==len(b) and len(a)>=8
    refs={}
    totals=collections.Counter()
    errors=[]
    for i,(x,y) in enumerate(zip(a,b)):
        k=x['size'],x['temperature']
        if not x['draft']:refs[k]=x
        for tag,z in [('main',x),('pr',y)]:
            for col in ('size','temperature','seed','output_sha256','token_sha256','tokens','prompt_tokens','cached_tokens'):
                assert z[col]==refs[k][col],(tag,k,col)
            va,_=view(refs[k])
            vz,stats=view(z)
            if z is refs[k]:continue
            assert sum(j[0]=='logits' for j in va)==x['tokens']
            assert sum(j[0]=='logits' for j in vz)==x['tokens']
            missed=[j for j in vz if j not in va]
            bad=[j for j in vz if j in va and va[j]!=vz[j]]
            if not z['draft'] and set(va)!=set(vz):errors.append((k,'serial keys',len(va),len(vz)))
            matched=[j for j in vz if j in va and va[j]==vz[j]]
            if missed or bad:errors.append((k,tag,z['draft'],len(missed),len(bad),missed[:2],bad[:3]))
            print(k,tag,z['draft'],stats,len(va),len(vz),len(matched),len(bad),len(missed))
            if tag=='pr':
                totals.update(j[0] for j in matched)
                totals.update(dict(zip(['partial','rollback','discarded','keep'],stats)))
    print(dict(totals))
    if errors: print(errors[:10]);raise AssertionError("diagnostic differences")
    assert totals['partial'] and totals['logits'] and totals['kv'] and totals['ple']
if __name__=='__main__': compare(sys.argv[1])
