from pathlib import Path
import json,hashlib
if not __debug__: raise SystemExit("Assertions must be enabled")
p=Path(__file__).resolve().parent
a,b=[json.loads((p/('cancel'+f+'.json')).read_text()) for f in ('base','head')]
def entries(r,kind):
    return [v for v in r['trace'] if v.startswith(kind)]
for rows in [a,b]:
    assert len(rows)==4
    assert rows[1]['disconnected'] and rows[2]['cached']>0 and not rows[3]['cached']
    assert rows[0]['output_sha256']==rows[2]['output_sha256']==rows[3]['output_sha256']
    assert entries(rows[2],'SNAP restore ')
    for row in rows:
        assert entries(row,'CHECK logits ')
    def history(row):
        return {(v.split()[1],int(v.split()[2])):v.split()[3:] for v in entries(row,'CHECK ')}
    ref=history(rows[3])
    for i,r in enumerate(rows):
        if i==1:continue
        z=history(r)
        assert all(ref[k]==v for k,v in z.items() if k in ref)
for i in [0,2,3]:
    assert a[i]['trace']==b[i]['trace'] and a[i]['output_sha256']==b[i]['output_sha256']
    print('stage',i,'matched',len(a[i]['trace']),'entries, reused tokens',a[i]['cached'])
for key in ['SNAP restore ','CHECK logits ','CHECK kv ']:
    lhs,rhs=[entries(x[1],key) for x in [a,b]]
    m=min(len(lhs),len(rhs))
    assert m>0 and lhs[:m]==rhs[:m]
    print('interrupted',key,'matched common prefix',m,'of',len(lhs),len(rhs))
assert a==b and sum(len(r["trace"]) for r in a)==445
