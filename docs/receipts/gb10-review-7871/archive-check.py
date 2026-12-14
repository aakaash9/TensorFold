"""Verify archived results with an ordinary Python 3.10+ interpreter."""
from pathlib import Path
import json,hashlib
if not __debug__: raise SystemExit('run without -O')
d=Path(__file__).resolve().parent
def text(p):return (d/p).read_text()
def sha(p):return hashlib.sha256((d/p).read_bytes()).hexdigest()
meta=json.loads(text('test.json'))
sources=json.loads(text('archive-sources.json'))
assert len(text('source.sha256').splitlines())==10
assert len(text('drafter.sha').splitlines())==5
for a,data in sources.items():
    assert not data['errors'] and not data['extras'] and data['entries']>20000
    assert data['commit']==meta['head' if a=='parent' else 'local_merge']
    assert sha('source.sha256')+'  zig/kernels/cuda/dspark16/source.sha256' in text(a+'-src.sha')
    assert all(row.split()[1]+': OK' in text(a+'-inputs.txt') for row in text('source.sha256').splitlines())
    lines=text(a+'-contract.log')
    assert '3/3 kernels, 6/6 controls, 30 launch records, 1/1 limit control' in lines
    assert '150 shapes bit-equal' in lines and '2/2 tests passed' in lines
    ref=text(a+'-oracle.log')
    assert 'cases=72 tokens=480 mismatches=0' in ref and 'PASS negative token control' in ref
    assert 'explicit=56305280' in ref and 'PASS DSpark-16 independent lane workspace' in ref
    link=text(a+'-link.log')
    archive,=[r.split()[0] for r in text(a+'-archive.sha').splitlines() if r.endswith('/libtf_dspark16.a')]
    assert link.startswith(a+' '+archive) and 'PASS linked archive' in link
    assert link.count('FORK ')==4
    lhs=text(a+'-abi.ids')
    assert lhs==text(a+'-ref.ids')
    cases=[r.split()[1:] for r in lhs.splitlines()]
    assert [(int(r[0]),int(r[1])) for r in cases]==[(p,b) for p in (0,1,8,24,41,65,90,218,986,1754,2522,2523) for b in (2,3,5,8,12,16)]
    assert sum(len(r)-2 for r in cases)==480 and all(len(r)-2==int(r[1])-1 for r in cases)
    print(a,archive,'PASS ABI, contracts, independent lanes, 480 proposal IDs')
