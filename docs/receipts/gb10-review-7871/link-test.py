"""Compare the exact linked archive C ABI against IDs from the pinned reference scheduler."""
from pathlib import Path
from subprocess import run
import os,sys,hashlib,tempfile
arm=Path(sys.argv[1]).resolve()
draft=Path(os.environ['DRAFT'])
src=arm/'zig/tests/cuda/dspark16'
kernels=arm/'zig/kernels/cuda/dspark16'
nvcc='/usr/local/cuda/bin/nvcc'
archive,=(arm/'.zig-cache').rglob('libtf_dspark16.a')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
print(arm.name,sha(archive),flush=True)
with tempfile.TemporaryDirectory(dir='.') as tmp:
    p=Path(tmp).resolve()
    (p/'abi_fixture.h').write_text((src/'fixture.h').read_text().replace('"ds16.cu"','"ds16.h"'))
    exe=p/'driver'
    run([nvcc,'-std=c++17','-O3','-arch=sm_121a','-I'+str(p),'-I'+str(kernels),'archive-driver.cu',archive,'--cudart','shared','-lcublas','-lcublasLt','-o',exe],check=True)
    print('ABI driver',sha(exe))
    abi=run([exe,draft],capture_output=True,text=True)
    if abi.returncode:raise RuntimeError(abi.stderr)
    assert 'PASS linked archive' in abi.stdout
    (p/'workspace.cpp').write_bytes((src/'workspace.cpp').read_bytes())
    runner=(src/'compare.py').read_text()
    orig='(root / "compare.cpp").read_text()'
    assert runner.count(orig)==1
    ref=(src/'compare.cpp').read_text()
    marker='          int errs=0;'
    assert ref.count(marker)==1
    ref=ref.replace(marker,'''          int golden[16]={};
          ck(cudaMemcpy(golden,r->tokens,(block-1)*sizeof(int),cudaMemcpyDeviceToHost));
          printf("IDS %d %d",pos,block);
          for(int i=0;i<block-1;++i) printf(" %d",golden[i]);
          puts("");
''' +marker)
    (p/'log-ids.cpp').write_text(ref)
    runner=runner.replace(orig,'Path('+repr(str(p/'log-ids.cpp'))+').read_text()')
    runner=runner.replace('Path(__file__).resolve().parent','Path('+repr(str(src))+')')
    (p/'log.py').write_text(runner)
    oracle=run([sys.executable,'-B',p/'log.py',Path('aldrise').resolve(),nvcc,draft],capture_output=True,text=True)
    if oracle.returncode:raise RuntimeError(oracle.stderr)
    assert 'PASS negative token control' in oracle.stdout and 'cases=72 tokens=480 mismatches=0' in oracle.stdout
    def ids(s):return [row for row in s.splitlines() if row.startswith('IDS ')]
    lhs,rhs=ids(abi.stdout),ids(oracle.stdout)
    assert len(lhs)==72 and sum(len(v.split())-3 for v in lhs)==480
    for key,records in [('abi',lhs),('ref',rhs)]:
        Path(arm.name+'-'+key+'.ids').write_text('\n'.join(records)+'\n')
    print('\n'.join(v for v in abi.stdout.splitlines() if v.startswith('FORK ')))
    assert lhs==rhs
    print('PASS linked archive vs extracted reference 72 blocks 480 IDs')
