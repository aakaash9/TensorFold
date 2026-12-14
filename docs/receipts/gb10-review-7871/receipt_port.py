import os, socket, sys
sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import perf_receipt
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1",8888))
perf_receipt._free_port = lambda: 8888
if os.getenv("DRAFT"):
    start=perf_receipt._start_server
    def launch(binary, model, port, extra_args):
        if os.path.realpath(binary)==os.path.realpath(sys.argv[sys.argv.index('--head-bin')+1]):
            extra_args=[*extra_args,'--drafter',os.environ['DRAFT']]
            print('Candidate server adds --drafter for DSpark-16 v3 Q3',flush=True)
        return start(binary,model,port,extra_args)
    perf_receipt._start_server=launch
raise SystemExit(perf_receipt.main())
