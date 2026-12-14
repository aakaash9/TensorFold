import os, socket, sys
sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
import perf_receipt
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1",8888))
perf_receipt._free_port = lambda: 8888
raise SystemExit(perf_receipt.main())
