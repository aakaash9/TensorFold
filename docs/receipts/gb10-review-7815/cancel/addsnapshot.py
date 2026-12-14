from pathlib import Path
import sys
p=Path(sys.argv[1])
assert p.name in ('cancelbase','cancelhead') and not (p/'.git').exists()
f=p/'zig/src/families/qwen4/snapshot.zig'
s=f.read_text()
m='            if (cursor != s.payload_bytes) return error.Qwen4SnapshotLayout;'
assert s.count(m)==1
s=s.replace(m,m+r'''
            if (comptime @hasField(B,"stream")) if (state.layout.count>2) {
                const mem=std.heap.page_allocator;
                const bytes=try mem.alloc(u8,s.payload_bytes);
                defer mem.free(bytes);
                try s.backend.read(s.buffer,0,bytes);
                var dg:[32]u8=undefined;
                std.crypto.hash.sha2.Sha256.hash(bytes,&dg,.{});
                std.debug.print("SNAP {s} {d} {d} {s}\n", .{if(save) "save" else "restore",s.at,s.payload_bytes,std.fmt.bytesToHex(dg,.lower)});
            };''')
m='            cursor.* += n;'
assert s.count(m)==1
s=s.replace(m,r'''            if (comptime @hasField(B,"stream")) if (state.layout.count>2) {
                const mem=std.heap.page_allocator;
                const x=try mem.alloc(u8,n);
                defer mem.free(x);
                const y=try mem.alloc(u8,n);
                defer mem.free(y);
                try s.backend.read(s.buffer,cursor.*,x);
                try state.backend.read(state.buffer,offset,y);
                if(!std.mem.eql(u8,x,y))return error.SnapshotCopyMismatch;
            };
'''+m)
f.write_text(s)
