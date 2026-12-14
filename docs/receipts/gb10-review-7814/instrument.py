"""Read-only diagnostic hooks added only to the two separate probe builds."""
import sys
from pathlib import Path
p=Path(sys.argv[1])
assert p.name in ('tracebase','tracehead') and not (p/'.git').exists()
root=p/'zig/src/families/qwen4'
def insert(f,at,before):
    path=root/f
    text=path.read_text()
    assert text.count(at)==1,(f,at)
    path.write_text(text.replace(at,before+at))
insert('engine.zig','            try after.encode(&e.gpu, logits, items);',r'''            if (comptime G.kind == .cuda) if (head_rows.count != 0) {
                try @import("cuda_experts.zig").sampleBytes(e.backend.stream, "logits", try logits.buffer.at(logits.offset), head_rows.count * e.c.vocab * 2, head_rows.count);
            };
''')
insert('cuda_experts.zig','pub fn dispatchMix(',r'''pub fn sampleBytes(stream: anytype, name: []const u8, addr: u64, size: usize, rows: usize) !void {
    try stream.synchronize();
    const bytes = try std.heap.page_allocator.alloc(u8, size);
    defer std.heap.page_allocator.free(bytes);
    try stream.d.check(stream.d.api.cuMemcpyDtoH_v2(bytes.ptr, addr, size), "trace");
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    std.debug.print("CHECK {s} {d} {d} {s}\n", .{name, rows, size, std.fmt.bytesToHex(digest, .lower)});
}

''')
if Path('which').read_text().strip()=='7814':
    insert('cuda_experts.zig','}\n\npub fn sampleBytes(',r'''    try sampleBytes(stream,"router",scores.addr,rows * 256 * 2,rows);
    try sampleBytes(stream,"ids",ids.addr,rows * 8 * 4,rows);
    try sampleBytes(stream,"weights",weights.addr,rows * 8 * 2,rows);
''')
else:
    insert('state.zig','            s.pos = s.base_pos + count;',r'''            if (comptime @hasField(B, "stream")) {
                const pos = s.base_pos + count;
                const bytes = try std.heap.page_allocator.alloc(u8, @max(4 * 1024 * 1024, s.layout.state_bytes));
                defer std.heap.page_allocator.free(bytes);
                if (s.layout.state_bytes != 0) try s.backend.read(s.buffer, s.layout.kv_bytes, bytes[0..s.layout.state_bytes]);
                const SHA = std.crypto.hash.sha2.Sha256;
                var d: [32]u8 = undefined;
                inline for (.{"conv","recurrent","ple"}) |tag| {
                    var hash = SHA.init(.{});
                    var n: usize = 0;
                    for (s.layout.layers[0..s.layout.count]) |layer| {
                        const r = @field(layer,tag);
                        hash.update(bytes[r.offset..][0..r.bytes]);
                        n += r.bytes;
                    }
                    hash.final(&d);
                    if (n != 0) std.debug.print("CHECK {s} {d} {d} {s}\n", .{tag,pos,n,std.fmt.bytesToHex(d,.lower)});
                }
                var kv_hash = SHA.init(.{});
                var n: usize = 0;
                for (s.layout.layers[0..s.layout.count]) |layer| {
                    if (layer.key.bytes == 0) continue;
                    inline for (.{"key","value","index","pooled"}) |tag| {
                        const r = @field(layer,tag);
                        const size = if (comptime std.mem.eql(u8,tag,"pooled")) pos / s.layout.ratio * s.c.index_dim * 2 else r.bytes / s.layout.capacity * pos;
                        if (size > r.bytes or size > bytes.len) return error.DiagnosticRange;
                        if (size != 0) {
                            try s.backend.read(s.buffer,r.offset,bytes[0..size]);
                            kv_hash.update(bytes[0..size]);
                            n += size;
                        }
                    }
                }
                kv_hash.final(&d);
                std.debug.print("CHECK kv {d} {d} {s}\n", .{pos,n,std.fmt.bytesToHex(d,.lower)});
            }
''')
