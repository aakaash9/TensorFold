const std = @import("std");
const a = std.heap.page_allocator;
const budget = std.math.maxInt(u64);
const key: [32]u8 = @splat(27);
fn digest(b: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(b,&d,.{});
    return std.fmt.bytesToHex(d,.lower);
}
fn advance(s: anytype, n: usize, keep: ?usize, seed: u8) !void {
    const stride = s.layout.state_bytes;
    const bytes = try a.alloc(u8, stride);
    defer a.free(bytes);
    try s.begin(n);
    const l = s.layout.layers[1];
    for (0..n) |i| {
        const at = s.base_pos + i;
        @memset(bytes, seed + @as(u8,@intCast(i)));
        const v = try s.row(i,.{.offset=0,.bytes=stride});
        try s.backend.write(s.buffer,v.offset,bytes);
        inline for (.{l.key,l.value,l.index,l.pooled},0..) |part,j| {
            const z = if(j==3) s.layout.ratio else 1;
            if((at+1)%z==0) {
                const width=if (j==3) s.c.index_dim*2 else part.bytes/s.layout.capacity;
                @memset(bytes[0..width], seed+@as(u8,@intCast(at+j)));
                try s.backend.write(s.buffer,part.offset+at/z*width,bytes[0..width]);
            }
        }
    }
    try s.captured(0);
    try s.captured(1);
    const tokens = [_]u32{ seed,seed+1,seed+2,seed+3 };
    if(keep) |k| {
        try s.advanced(tokens[0..n]);
        try s.keep(k);
    } else try s.abort();
    try s.backend.drain();
}
fn check(comptime B:type,s:anytype,t:anytype,tag:[]const u8,byte:u8) !void {
    const Snap = @import("snapshot.zig").Snapshot(B);
    var x=try Snap.open(a,s,key,budget);
    defer x.close() catch unreachable;
    try x.capture(s,key);
    try t.reset();
    try advance(t,1,1,199);
    if (@hasDecl(@TypeOf(t.*),"committed") and t.committed()==t.layout.kv_bytes) return error.FlipDisabled;
    try x.restore(t,key);
    if(!std.mem.eql(u32,s.history(),t.history()))return error.History;
    var y=try Snap.open(a,t,key,budget);
    defer y.close() catch unreachable;
    try y.capture(t,key);
    const left=try a.alloc(u8,x.payload_bytes);
    defer a.free(left);
    const right=try a.alloc(u8,y.payload_bytes);
    defer a.free(right);
    try s.backend.read(x.buffer,0,left);
    try t.backend.read(y.buffer,0,right);
    if (!std.mem.eql(u8,left,right))return error.Restore;
    const cut=s.layout.state_bytes;
    for(left[0..cut]) |b| if (b!=byte) return error.Frame;
    std.debug.print("FRAME {s} {d} {d} {d} {s} {s} {s}\n",.{tag,s.pos,cut,left.len,digest(left[0..cut]),digest(left[cut..]),digest(left)});
}
pub fn run(comptime B:type,b:*B,orig:anytype) !void {
    const State=@import("state.zig").State(B);
    var c=orig.*;
    c.layers=2;
    c.kinds[0]=.linear_attention;
    c.kinds[1]=.indexed_attention;
    c.ple[0]=true;
    c.ple[1]=false;
    c.ple_count=1;
    c.index_ratio=2;
    var s=try State.open(a,b,&c,128,4,budget);
    defer s.close() catch unreachable;
    var t=try State.open(a,b,&c,128,4,budget);
    defer t.close() catch unreachable;
    try s.reset();
    try advance(&s,4,2,11);
    try check(B,&s,&t,"partial",12);
    b.fail_copy=true;
    if(s.begin(4)) |_| return error.NoFault else |err| if(err != error.DiagnosticCopy) return err;
    if(s.phase!=.poisoned or s.base_valid or b.fail_copy) return error.NoPoison;
    try s.reset();
    try advance(&s,4,2,11);
    try check(B,&s,&t,"failure_reset",12);
    try advance(&s,4,0,35);
    try check(B,&s,&t,"zero",12);
    try advance(&s,4,4,41);
    try check(B,&s,&t,"full",44);
    try advance(&s,3,3,51);
    try check(B,&s,&t,"wrap",53);
    try advance(&s,3,null,61);
    try check(B,&s,&t,"abort",53);
    try advance(&s,3,1,71);
    try check(B,&s,&t,"resume",71);
}
