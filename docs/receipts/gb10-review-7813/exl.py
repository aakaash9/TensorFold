insert("cuda_gpu.zig",'            try b.driver.check(b.driver.api.cuMemcpy2DAsync_v2(&copy, b.stream.handle), "qwen4 projection pack");', '')
insert("cuda_gpu.zig",'        }\n        /// Group two compatible EXL3 projections.',r'''            const alloc = std.heap.page_allocator;
            const src = try alloc.alloc(u8,try y.bytes());
            defer alloc.free(src);
            const dst = try alloc.alloc(u8,try out.bytes());
            defer alloc.free(dst);
            try b.read(y.buffer,y.offset,src);
            try b.read(out.buffer,out.offset,dst);
            for (0..y.rows) |j| {
                const start=2*(out.width*j+col);
                if (!std.mem.eql(u8,src[j*2*y.width..][0..2*y.width], dst[start..][0..2*y.width])) return error.BadPitch;
            }
''')
insert("gpu_ops.zig","                    try o.gpu.copyPacked(out, col, y);",r'''                    std.debug.print("PACK {d} {d} {d} {d} {d}\n", .{ m.exl3_halves,x.rows,col,width,y.width });
''')
insert("mtp_drafter.zig","            const sums = try sc.take(n, c.wide() / 256, .f32);",r'''            if (comptime G.kind == .cuda) switch (src) {
                .ring => |r| {
                    const from = try d.e.featureRow(r.slot,r.start);
                    if (from+n>d.e.featureRows()) {
                        const lhs=try d.a.alloc(u8,n*width);
                        defer d.a.free(lhs);
                        const rhs=try d.a.alloc(u8,width);
                        defer d.a.free(rhs);
                        try d.e.backend.read(hidden.buffer,hidden.offset,lhs);
                        for(0..n) |j| {
                            const idx=try d.e.featureRow(r.slot,r.start+j);
                            try d.e.backend.read(r.slot.rows.?,idx*width,rhs);
                            if(!std.mem.eql(u8,lhs[j*width..][0..width],rhs))return error.BadRing;
                        }
                        std.debug.print("WRAP {d} {d} {d} {d}\n",.{from,n,d.e.featureRows(),n*width});
                    }
                },
                else=>{},
            };
''')
insert("mtp_drafter.zig",'        fn pass(d: *Self, lane: *Lane, src: Source, tokens: []const u32, start: usize, finish: bool) !void {',r'''        var trace_prompt:bool=false;
        var seen:usize=0;
        fn emit(_: *anyopaque, _: []const u8, _: B.Buffer, _: usize, _: usize, _: usize, _: @import("node_trace.zig").Kind, _: usize) anyerror!void {}
''')
insert("mtp_drafter.zig",'            if (@hasDecl(G, "cacheIndexed") and !finish and d.e.trace == null) {',r'''            const saved=d.e.trace;
            defer d.e.trace=saved;
            if (!finish) {
                if (start==0) trace_prompt=!trace_prompt;
                if (trace_prompt) d.e.trace=.{.ctx=d,.emit=emit};
                std.debug.print("MTPPATH {d} {d} {d}\n",.{start,n,@as(u8,@intFromBool(d.e.trace!=null))});
            }
''')
insert("mtp_drafter.zig","                out.* = try o.project(w.down, try o.swiglu(try o.project(w.gate, last), try o.project(w.up, last)));",r'''                if (comptime G.kind==.cuda) if (seen<32 and w.gate.params.format==.f16) {
                    const b=d.e.backend;
                    const stride=w.gate.weight.len;
                    if(w.up.params.format!=.f16 or w.up.weight.len!=stride)return error.ExpertType;
                    var fused=w.gate;
                    fused.params.n*=2;
                    fused.weight=try b.allocate(2*stride);
                    defer b.release(fused.weight);
                    try b.copy(fused.weight,0,w.gate.weight,0,stride);
                    try b.copy(fused.weight,stride,w.up.weight,0,stride);
                    const saved_mark=d.arena().used;
                    const left=try o.project(w.gate,last);
                    const right=try o.project(w.up,last);
                    const both=try o.project(fused,last);
                    const size=try both.bytes();
                    const ref=try d.a.alloc(u8,size);
                    defer d.a.free(ref);
                    const got=try d.a.alloc(u8,size);
                    defer d.a.free(got);
                    try b.read(left.buffer,left.offset,ref[0..size/2]);
                    try b.read(right.buffer,right.offset,ref[size/2..]);
                    try b.read(both.buffer,both.offset,got);
                    if(!std.mem.eql(u8,ref,got))return error.DifferentProjection;
                    var dg:[32]u8=undefined;
                    std.crypto.hash.sha2.Sha256.hash(got,&dg,.{});
                    std.debug.print("PAIR {d} {d} {s}\n",.{e,size,std.fmt.bytesToHex(dg,.lower)});
                    seen+=1;
                    try d.arena().rewind(saved_mark);
                };
''')
