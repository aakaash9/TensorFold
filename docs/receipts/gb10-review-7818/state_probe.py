"""Instrument only disposable copies. Never benchmark an instrumented tree."""
from pathlib import Path
import sys
root,mode=Path(sys.argv[1]),sys.argv[2]
assert mode in ('baseline','fused','old_image') and not (root/'.git').exists()
f=root/'zig/src/families/qwen4/cuda_gpu.zig'
s=f.read_text()
assert ('gdn_save: ?C.Function' in s) == (mode!='baseline')
anchor='        pub fn delta(g: *Self, w: Model.Linear,'
assert s.count(anchor)==1
probe='''        fn evidenceDigest(g: *Self, span: anytype) ![64]u8 {
            const bytes = try std.heap.page_allocator.alloc(u8, span.len);
            defer std.heap.page_allocator.free(bytes);
            try g.backend.read(span.buffer, span.offset, bytes);
            var d: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(bytes, &d, .{});
            return std.fmt.bytesToHex(d, .lower);
        }
'''
s=s.replace(anchor,probe+anchor)
start=s.index(anchor)
pos=s.index('            if (g.trace != null) for (0..x.rows)',start)
s=s[:pos]+'''            for (0..x.rows) |row_index| {
                const conv_hash = try g.evidenceDigest(try state.row(row_index, l.conv));
                const recurrent_hash = try g.evidenceDigest(try state.row(row_index, l.recurrent));
                std.debug.print("GDNSTATE {d} {d} {d} {d} {s} {s}\\n", .{ layer, state.base_pos, row_index, x.rows, conv_hash, recurrent_hash });
            }
'''+s[pos:]
if mode!='baseline':
 at='            const f = g.gdn_save orelse return'
 assert s.count(at)==1
 s=s.replace(at,'            if (g.gdn_save == null) std.debug.print("GDNROUTE copy_image\\n", .{});\n'+at)
 at='            args.add(plan.width);'
 assert s.count(at)==1
 s=s.replace(at,at+'\n            std.debug.print("GDNROUTE kernel\\n", .{});')
if mode=='old_image':
 # Provide the original CUDA translation unit, before the optional save entry point existed.
 original=Path(sys.argv[3])/'zig/kernels/cuda/qwen4_hc.cu'
 assert 'tf_qwen4_gdn_save_conv' not in original.read_text()
 (root/'zig/kernels/cuda/qwen4_hc.cu').write_bytes(original.read_bytes())
f.write_text(s)
