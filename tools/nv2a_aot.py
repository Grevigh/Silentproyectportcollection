#!/usr/bin/env python3
"""Specialize the CPU compatibility evaluator for vertex programs in a local XBE."""
import argparse
import re
import struct
from pathlib import Path


def programs(blob):
    # D3D vertex shader header: version 0x2078, count, four words per instruction.
    seen = set()
    for match in re.finditer(b'\x78\x20', blob):
        start = match.start() + 4
        if start > len(blob) or start % 4:
            continue
        count = struct.unpack_from('<H', blob, start - 2)[0]
        if not 1 <= count <= 136 or start + 16 * count > len(blob):
            continue
        code = blob[start:start + 16 * count]
        if code in seen:
            continue
        ops = list(struct.iter_unpack('<4I', code))
        if any(w or (z & 1) != (i == count - 1) for i, (w, x, y, z) in enumerate(ops)):
            continue
        if not any(z & 0x800 and z & 0xf000 and not (z & 0x78) for _, _, _, z in ops):
            continue
        seen.add(code)
        yield ops


def generate(blob):
    yield '// Generated from the local game image. Do not commit.'
    yield '#include "video/xbox/vertex_compat.h"'
    yield 'namespace gpu {'
    entries = []
    for i, ops in enumerate(programs(blob)):
        yield f'static constexpr uint32_t code{i}[] = {{'
        for op in ops:
            yield '    ' + ', '.join(f'0x{word:08x}u' for word in op) + ','
        yield '};'
        yield f'static void run{i}(const CompatBatch& b) {{'
        yield '    b.Run([](nv2a::VertexProgram& vp) {'
        yield '        vp.InitOutputs();'
        for j in range(len(ops)):
            yield f'        vp.Step({{code{i} + {4*j}}});'
        yield '    });'
        yield '}'
        entries.append((len(ops), i))
    # Compile the interpreter with the same floating point rules as the fast path.
    yield 'static void interpret(const CompatBatch& b) {'
    yield '    b.Run([&](nv2a::VertexProgram& vp) { vp.Run(b.state.vs->program); });'
    yield '}'
    yield 'CompatRunner FindCompatRunner(const std::vector<uint32_t>& program) {'
    yield '    switch (program.size()) {'
    last = None
    for size, i in sorted(entries):
        if size != last:
            if last is not None:
                yield '        break;'
            yield f'    case {size*4}:'
            last = size
        yield f'        if (!std::memcmp(program.data(), code{i}, sizeof(code{i}))) return run{i};'
    yield '    }'
    yield '    return nullptr;'
    yield '}'
    yield 'bool RunCompatBatch(const CompatBatch& b) {'
    yield '    auto run = FindCompatRunner(b.state.vs->program);'
    yield '    (run ? run : interpret)(b);'
    yield '    return run != nullptr;'
    yield '}'
    yield '}  // namespace gpu'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = '\n'.join(generate(args.image.read_bytes())) + '\n'
    if not args.output.exists() or args.output.read_text() != source:
        args.output.write_text(source)
