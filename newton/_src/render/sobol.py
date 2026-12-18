# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""2D Owen-scrambled Sobol sampling (Burley 2020, "Practical Hash-based Owen Scrambling").

A caller names each decision it samples by a block, and draws that block's points by sample index. A hash of
the caller's key and the block scrambles the points and shuffles their order, which decorrelates keys (such as
pixels) and blocks while every power-of-two prefix of a block's samples stays a (0, m, 2)-net.
"""

import warp as wp


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __brev(x);
#else
x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
return (x >> 16) | (x << 16);
#endif
""")
def _reverse_bits(x: wp.uint32) -> wp.uint32:
    """``x`` with its bit order reversed; one instruction on the GPU."""
    ...


@wp.func
def hash32(x: wp.uint32) -> wp.uint32:
    """Chris Wellons' ``lowbias32`` integer hash, to turn a seed into a :func:`sobol2` key."""
    x ^= x >> wp.uint32(16)
    x *= wp.uint32(0x21F0AAAD)
    x ^= x >> wp.uint32(15)
    x *= wp.uint32(0xD35A2D97)
    x ^= x >> wp.uint32(15)
    return x


@wp.func
def _owen(x: wp.uint32, seed: wp.uint32) -> wp.uint32:
    """Owen scrambling of the bit-reversed ``x``: each bit flips by a hash of the bits below it (Laine-Karras,
    with Vegdahl's constants)."""
    x ^= x * wp.uint32(0x3D20ADEA)
    x += seed
    x *= (seed >> wp.uint32(16)) | wp.uint32(1)
    x ^= x * wp.uint32(0x05526C56)
    x ^= x * wp.uint32(0x53A22864)
    return x


@wp.func
def sobol2(key: wp.uint32, block: wp.int32, sample: wp.int32, mask: wp.uint32) -> wp.vec2f:
    """Uniforms in [0, 1)^2 of ``sample`` in ``block``, for ``key``.

    ``mask`` is one less than the samples rounded up to a power of two: the shuffle then deals out exactly one
    stratified set of that many points, so ``mask + 1`` samples form a (0, m, 2)-net.
    """
    seed = hash32(key ^ (wp.uint32(block) * wp.uint32(0x9E3779B9)))
    # Owen-scrambling the index shuffles the points within power-of-two prefixes, keeping each prefix a net.
    index = _reverse_bits(_owen(_reverse_bits(wp.uint32(sample)), seed)) & mask
    # The second Sobol dimension, bit-reversed: XOR the Pascal-matrix columns of the index's set bits.
    y = wp.uint32(0)
    column = wp.uint32(1)
    bits = index
    while bits != wp.uint32(0):
        if (bits & wp.uint32(1)) != wp.uint32(0):
            y ^= column
        bits >>= wp.uint32(1)
        column ^= column << wp.uint32(1)
    # The first dimension is the bit-reversed index, so the index itself is already its reversed form.
    x = _reverse_bits(_owen(index, hash32(seed ^ wp.uint32(0x68E31DA4))))
    y = _reverse_bits(_owen(y, hash32(seed ^ wp.uint32(0xB5297A4D))))
    # The top 24 bits keep the float below 1.
    return wp.vec2f(float(x >> wp.uint32(8)), float(y >> wp.uint32(8))) * wp.float32(5.9604645e-8)
