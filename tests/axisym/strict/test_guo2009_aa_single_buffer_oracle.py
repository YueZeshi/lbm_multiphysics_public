"""Pure NumPy oracle for the one-field AA/esoteric-twist link mapping."""

import numpy as np

E9 = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
               [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=int)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=int)


def ab_stream_periodic(post):
    out = np.empty_like(post)
    nr, nz, _ = post.shape
    for i in range(nr):
        for j in range(nz):
            for q, (di, dj) in enumerate(E9):
                out[(i + di) % nr, (j + dj) % nz, q] = post[i, j, q]
    return out


def aa_local_reverse(post):
    """Phase A: post_q(x) is stored at local opposite slot."""
    return post[..., OPP]


def aa_gather_twisted(storage):
    """Canonical physical populations after Phase A streaming."""
    nr, nz, _ = storage.shape
    out = np.empty_like(storage)
    for i in range(nr):
        for j in range(nz):
            for q, (di, dj) in enumerate(E9):
                out[i, j, q] = storage[(i - di) % nr, (j - dj) % nz, OPP[q]]
    return out


def aa_neighbor_scatter(post):
    """Phase B: stream post directly into canonical destination slots."""
    return ab_stream_periodic(post)


def test_phase_a_represents_exact_ab_stream():
    rng = np.random.default_rng(7)
    post = rng.normal(size=(6, 8, 9))
    twisted = aa_local_reverse(post)
    np.testing.assert_array_equal(aa_gather_twisted(twisted), ab_stream_periodic(post))


def test_phase_b_restores_canonical_layout():
    rng = np.random.default_rng(11)
    post = rng.normal(size=(6, 8, 9))
    np.testing.assert_array_equal(aa_neighbor_scatter(post), ab_stream_periodic(post))


def test_phase_b_has_one_writer_per_destination_slot():
    nr, nz = 6, 8
    writers = np.zeros((nr, nz, 9), dtype=int)
    for i in range(nr):
        for j in range(nz):
            for q, (di, dj) in enumerate(E9):
                writers[(i + di) % nr, (j + dj) % nz, q] += 1
    np.testing.assert_array_equal(writers, 1)
