"""Side-by-side replay of _play_batch vs _train_batch game loops (policy 1).

Reimplements both kernel loops in Python (same kernel calls) and prints the
move sequence of each game until they diverge.
"""
import numpy as np
import tile2048.fast as fast
import tile2048.agents as A

src = np.ascontiguousarray(A.TUPLE_SRC)
seeds = A.derive_seeds(7_000_000_000, 2)
w = np.zeros((A.N_TUPLES, A.TABLE_SIZE), np.float32)

def replay_play(rng0):
    """_play_batch policy-1 loop, unrolled (post-fix: dedicated probe buffer).

    Pre-fix this reused ``tmp`` as _pick_move's scratch; since ``board = tmp``
    from move 2 on, probe #1 corrupted the board probes #2..n read.  The fixed
    kernel gives _pick_move its own ``scratch``; this mirrors that.
    """
    board, rng = fast.initial_board(rng0)
    log = []
    score = 0; steps = 0
    tmp = np.empty(16, np.int32); legal = np.empty(4, np.int32)
    scratch = np.empty(16, np.int32)
    while True:
        n = fast.legal_moves(board, legal)
        if n == 0: break
        d, rng = A._pick_move(np.int64(1), board, legal, np.int64(n),
                              np.uint64(rng), scratch)
        gained, _ = fast.apply_move(board, d, tmp)
        rng = fast.spawn(tmp, np.uint64(rng), tmp)
        board = tmp
        score += int(gained); steps += 1
        log.append((steps, int(d), int(gained), board.copy()))
    return log, score, steps

def replay_train(rng0):
    """_train_batch policy-1 loop (mode 0, alpha 0), unrolled."""
    board, rng = fast.initial_board(rng0)
    after = np.empty(16, np.int32); nxt = np.empty(16, np.int32)
    after2 = np.empty(16, np.int32); scratch = np.empty(16, np.int32)
    legal = np.empty(4, np.int32)
    n = fast.legal_moves(board, legal)
    d, rng = A._pick_move(np.int64(1), board, legal, np.int64(n),
                          np.uint64(rng), scratch)
    gained, _ = fast.apply_move(board, d, after)
    log = [(1, int(d), int(gained), after.copy())]
    score = int(gained); steps = 1
    while True:
        rng = fast.spawn(after, np.uint64(rng), nxt)
        if fast.legal_moves(nxt, legal) == 0: break
        n2 = fast.legal_moves(nxt, legal)
        d2, rng = A._pick_move(np.int64(1), nxt, legal, np.int64(n2),
                               np.uint64(rng), scratch)
        r2, _ = fast.apply_move(nxt, d2, after2)
        score += int(r2); steps += 1
        log.append((steps, int(d2), int(r2), after2.copy()))
        for i in range(16): after[i] = after2[i]
    return log, score, steps

for g in range(2):
    s = seeds[g]
    lp, sp, tp = replay_play(s)
    lt, st, tt = replay_train(s)
    print(f"game {g}: play steps={tp} score={sp} | train steps={tt} score={st}")
    # first divergence: compare the PLAYER boards after each move
    # play board after move k includes the spawn; train after2 is pre-spawn.
    # compare pre-spawn afterstates: play's tmp before spawn is lost, so
    # instead compare (d, gained) sequences.
    for i in range(min(len(lp), len(lt))):
        pd, pg = lp[i][1], lp[i][2]
        td, tg = lt[i][1], lt[i][2]
        if pd != td or pg != tg:
            print(f"  diverges at move {i+1}: play=(d={pd},g={pg}) train=(d={td},g={tg})")
            print(f"  play board after move {i}  :", lp[i-1][3].reshape(4,4) if i else None)
            print(f"  train afterstate move {i+1}:", lt[i][3].reshape(4,4))
            break
    else:
        print("  move sequences identical up to shorter length")
