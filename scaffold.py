"""
Parallel Training from Scratch: One Transformer Under Data, ZeRO-3, Tensor, Sequence, Context and Pipeline Parallelism scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Parallel Training from Scratch: one Transformer under data, ZeRO-3, tensor, sequence, context and pipeline parallelism.

Story: one small causal language model is trained on simulated ranks under six layouts. Each layout
splits a different axis of the work (the batch, the stored parameters, the weight matrices, the
sequence outside or inside attention, the layers), and each one must give the same model as a
single device. The script prints the loss curves, the largest parameter difference from one device,
the values each rank sends and stores per step, the pipeline bubble against the number of
micro-batches, and a 300-step run of tensor plus sequence parallelism that learns the task.
Takes well under a minute on a CPU.
"""
import numpy as np


# One small causal Transformer language model is trained in every step.
VOCAB = 13          # tokens are the integers 0 .. 12
D_MODEL = 16        # width of the residual stream
N_HEADS = 4         # attention heads per block
HEAD_DIM = 4        # D_MODEL // N_HEADS
D_FF = 64           # hidden width of the MLP
N_LAYERS = 4        # Transformer blocks
SEQ_LEN = 16        # tokens per sequence
LN_EPS = 1e-5
UNITS = ["embed", "block0", "block1", "block2", "block3", "head"]   # the model's parameter groups, input to output
TP_SPLIT = {"wq": 1, "wk": 1, "wv": 1, "wo": 0, "w1": 1, "w2": 0}  # block weights split by tensor parallelism, and the axis


def param_shapes():
    """Shape of every parameter, grouped by unit: {unit: {name: shape}}."""
    d, f = D_MODEL, D_FF
    shapes = {"embed": {"wte": (VOCAB, d), "wpe": (SEQ_LEN, d)}}
    for i in range(N_LAYERS):
        shapes[f"block{i}"] = {"ln1_g": (d,), "ln1_b": (d,), "wq": (d, d), "wk": (d, d), "wv": (d, d), "wo": (d, d),
                               "ln2_g": (d,), "ln2_b": (d,), "w1": (d, f), "w2": (f, d)}
    shapes["head"] = {"lnf_g": (d,), "lnf_b": (d,), "w_head": (d, VOCAB)}
    return shapes


def init_params(seed):
    """Parameters as a dict of units, each a dict of arrays. Weights are drawn from one seeded generator."""
    rng = np.random.default_rng(seed)
    params = {}
    for unit, group in param_shapes().items():
        params[unit] = {}
        for name, shape in group.items():
            if name.endswith("_g"):
                params[unit][name] = np.ones(shape)
            elif name.endswith("_b"):
                params[unit][name] = np.zeros(shape)
            else:
                params[unit][name] = rng.normal(0.0, 0.5 / np.sqrt(shape[0]) if unit != "embed" else 0.5, size=shape)
    return params


def make_batch(seed, n_seq):
    """n_seq sequences that count upward modulo VOCAB with a stride of 1, 2 or 3. Returns (tokens, targets),
    two int arrays of shape (n_seq, SEQ_LEN); targets are the tokens shifted left by one."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, VOCAB, n_seq)
    stride = rng.integers(1, 4, n_seq)
    seq = (start[:, None] + stride[:, None] * np.arange(SEQ_LEN + 1)[None, :]) % VOCAB
    return seq[:, :-1], seq[:, 1:]


# ---- trees: nested dicts of arrays. Leaves are visited in sorted key order everywhere. ----
def flatten(tree):
    """All leaves of a nested dict as one 1-D float vector, keys visited in sorted order."""
    parts = [flatten(tree[k]) if isinstance(tree[k], dict) else np.asarray(tree[k], dtype=float).ravel() for k in sorted(tree)]
    return np.concatenate(parts) if parts else np.zeros(0)


def unflatten(vec, shapes):
    """Inverse of flatten: shapes is a nested dict of shape tuples (or of arrays, whose shapes are used)."""
    def build(node, pos):
        out = {}
        for k in sorted(node):
            if isinstance(node[k], dict):
                out[k], pos = build(node[k], pos)
            else:
                shape = tuple(np.shape(node[k])) if isinstance(node[k], np.ndarray) else tuple(node[k])
                size = int(np.prod(shape))
                out[k] = np.array(vec[pos:pos + size], dtype=float).reshape(shape)
                pos += size
        return out, pos
    tree, _ = build(shapes, 0)
    return tree


def tree_map(fn, *trees):
    """Apply fn leaf by leaf to trees with the same structure."""
    return {k: tree_map(fn, *[t[k] for t in trees]) if isinstance(trees[0][k], dict) else fn(*[t[k] for t in trees])
            for k in trees[0]}


def make_state(params):
    """Adam state for a tree of parameters: a private copy of the parameters, zero moments, step count 0."""
    return {"params": tree_map(np.copy, params), "m": tree_map(np.zeros_like, params),
            "v": tree_map(np.zeros_like, params), "t": 0}


def adam_step(state, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """One Adam update of state['params'] in place. grads has the structure of state['params']."""
    state["t"] += 1
    t = state["t"]

    def update(p, m, v, g):
        m *= beta1
        m += (1 - beta1) * g
        v *= beta2
        v += (1 - beta2) * g * g
        p -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
        return None
    tree_map(update, state["params"], state["m"], state["v"], grads)


# ---- building blocks that are not about parallelism ----
def layer_norm(x, g, b):
    """LayerNorm over the last axis. Returns (y, cache)."""
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(axis=-1, keepdims=True) + LN_EPS)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd, g)


def layer_norm_backward(cache, dy):
    """Returns (dx, dg, db); dg and db are summed over every row of dy."""
    xhat, rstd, g = cache
    w = xhat.shape[-1]
    dg = (dy * xhat).reshape(-1, w).sum(axis=0)
    db = dy.reshape(-1, w).sum(axis=0)
    dxhat = dy * g
    dx = rstd * (dxhat - dxhat.mean(axis=-1, keepdims=True) - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
    return dx, dg, db


_GELU_C = np.sqrt(2.0 / np.pi)


def gelu(x):
    """GELU, tanh form."""
    return 0.5 * x * (1.0 + np.tanh(_GELU_C * (x + 0.044715 * x ** 3)))


def gelu_backward(x, dy):
    """Gradient through gelu at input x."""
    t = np.tanh(_GELU_C * (x + 0.044715 * x ** 3))
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _GELU_C * (1.0 + 3 * 0.044715 * x ** 2))


def split_heads(x):
    """(B, T, H * HEAD_DIM) -> (B, H, T, HEAD_DIM). Head h is columns h * HEAD_DIM .. (h + 1) * HEAD_DIM - 1."""
    B, T, w = x.shape
    return x.reshape(B, T, w // HEAD_DIM, HEAD_DIM).transpose(0, 2, 1, 3)


def merge_heads(x):
    """(B, H, T, HEAD_DIM) -> (B, T, H * HEAD_DIM), the inverse of split_heads."""
    B, H, T, hd = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * hd)


def causal_attention(q, k, v, q_offset=0):
    """Softmax attention per head. q is (B, H, Tq, HEAD_DIM); k and v are (B, H, Tk, HEAD_DIM). Query i sits at
    position q_offset + i of the sequence and attends to the keys at positions 0 .. q_offset + i.
    Returns (out (B, H, Tq, HEAD_DIM), cache)."""
    Tq, Tk = q.shape[2], k.shape[2]
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(HEAD_DIM)
    hidden = np.arange(Tk)[None, :] > (q_offset + np.arange(Tq))[:, None]
    s = np.where(hidden, -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=-1, keepdims=True)
    return p @ v, (q, k, v, p)


def causal_attention_backward(cache, dout):
    """Returns (dq, dk, dv) with the shapes of q, k and v."""
    q, k, v, p = cache
    dv = p.transpose(0, 1, 3, 2) @ dout
    dp = dout @ v.transpose(0, 1, 3, 2)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True)) / np.sqrt(HEAD_DIM)
    return ds @ k, ds.transpose(0, 1, 3, 2) @ q, dv


def block_forward(lp, x):
    """One pre-norm Transformer block on one device. lp is one block's parameters, x is (B, T, D_MODEL).
    Returns (y, cache)."""
    h1, ln1 = layer_norm(x, lp["ln1_g"], lp["ln1_b"])
    q, k, v = split_heads(h1 @ lp["wq"]), split_heads(h1 @ lp["wk"]), split_heads(h1 @ lp["wv"])
    o, attn = causal_attention(q, k, v)
    om = merge_heads(o)
    x2 = x + om @ lp["wo"]
    h2, ln2 = layer_norm(x2, lp["ln2_g"], lp["ln2_b"])
    u = h2 @ lp["w1"]
    z = gelu(u)
    y = x2 + z @ lp["w2"]
    return y, {"ln1": ln1, "h1": h1, "attn": attn, "om": om, "ln2": ln2, "h2": h2, "u": u, "z": z}


def embed_forward(ep, tokens, start=0):
    """Token embedding plus position embedding. tokens is (B, T) and holds positions start .. start + T - 1."""
    T = tokens.shape[1]
    return ep["wte"][tokens] + ep["wpe"][start:start + T]


def embed_backward(tokens, dx, start=0):
    """Gradients of the embedding unit from dx (B, T, D_MODEL)."""
    T = tokens.shape[1]
    dwte = np.zeros((VOCAB, D_MODEL))
    np.add.at(dwte, tokens.reshape(-1), dx.reshape(-1, D_MODEL))
    dwpe = np.zeros((SEQ_LEN, D_MODEL))
    dwpe[start:start + T] = dx.sum(axis=0)
    return {"wte": dwte, "wpe": dwpe}


def head_loss(hp, x, targets, scale=1.0):
    """Final LayerNorm, output projection and the mean cross-entropy over every token in x (B, T, D_MODEL).
    Returns (loss, dx, grads): loss is the plain mean; dx and grads are the gradients of scale * loss."""
    h, ln = layer_norm(x, hp["lnf_g"], hp["lnf_b"])
    logits = h @ hp["w_head"]
    logits = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p = p / p.sum(axis=-1, keepdims=True)
    flat_p, t = p.reshape(-1, VOCAB), targets.reshape(-1)
    rows = np.arange(t.size)
    loss = float(-np.log(flat_p[rows, t]).mean())
    dlogits = flat_p.copy()
    dlogits[rows, t] -= 1.0
    dlogits *= scale / t.size
    dlogits = dlogits.reshape(p.shape)
    dx, dg, db = layer_norm_backward(ln, dlogits @ hp["w_head"].T)
    return loss, dx, {"lnf_g": dg, "lnf_b": db, "w_head": h.reshape(-1, D_MODEL).T @ dlogits.reshape(-1, VOCAB)}


LAYOUT_NAMES = {
    "single": "one device",
    "dp": "data parallel, 2 ranks x 2 micro-batches",
    "zero3": "ZeRO-3, 4 ranks",
    "tp": "tensor parallel, 2 ranks",
    "tp_sp": "tensor + sequence parallel, 4 ranks",
    "cp": "context parallel, 4 ranks",
    "pp": "pipeline 1F1B, 4 stages x 4 micro-batches",
}
TOL = 1e-9


def count(tree):
    return int(flatten(tree).size)


def main():
    params = init_params(0)
    psi = count(params)

    # ---- 1. The model and the task ----
    tokens, targets = make_batch(1, 4)
    print("[1] a causal Transformer language model: 4 blocks, width 16, 4 heads, MLP width 64, vocabulary 13")
    print(f"    parameters: {psi} in total; " + ", ".join(f"{u} {count(params[u])}" for u in UNITS))
    print(f"    task: sequences that count up modulo 13 by a stride of 1, 2 or 3, e.g. {tokens[0].tolist()}")
    print(f"    loss of a uniform guess: ln 13 = {np.log(VOCAB):.4f}")

    # ---- 2. Every layout against one device ----
    n_steps = 8
    res = compare_layouts(n_steps, 0.01, 0)
    single = res["single"]["losses"]
    print(f"\n[2] {n_steps} Adam steps (learning rate 0.01) on the same batches of 4 sequences x 16 tokens, every layout")
    print("    step    " + "".join(f"{k:>10}" for k in res))
    for k in range(n_steps):
        print(f"    {k + 1:>4}    " + "".join(f"{res[name]['losses'][k]:>10.6f}" for name in res))
    print(f"\n    {'layout':<44} {'largest |loss difference|':>26} {'largest |parameter difference|':>31}")
    all_ok = True
    for name, r in res.items():
        dl = max(abs(a - b) for a, b in zip(r["losses"], single))
        ok = dl < TOL and r["max_param_diff"] < TOL
        all_ok &= ok
        print(f"    {LAYOUT_NAMES[name]:<44} {dl:>26.1e} {r['max_param_diff']:>31.1e}")
    print(f"    every layout matches one device to {TOL:.0e} in loss and in every parameter after {n_steps} steps: {all_ok}")

    # ---- 3. Communication ----
    print(f"\n[3] values sent per rank in one training step (parameter count psi = {psi})")
    print(f"    {'layout':<44} {'per rank':>26} {'max / psi':>10}")
    for name, r in res.items():
        top = max(r["sent_per_step"])
        print(f"    {LAYOUT_NAMES[name]:<44} {str(r['sent_per_step']):>26} {top / psi:>10.3f}")
    print("    dp: one all-reduce of the gradient bucket. zero3: 10 all-gathers of weights, 6 reduce-scatters of gradients.")
    print("    tp: 16 all-reduces of activations. tp_sp: 16 all-gathers + 16 reduce-scatters of activations + 1 all-reduce of 960 replicated gradients.")
    print("    cp: 8 all-gathers of keys and values, 8 reduce-scatters of their gradients, 1 all-reduce of all gradients. pp: 24 point-to-point sends.")

    # ---- 4. What each rank stores ----
    stages = [{u: params[u] for u in UNITS if (u == "embed" and s == 0) or u == f"block{s}" or (u == "head" and s == 3)} for s in range(4)]
    stored = {
        "single": [psi],
        "dp": [psi, psi],
        "zero3": [count(s) for s in zero3_shard(params, 4)],
        "tp": [count(s) for s in tp_shard(params, 2)],
        "tp_sp": [count(s) for s in tp_shard(params, 4)],
        "cp": [psi] * 4,
        "pp": [count(s) for s in stages],
    }
    print("\n[4] parameters stored per rank (Adam keeps two more numbers per parameter, on the same rank)")
    for name, sizes in stored.items():
        print(f"    {LAYOUT_NAMES[name]:<44} {str(sizes):>26} {max(sizes) / psi:>10.3f}")

    # ---- 5. The pipeline bubble ----
    print("\n[5] 1F1B on 4 stages, one tick per forward or backward pass of a micro-batch on a stage")
    print("    micro-batches   ticks   ideal   bubble (ticks - ideal) / ideal   (p - 1) / m   peak stored per stage   all-forward-first stores")
    for m in (1, 2, 4, 8, 16):
        tk, tg = make_batch(500 + m, m)
        out = pipeline_1f1b_step([make_state(s) for s in stages], [(tk[i:i + 1], tg[i:i + 1]) for i in range(m)], Comm(4), 0.0)
        ideal = 2 * m
        print(f"    {m:>13}   {out['ticks']:>5}   {ideal:>5}   {(out['ticks'] - ideal) / ideal:>30.4f}   {3 / m:>11.4f}   {str(out['peak_stored']):>21}   {m:>24}")

    # ---- 6. A longer run: the model learns, and the split model still matches ----
    print("\n[6] 300 steps: tensor + sequence parallelism on 4 ranks next to one device")
    ref = make_state(params)
    comm = Comm(4)
    states = [make_state(p) for p in tp_shard(params, 4)]
    print("    step    one device    4 ranks (tp_sp)    |difference|")
    for k in range(300):
        tk, tg = make_batch(1000 + k, 4)
        loss, grads = model_loss_and_grads(ref["params"], tk, tg)
        adam_step(ref, grads, 0.01)
        split = split_model_step(states, tk, tg, comm, 0.01, "tp_sp")
        if k % 50 == 0 or k == 299:
            print(f"    {k + 1:>4}    {loss:>10.4f}    {split:>15.4f}    {abs(loss - split):>12.1e}")
    full = {u: dict(g) for u, g in states[0]["params"].items()}
    for u in full:
        if u.startswith("block"):
            for key, axis in TP_SPLIT.items():
                full[u][key] = np.concatenate([st["params"][u][key] for st in states], axis=axis)
    diff = float(np.abs(flatten(full) - flatten(ref["params"])).max())
    tk, tg = make_batch(10 ** 6, 64)
    held, _ = model_loss_and_grads(full, tk, tg)
    x = embed_forward(full["embed"], tk)
    for i in range(N_LAYERS):
        x = block_forward(full[f"block{i}"], x)[0]
    h, _ = layer_norm(x, full["head"]["lnf_g"], full["head"]["lnf_b"])
    acc = float(((h @ full["head"]["w_head"]).argmax(axis=-1) == tg)[:, 1:].mean())
    print(f"    largest parameter difference after 300 steps: {diff:.1e}")
    print(f"    held-out loss on 64 new sequences: {held:.4f}; next-token accuracy from the second target on: {acc:.3f}")
    print(f"    values sent per rank per step: {comm.sent[0] // 300}")


if __name__ == "__main__":
    main()

