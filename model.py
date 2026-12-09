"""
Parallel Training from Scratch: One Transformer Under Data, ZeRO-3, Tensor, Sequence, Context and Pipeline Parallelism

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - block_backward
import numpy as np

def block_backward(lp, cache, dy):
    """
    Compute the backward pass of one Transformer block.

    Architecture:
        h1 = LN1(x)
        q, k, v = h1 @ Wq, h1 @ Wk, h1 @ Wv
        om = MergeHeads(CausalAttention(q, k, v))
        x2 = x + om @ Wo
        h2 = LN2(x2)
        u = h2 @ W1
        z = GELU(u)
        y = x2 + z @ W2

    Parameters
    ----------
    lp : dict
        Block parameters:
        ln1_g, ln1_b, wq, wk, wv, wo,
        ln2_g, ln2_b, w1, w2.

    cache : dict
        Intermediate activations and backward caches
        produced by block_forward().

    dy : np.ndarray
        Gradient of the loss with respect to the block output.
        Shape: (B, T, D_MODEL).

    Returns
    -------
    dx : np.ndarray
        Gradient with respect to the block input.
        Shape: (B, T, D_MODEL).

    grads : dict
        Gradients for all block parameters, with the same
        keys, shapes, and ordering as lp.
    """

    # Retrieve cached activations.
    h1 = cache["h1"]
    h2 = cache["h2"]
    om = cache["om"]
    u = cache["u"]
    z = cache["z"]

    # =========================================================
    # 1. MLP backward pass
    #
    # Forward:
    #     u = h2 @ W1
    #     z = GELU(u)
    #     y = x2 + z @ W2
    # =========================================================

    # Gradient through the residual connection.
    dx2 = dy.copy()

    # Gradient with respect to W2.
    dw2 = np.einsum("bti,btj->ij", z, dy)

    # Gradient with respect to z.
    dz = dy @ lp["w2"].T

    # Backward through GELU.
    du = gelu_backward(u, dz)

    # Gradient with respect to W1.
    dw1 = np.einsum("bti,btj->ij", h2, du)

    # Gradient with respect to h2.
    dh2 = du @ lp["w1"].T

    # =========================================================
    # 2. LayerNorm 2 backward pass
    #
    # Forward:
    #     h2 = LN2(x2)
    # =========================================================

    dx2_ln, dln2_g, dln2_b = layer_norm_backward(
        cache["ln2"], dh2
    )

    # Accumulate residual and LayerNorm gradients.
    dx2 += dx2_ln

    # =========================================================
    # 3. Attention output projection backward pass
    #
    # Forward:
    #     x2 = x + om @ Wo
    # =========================================================

    # Gradient with respect to Wo.
    dwo = np.einsum("bti,btj->ij", om, dx2)

    # Gradient with respect to attention output.
    dom = dx2 @ lp["wo"].T

    # =========================================================
    # 4. Causal multi-head attention backward pass
    #
    # IMPORTANT:
    # causal_attention_backward expects head layout:
    # (B, N_HEADS, T, HEAD_DIM).
    #
    # dom currently has model layout:
    # (B, T, D_MODEL).
    # Therefore, split its heads before backpropagation.
    # =========================================================

    dom_heads = split_heads(dom)

    dq_heads, dk_heads, dv_heads = causal_attention_backward(
        cache["attn"], dom_heads
    )

    # Convert attention gradients back to model layout.
    dq = merge_heads(dq_heads)
    dk = merge_heads(dk_heads)
    dv = merge_heads(dv_heads)

    # =========================================================
    # 5. Q, K and V projection backward pass
    #
    # Forward:
    #     q = h1 @ Wq
    #     k = h1 @ Wk
    #     v = h1 @ Wv
    # =========================================================

    # Parameter gradients.
    dwq = np.einsum("bti,btj->ij", h1, dq)
    dwk = np.einsum("bti,btj->ij", h1, dk)
    dwv = np.einsum("bti,btj->ij", h1, dv)

    # Accumulate gradients from all three projections.
    dh1 = (
        dq @ lp["wq"].T
        + dk @ lp["wk"].T
        + dv @ lp["wv"].T
    )

    # =========================================================
    # 6. LayerNorm 1 backward pass
    #
    # Forward:
    #     h1 = LN1(x)
    # =========================================================

    dx_ln1, dln1_g, dln1_b = layer_norm_backward(
        cache["ln1"], dh1
    )

    # =========================================================
    # 7. Input gradient and residual connections
    #
    # The original input x receives gradients through:
    #     1. The attention residual path.
    #     2. The LayerNorm 1 path.
    # =========================================================

    dx = dx2 + dx_ln1

    # =========================================================
    # 8. Collect parameter gradients
    # =========================================================

    grads_by_name = {
        "ln1_g": dln1_g,
        "ln1_b": dln1_b,
        "wq": dwq,
        "wk": dwk,
        "wv": dwv,
        "wo": dwo,
        "ln2_g": dln2_g,
        "ln2_b": dln2_b,
        "w1": dw1,
        "w2": dw2,
    }

    # Preserve the exact key ordering of the original parameters.
    grads = {
        name: grads_by_name[name]
        for name in lp
    }

    return dx, grads

# Step 2 - model_loss_and_grads
def model_loss_and_grads(params, tokens, targets):
    """
    Compute the mean next-token cross-entropy loss and gradients
    for the complete Transformer model on one device.

    The model consists of:
        1. Token and positional embeddings.
        2. Multiple Transformer blocks.
        3. A final normalization and output projection head.

    Forward pass:
        embeddings -> Transformer blocks -> output head

    Backward pass:
        output head -> Transformer blocks (reverse order) -> embeddings

    Parameters
    ----------
    params : dict
        Model parameters organized by units:
        "embed", "block0", ..., "block3", "head".

    tokens : np.ndarray
        Input token IDs with shape (B, T).

    targets : np.ndarray
        Next-token target IDs with shape (B, T).

    Returns
    -------
    loss : float
        Mean next-token cross-entropy loss.

    grads : dict
        Gradients for every model unit, preserving the same
        keys and ordering as params.
    """

    # ---------------------------------------------------------
    # 1. Embedding forward pass
    #
    # Convert token IDs into token and positional embeddings.
    # ---------------------------------------------------------

    x = embed_forward(
        params["embed"],
        tokens,
        start=0
    )

    # Store each Transformer block's cache for backpropagation.
    block_caches = []

    # ---------------------------------------------------------
    # 2. Transformer blocks forward pass
    #
    # Process blocks in their original input-to-output order.
    # ---------------------------------------------------------

    block_names = [
        name for name in params
        if name.startswith("block")
    ]

    for name in block_names:
        x, cache = block_forward(params[name], x)

        # Retain intermediate activations for the backward pass.
        block_caches.append((name, cache))

    # ---------------------------------------------------------
    # 3. Output head and loss computation
    #
    # Calculate mean next-token cross-entropy loss.
    # head_loss also returns the gradient with respect to
    # the final Transformer activation.
    # ---------------------------------------------------------

    loss, dx, head_grads = head_loss(
        params["head"],
        x,
        targets,
        scale=1.0
    )

    # Store the output-head parameter gradients.
    grads_by_unit = {
        "head": head_grads
    }

    # ---------------------------------------------------------
    # 4. Transformer blocks backward pass
    #
    # Backpropagate through the blocks in reverse order.
    # ---------------------------------------------------------

    for name, cache in reversed(block_caches):

        dx, block_grads = block_backward(
            params[name],
            cache,
            dx
        )

        grads_by_unit[name] = block_grads

    # ---------------------------------------------------------
    # 5. Embedding backward pass
    #
    # Propagate the final gradient back to token and
    # positional embeddings.
    # ---------------------------------------------------------

    embed_grads = embed_backward(
        tokens,
        dx,
        start=0
    )

    grads_by_unit["embed"] = embed_grads

    # ---------------------------------------------------------
    # 6. Assemble the complete gradient dictionary
    #
    # Preserve the exact unit ordering of the original params.
    # ---------------------------------------------------------

    grads = {
        name: grads_by_unit[name]
        for name in params
    }

    # Return a Python float and all parameter gradients.
    return float(loss), grads

# Step 3 - Comm
class Comm:
    """
    Communication layer for simulated distributed training.

    Each rank represents one simulated device and is represented
    by an entry in a Python list.

    Collectives are implemented using ring communication.

    Attributes
    ----------
    n : int
        Number of simulated ranks.

    sent : list[int]
        Number of array values sent by each rank.

    calls : dict
        Number of calls to each public communication method.
    """

    def __init__(self, n):
        """
        Initialize the communication layer.

        Parameters
        ----------
        n : int
            Number of simulated ranks. Must be positive.
        """

        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("Number of ranks must be a positive integer.")

        self.n = int(n)

        # Communication volume for each rank.
        self.sent = [0] * self.n

        # Count calls to public communication methods.
        self.calls = {
            "send": 0,
            "all_reduce": 0,
            "all_gather": 0,
            "reduce_scatter": 0,
        }

    def _check_inputs(self, xs):
        """
        Validate that one array is supplied for every rank.
        """

        if len(xs) != self.n:
            raise ValueError(
                f"Expected {self.n} arrays, received {len(xs)}."
            )

    def _ring_send(self, x, src):
        """
        Transfer an array during an internal ring operation.

        Counts the number of values sent by the source rank and
        returns an independent float-array copy.

        Internal ring messages do not increment calls['send'].
        """

        message = np.array(x, dtype=float, copy=True)

        self.sent[src] += message.size

        return message

    def send(self, x, src, dst):
        """
        Perform a point-to-point transfer from src to dst.

        Parameters
        ----------
        x : np.ndarray
            Array being transferred.

        src : int
            Sending rank.

        dst : int
            Receiving rank.

        Returns
        -------
        np.ndarray
            An independent float-array copy of x.
        """

        if not 0 <= src < self.n:
            raise ValueError("Invalid source rank.")

        if not 0 <= dst < self.n:
            raise ValueError("Invalid destination rank.")

        self.calls["send"] += 1

        return self._ring_send(x, src)

    def _all_gather_ring(self, xs, axis=0):
        """
        Internal ring implementation of all-gather.

        Every rank initially owns its own piece.

        In round s, rank r sends piece (r - s) % n
        to rank (r + 1) % n.

        All transfers within a round use the state from
        before that round.

        Returns one concatenated array per rank.
        """

        self._check_inputs(xs)

        # Each rank starts with its own piece.
        # Dictionary keys identify the original owner rank.
        pieces = [
            {
                r: np.array(xs[r], dtype=float, copy=True)
            }
            for r in range(self.n)
        ]

        # Ring all-gather requires n - 1 communication rounds.
        for s in range(self.n - 1):

            transfers = []

            # Phase 1: Send messages using the state before
            # this round. Do not update receivers yet.
            for r in range(self.n):

                piece_idx = (r - s) % self.n

                payload = self._ring_send(
                    pieces[r][piece_idx],
                    r
                )

                transfers.append((piece_idx, payload))

            # Phase 2: Deliver all messages simultaneously.
            for r in range(self.n):

                dst = (r + 1) % self.n

                piece_idx, payload = transfers[r]

                pieces[dst][piece_idx] = payload

        # Every rank now owns all pieces.
        # Concatenate them in their original rank order.
        outputs = []

        for r in range(self.n):

            ordered_pieces = [
                pieces[r][idx]
                for idx in range(self.n)
            ]

            result = np.concatenate(
                ordered_pieces,
                axis=axis
            )

            # Ensure each rank receives an independent array.
            outputs.append(
                np.array(result, dtype=float, copy=True)
            )

        return outputs

    def all_gather(self, xs, axis=0):
        """
        Gather pieces from every rank.

        Each rank initially owns one piece. After the ring
        operation, every rank receives all pieces concatenated
        in rank order along the specified axis.

        Parameters
        ----------
        xs : list[np.ndarray]
            One input array per rank.

        axis : int
            Axis along which the arrays are concatenated.

        Returns
        -------
        list[np.ndarray]
            One gathered array per rank.
        """

        self.calls["all_gather"] += 1

        return self._all_gather_ring(xs, axis=axis)

    def _reduce_scatter_ring(self, xs, axis=0):
        """
        Internal ring implementation of reduce-scatter.

        Every rank initially has all chunks of its local array.

        In round s, rank r sends its partial sum for chunk:

            (r - s - 1) % n

        to rank (r + 1) % n.

        The receiver adds the message to its own partial sum
        for that chunk.

        After n - 1 rounds, rank r holds the complete
        elementwise sum of chunk r.
        """

        self._check_inputs(xs)

        # Split every rank's local array into n chunks.
        # Each rank initially maintains its own contribution
        # to every chunk.
        partial_sums = []

        for x in xs:

            chunks = np.array_split(
                np.asarray(x, dtype=float),
                self.n,
                axis=axis
            )

            partial_sums.append([
                np.array(chunk, dtype=float, copy=True)
                for chunk in chunks
            ])

        # Ring reduce-scatter communication.
        for s in range(self.n - 1):

            transfers = []

            # Phase 1: Each rank sends one partial sum.
            # All sends use the state before this round.
            for r in range(self.n):

                chunk_idx = (r - s - 1) % self.n

                payload = self._ring_send(
                    partial_sums[r][chunk_idx],
                    r
                )

                transfers.append((chunk_idx, payload))

            # Phase 2: Receivers add the incoming partial sums.
            for r in range(self.n):

                dst = (r + 1) % self.n

                chunk_idx, payload = transfers[r]

                partial_sums[dst][chunk_idx] = (
                    partial_sums[dst][chunk_idx] + payload
                )

        # Rank r retains the fully reduced chunk r.
        outputs = [
            np.array(
                partial_sums[r][r],
                dtype=float,
                copy=True
            )
            for r in range(self.n)
        ]

        return outputs

    def reduce_scatter(self, xs, axis=0):
        """
        Perform elementwise reduction followed by scatter.

        Each input array is split into n chunks along axis.
        The corresponding chunks are summed across ranks.

        Rank r receives chunk r of the final elementwise sum.

        Parameters
        ----------
        xs : list[np.ndarray]
            One input array per rank.

        axis : int
            Axis along which arrays are split.

        Returns
        -------
        list[np.ndarray]
            One reduced chunk per rank.
        """

        self.calls["reduce_scatter"] += 1

        return self._reduce_scatter_ring(xs, axis=axis)

    def all_reduce(self, xs):
        """
        Perform an elementwise sum across all ranks.

        Implemented as:

            1. Flatten the input arrays.
            2. Ring reduce-scatter.
            3. Ring all-gather of the reduced chunks.
            4. Reshape the gathered arrays.

        Every rank receives the complete elementwise sum.

        Parameters
        ----------
        xs : list[np.ndarray]
            One equally shaped array per rank.

        Returns
        -------
        list[np.ndarray]
            One independent full-sum array per rank.
        """

        self.calls["all_reduce"] += 1

        self._check_inputs(xs)

        # All-reduce requires identically shaped input arrays.
        shape = np.asarray(xs[0]).shape

        for x in xs:
            if np.asarray(x).shape != shape:
                raise ValueError(
                    "All arrays must have the same shape for all-reduce."
                )

        # Step 1: Flatten each rank's array.
        flat_xs = [
            np.array(x, dtype=float, copy=True).reshape(-1)
            for x in xs
        ]

        # Step 2: Reduce-scatter the flattened arrays.
        reduced_chunks = self._reduce_scatter_ring(
            flat_xs,
            axis=0
        )

        # Step 3: All-gather the fully reduced chunks.
        gathered = self._all_gather_ring(
            reduced_chunks,
            axis=0
        )

        # Step 4: Restore the original shape.
        outputs = [
            np.array(
                result.reshape(shape),
                dtype=float,
                copy=True
            )
            for result in gathered
        ]

        return outputs

# Step 4 - data_parallel_step
def data_parallel_step(states, batches, comm, lr):
    """
    Perform one data-parallel training step with gradient accumulation.

    Each rank maintains a complete copy of the model and its Adam
    optimizer state.

    Training procedure:
        1. Each rank processes its local micro-batches and accumulates
           gradients without communicating.
        2. Each rank flattens its accumulated gradients into one bucket.
        3. A single all-reduce sums the gradient buckets across ranks.
        4. The summed gradients are averaged over all ranks and
           accumulation steps.
        5. Every rank performs an identical Adam update.

    Parameters
    ----------
    states : list[dict]
        One Adam state per rank. Each state contains a complete
        model parameter tree under the "params" key.

    batches : list[list[tuple]]
        Micro-batches assigned to each rank.
        Each micro-batch contains (tokens, targets).

    comm : Comm
        Communication layer containing the all_reduce collective.

    lr : float
        Adam learning rate.

    Returns
    -------
    float
        Mean loss across all ranks and micro-batches.
    """

    # ---------------------------------------------------------
    # 1. Determine the number of ranks and accumulation steps.
    # ---------------------------------------------------------

    n = comm.n

    if len(states) != n or len(batches) != n:
        raise ValueError(
            "The number of states and batch lists must equal comm.n."
        )

    if n < 1:
        raise ValueError("At least one rank is required.")

    A = len(batches[0])

    if A < 1:
        raise ValueError("Each rank must have at least one micro-batch.")

    if any(len(rank_batches) != A for rank_batches in batches):
        raise ValueError(
            "Every rank must have the same number of micro-batches."
        )

    # ---------------------------------------------------------
    # 2. Local gradient accumulation.
    #
    # Each rank independently processes its micro-batches.
    # No communication takes place during this stage.
    # ---------------------------------------------------------

    grad_buckets = []
    total_loss = 0.0

    for r in range(n):

        # This rank's accumulated gradient bucket.
        grad_sum = None

        for tokens, targets in batches[r]:

            # Compute the local micro-batch loss and gradients.
            loss, micro_grads = model_loss_and_grads(
                states[r]["params"],
                tokens,
                targets
            )

            # Accumulate the loss for logging.
            total_loss += loss

            # Flatten all parameter gradients into one vector.
            micro_bucket = flatten(micro_grads)

            # Initialize the accumulated bucket on the first
            # micro-batch, then add subsequent gradients.
            if grad_sum is None:
                grad_sum = np.zeros_like(micro_bucket)

            grad_sum += micro_bucket

        # Store one accumulated gradient bucket per rank.
        grad_buckets.append(grad_sum)

    # ---------------------------------------------------------
    # 3. One bucketed all-reduce.
    #
    # Every rank participates exactly once.
    # The result on each rank is the sum of all rank buckets.
    # ---------------------------------------------------------

    reduced_buckets = comm.all_reduce(grad_buckets)

    # ---------------------------------------------------------
    # 4. Average gradients and update every model replica.
    #
    # Divide by:
    #     n = number of ranks
    #     A = number of micro-batches per rank
    #
    # Restore the gradient tree using unflatten().
    # ---------------------------------------------------------

    for r in range(n):

        # Calculate the mean gradient across all micro-batches
        # and all participating ranks.
        mean_bucket = reduced_buckets[r] / (n * A)

        # Restore the original parameter-tree structure.
        mean_grads = unflatten(
            mean_bucket,
            states[r]["params"]
        )

        # Apply an identical Adam update on every rank.
        adam_step(
            states[r],
            mean_grads,
            lr
        )

    # ---------------------------------------------------------
    # 5. Return the mean micro-batch loss across all ranks.
    # ---------------------------------------------------------

    return float(total_loss / (n * A))

# Step 5 - zero3_shard
def zero3_shard(params, n):
    """
    Divide every model unit's parameters into equal-sized shards
    across n simulated ranks, following the ZeRO-3 storage layout.

    For each unit:
        1. Flatten its parameter tree into a 1-D vector.
        2. Calculate the required shard size.
        3. Pad the vector with trailing zeros if necessary.
        4. Divide it into n equal-sized slices.
        5. Assign one independent slice to each rank.

    Parameters
    ----------
    params : dict
        Complete model parameter tree, organized by units
        listed in the global UNITS constant.

    n : int
        Number of simulated ranks.

    Returns
    -------
    list[dict]
        A list containing n dictionaries.
        Each dictionary maps every unit name to its
        corresponding 1-D float parameter shard.
    """

    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("Number of ranks must be a positive integer.")

    n = int(n)

    # Initialize one shard dictionary for every rank.
    shards = [{} for _ in range(n)]

    # Process each model unit independently.
    for unit in UNITS:

        # Flatten the unit's complete parameter tree.
        flat = np.asarray(
            flatten(params[unit]),
            dtype=float
        ).reshape(-1)

        # Calculate the number of values assigned to each rank.
        # Ceiling division ensures every shard has equal length.
        shard_size = (flat.size + n - 1) // n

        # Pad the flattened parameters with zeros at the end
        # so that their total size is divisible by n.
        padded_size = shard_size * n

        padded = np.pad(
            flat,
            (0, padded_size - flat.size),
            mode="constant",
            constant_values=0.0
        )

        # Assign an independent parameter slice to each rank.
        for r in range(n):

            start = r * shard_size
            end = (r + 1) * shard_size

            shards[r][unit] = padded[start:end].copy()

    return shards

# Step 6 - zero3_step
def zero3_step(states, batches, comm, lr):
    """
    Perform one ZeRO-3 training step using fully sharded
    parameters, gradients, and Adam optimizer states.

    Each rank stores one shard of every model unit.

    Forward pass:
        1. All-gather embedding parameters.
        2. Reconstruct embeddings and compute activations.
        3. All-gather each Transformer block's parameters.
        4. Run the block independently on every rank.
        5. All-gather output-head parameters.
        6. Compute local losses and head gradients.

    Backward pass:
        1. All-gather each Transformer block's parameters
           again, in reverse order.
        2. Run block_backward() on every rank.
        3. Compute embedding gradients without gathering
           embedding parameters.

    Gradient synchronization:
        1. Flatten every unit's gradients.
        2. Pad each gradient vector to n * shard_size.
        3. Perform one reduce-scatter per model unit.
        4. Divide each received gradient shard by n.
        5. Perform Adam updates using the local gradient shards.

    Parameters
    ----------
    states : list[dict]
        One sharded Adam state per rank.
        Each state's parameters and Adam moments are stored
        as one-dimensional arrays for every model unit.

    batches : list[tuple]
        One (tokens, targets) batch per rank.

    comm : Comm
        Ring-based communication layer.

    lr : float
        Adam learning rate.

    Returns
    -------
    float
        Mean loss across all ranks.
    """

    # ---------------------------------------------------------
    # 1. Basic setup and parameter metadata
    # ---------------------------------------------------------

    n = comm.n

    if len(states) != n or len(batches) != n:
        raise ValueError(
            "The number of states and batches must equal comm.n."
        )

    if n < 1:
        raise ValueError("At least one rank is required.")

    # Obtain the original parameter shapes for every model unit.
    shapes = param_shapes()

    # Calculate the number of actual (unpadded) parameters
    # belonging to each unit.
    unit_sizes = {
        unit: sum(
            int(np.prod(shape))
            for shape in shapes[unit].values()
        )
        for unit in UNITS
    }

    # Extract local input batches.
    tokens = [batches[r][0] for r in range(n)]
    targets = [batches[r][1] for r in range(n)]

    # ---------------------------------------------------------
    # 2. Helper: all-gather and reconstruct one model unit
    # ---------------------------------------------------------

    def gather_unit(unit):
        """
        Gather one unit's parameter shards across all ranks.

        The padding is removed before reconstructing the
        original parameter dictionary.
        """

        # Collect the local parameter shards.
        local_shards = [
            states[r]["params"][unit]
            for r in range(n)
        ]

        # Ring all-gather.
        gathered = comm.all_gather(
            local_shards,
            axis=0
        )

        # Remove padding and reconstruct the original unit.
        full_units = []

        for r in range(n):

            full_vector = gathered[r][:unit_sizes[unit]]

            full_params = unflatten(
                full_vector,
                shapes[unit]
            )

            full_units.append(full_params)

        return full_units

    # ---------------------------------------------------------
    # 3. Forward pass: embedding unit
    # ---------------------------------------------------------

    # Gather embedding parameters only when needed.
    embed_params = gather_unit("embed")

    # Every rank computes embeddings for its own batch.
    activations = [
        embed_forward(
            embed_params[r],
            tokens[r],
            start=0
        )
        for r in range(n)
    ]

    # Discard gathered embedding weights after use.
    del embed_params

    # ---------------------------------------------------------
    # 4. Forward pass: Transformer blocks
    # ---------------------------------------------------------

    # Identify Transformer blocks in their original order.
    block_units = [
        unit for unit in UNITS
        if unit.startswith("block")
    ]

    # Store one forward cache per block and per rank.
    block_caches = {
        unit: [None] * n
        for unit in block_units
    }

    for unit in block_units:

        # Gather the complete parameters of this block.
        block_params = gather_unit(unit)

        for r in range(n):

            # Run this block on the rank's local activation.
            activations[r], block_caches[unit][r] = (
                block_forward(
                    block_params[r],
                    activations[r]
                )
            )

        # The complete weights are no longer needed.
        del block_params

    # ---------------------------------------------------------
    # 5. Forward pass: output head and local loss
    # ---------------------------------------------------------

    # Gather the output-head parameters.
    head_params = gather_unit("head")

    losses = [0.0] * n
    output_grads = [None] * n
    head_grads = [None] * n

    for r in range(n):

        # Calculate local loss, activation gradient,
        # and output-head parameter gradients.
        losses[r], output_grads[r], head_grads[r] = head_loss(
            head_params[r],
            activations[r],
            targets[r]
        )

    # The head gradients are already available.
    # The complete head parameters can be discarded.
    del head_params

    # The final activations are no longer needed.
    del activations

    # ---------------------------------------------------------
    # 6. Backward pass: Transformer blocks in reverse order
    # ---------------------------------------------------------

    # Store the gradient trees produced by each block.
    block_grads = {
        unit: [None] * n
        for unit in block_units
    }

    # Start with the gradient from the output head.
    dx = output_grads

    for unit in reversed(block_units):

        # Gather this block's parameters again.
        # This is necessary because full parameters were
        # discarded after their forward computation.
        block_params = gather_unit(unit)

        for r in range(n):

            # Backpropagate through the local block.
            dx[r], block_grads[unit][r] = block_backward(
                block_params[r],
                block_caches[unit][r],
                dx[r]
            )

        # Discard the gathered block parameters.
        del block_params

    # ---------------------------------------------------------
    # 7. Backward pass: embedding gradients
    # ---------------------------------------------------------

    # Embedding backward does not require the embedding weights,
    # so no additional all-gather is performed.
    embed_grads = [
        embed_backward(
            tokens[r],
            dx[r],
            start=0
        )
        for r in range(n)
    ]

    # ---------------------------------------------------------
    # 8. Organize gradients by model unit
    # ---------------------------------------------------------

    unit_grads = {
        "embed": embed_grads
    }

    # Add Transformer block gradients.
    for unit in block_units:
        unit_grads[unit] = block_grads[unit]

    # Add output-head gradients.
    unit_grads["head"] = head_grads

    # ---------------------------------------------------------
    # 9. Gradient synchronization using reduce-scatter
    # ---------------------------------------------------------

    # One gradient-shard dictionary for each rank.
    sharded_grads = [
        {}
        for _ in range(n)
    ]

    for unit in UNITS:

        # Each rank flattens the gradients of this unit.
        local_vectors = [
            np.asarray(
                flatten(unit_grads[r][r] if False else unit_grads[unit][r]),
                dtype=float
            ).reshape(-1)
            for r in range(n)
        ]

        # Determine the shard size for this unit.
        shard_size = states[0]["params"][unit].size

        # Every gradient vector must have the same length
        # as the original, unpadded unit.
        for r in range(n):

            if local_vectors[r].size != unit_sizes[unit]:
                raise ValueError(
                    f"Gradient size mismatch for unit '{unit}'."
                )

        # Pad every gradient to exactly n * shard_size.
        padded_vectors = [
            np.pad(
                vector,
                (0, n * shard_size - vector.size),
                mode="constant"
            )
            for vector in local_vectors
        ]

        # Ring reduce-scatter.
        reduced_shards = comm.reduce_scatter(
            padded_vectors,
            axis=0
        )

        # Each rank keeps its own reduced gradient shard.
        # Divide by n to obtain the mean gradient.
        for r in range(n):

            sharded_grads[r][unit] = (
                reduced_shards[r] / n
            )

    # ---------------------------------------------------------
    # 10. Sharded Adam update
    # ---------------------------------------------------------

    # Every rank updates only its own parameter and
    # optimizer-state shards.
    for r in range(n):

        adam_step(
            states[r],
            sharded_grads[r],
            lr
        )

    # ---------------------------------------------------------
    # 11. Return mean loss across ranks
    # ---------------------------------------------------------

    return float(np.mean(losses))

# Step 7 - tp_shard
def tp_shard(params, n):
    """
    Split Transformer parameters across n ranks for tensor parallelism.

    The weights specified in TP_SPLIT are divided into n equal,
    consecutive pieces along their designated axes.

    Column-wise splitting (axis=1):
        wq, wk, wv, w1

    Row-wise splitting (axis=0):
        wo, w2

    All other parameters, including embeddings, LayerNorm
    parameters, and the output head, are copied in full.

    Parameters
    ----------
    params : dict
        Complete model parameter dictionary organized by units.

    n : int
        Number of tensor-parallel ranks.

    Returns
    -------
    list[dict]
        A list of n parameter dictionaries. Each dictionary
        preserves the original unit and parameter ordering.
        Every parameter array is an independent copy.
    """

    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError("Number of ranks must be a positive integer.")

    n = int(n)

    # Create one parameter dictionary for each rank.
    ranks = [{} for _ in range(n)]

    # Process every model unit in its original order.
    for unit in params:

        # Process every parameter in the unit.
        for name, value in params[unit].items():

            array = np.asarray(value)

            # Only the specified Transformer block weights
            # are split across tensor-parallel ranks.
            if unit.startswith("block") and name in TP_SPLIT:

                axis = TP_SPLIT[name]

                if array.shape[axis] % n != 0:
                    raise ValueError(
                        f"Cannot divide {unit}.{name} along axis "
                        f"{axis} into {n} equal shards."
                    )

                # Split into n consecutive, equal-sized pieces.
                pieces = np.split(array, n, axis=axis)

                # Assign an independent copy to each rank.
                for r in range(n):
                    ranks[r].setdefault(unit, {})[name] = (
                        pieces[r].copy()
                    )

            else:
                # Replicate all other parameters in full.
                for r in range(n):
                    ranks[r].setdefault(unit, {})[name] = (
                        array.copy()
                    )

    return ranks

# Step 8 - TPRegion
class TPRegion:
    """
    Entry and exit operations for a tensor-parallel region,
    including their corresponding backward passes.

    Standard tensor parallelism (sp=False):
        enter()          -> Identity
        exit()           -> All-reduce
        enter_backward() -> All-reduce
        exit_backward()  -> Identity

    Sequence parallelism (sp=True):
        enter()          -> All-gather along sequence axis
        exit()           -> Reduce-scatter along sequence axis
        enter_backward() -> Reduce-scatter along sequence axis
        exit_backward()  -> All-gather along sequence axis

    Parameters
    ----------
    comm : Comm
        Communication layer shared by all simulated ranks.

    sp : bool, default=False
        Whether sequence parallelism is enabled.
    """

    def __init__(self, comm, sp=False):
        """Initialize the tensor-parallel communication region."""

        self.comm = comm
        self.sp = bool(sp)

    def enter(self, xs):
        """
        Forward operation at the beginning of a tensor-parallel region.

        Parameters
        ----------
        xs : list[np.ndarray]
            One activation array per rank.

        Returns
        -------
        list[np.ndarray]
            Activations supplied to the column-linear layer.

        Standard TP:
            Each rank already has the full activation.
            Return independent copies without communication.

        Sequence TP:
            Each rank owns a sequence shard.
            All-gather the shards along axis 1 so every rank
            receives the complete sequence.
        """

        if self.sp:
            return self.comm.all_gather(
                xs,
                axis=1
            )

        # Standard TP uses an identity operation here.
        return [
            np.array(x, copy=True)
            for x in xs
        ]

    def exit(self, partials):
        """
        Forward operation at the end of a tensor-parallel region.

        Parameters
        ----------
        partials : list[np.ndarray]
            Partial outputs from the row-linear layer.

        Returns
        -------
        list[np.ndarray]
            Fully combined or sequence-sharded outputs.

        Standard TP:
            All-reduce combines partial outputs so every rank
            receives the complete result.

        Sequence TP:
            Reduce-scatter combines partial outputs and distributes
            the resulting sequence shards across ranks.
        """

        if self.sp:
            return self.comm.reduce_scatter(
                partials,
                axis=1
            )

        return self.comm.all_reduce(partials)

    def enter_backward(self, dxs):
        """
        Backward operation corresponding to enter().

        Parameters
        ----------
        dxs : list[np.ndarray]
            Gradients with respect to each rank's enter() output.

        Returns
        -------
        list[np.ndarray]
            Gradients with respect to each rank's original input.

        Standard TP:
            All-reduce sums contributions from all tensor-parallel
            ranks.

        Sequence TP:
            Reduce-scatter distributes the summed gradients
            along the sequence dimension.
        """

        if self.sp:
            return self.comm.reduce_scatter(
                dxs,
                axis=1
            )

        return self.comm.all_reduce(dxs)

    def exit_backward(self, dys):
        """
        Backward operation corresponding to exit().

        Parameters
        ----------
        dys : list[np.ndarray]
            Gradients with respect to each rank's exit() output.

        Returns
        -------
        list[np.ndarray]
            Gradients with respect to the row-linear partial outputs.

        Standard TP:
            Identity operation with independent copies.

        Sequence TP:
            All-gather combines sequence-sharded gradients so
            every rank receives the complete sequence.
        """

        if self.sp:
            return self.comm.all_gather(
                dys,
                axis=1
            )

        return [
            np.array(dy, copy=True)
            for dy in dys
        ]

# Step 9 - tp_block_forward
def tp_block_forward(lps, xs, region):
    """
    Forward pass of one Transformer block using tensor parallelism
    and optional sequence parallelism.

    Column-parallel layers:
        Wq, Wk, Wv, W1

    Row-parallel layers:
        Wo, W2

    LayerNorm and residual connections operate on each rank's
    local sequence rows.

    Parameters
    ----------
    lps : list[dict]
        Per-rank parameter shards of one Transformer block.

    xs : list[np.ndarray]
        Per-rank input activations.

        Standard TP:
            Every rank receives the full activation (B, T, D_MODEL).

        Sequence TP:
            Every rank receives a sequence shard
            (B, T/n, D_MODEL).

    region : TPRegion
        Communication region controlling the tensor-parallel
        and sequence-parallel operations.

    Returns
    -------
    ys : list[np.ndarray]
        Per-rank Transformer block outputs.

    caches : list[dict]
        Per-rank forward caches containing:
        ln1, a, attn, om, ln2, a2, u, z.
    """

    n = len(lps)

    if n < 1 or len(xs) != n or region.comm.n != n:
        raise ValueError(
            "Parameter shards, activations, and communication "
            "ranks must have the same positive size."
        )

    # Each rank must own an equal number of attention heads.
    if N_HEADS % n != 0:
        raise ValueError(
            "Number of ranks must divide N_HEADS."
        )

    if D_MODEL % n != 0 or D_FF % n != 0:
        raise ValueError(
            "Number of ranks must divide D_MODEL and D_FF."
        )

    local_heads = N_HEADS // n

    # ---------------------------------------------------------
    # Helper: LayerNorm forward
    #
    # Reuse the project's existing forward helper so that the
    # cache format matches layer_norm_backward().
    # ---------------------------------------------------------

    ln_forward = globals().get("layer_norm_forward")

    if ln_forward is None:
        ln_forward = globals().get("layer_norm")

    if ln_forward is None:
        raise NameError(
            "The existing LayerNorm forward helper "
            "could not be found."
        )

    # ---------------------------------------------------------
    # Helper: Split a rank's local hidden dimension into heads.
    #
    # Shape:
    #     (B, T, D_MODEL/n)
    #          ->
    #     (B, N_HEADS/n, T, HEAD_DIM)
    # ---------------------------------------------------------

    def split_local_heads(x):
        B, T, D = x.shape

        if D != local_heads * HEAD_DIM:
            raise ValueError(
                "Unexpected local attention dimension."
            )

        return x.reshape(
            B, T, local_heads, HEAD_DIM
        ).transpose(0, 2, 1, 3)

    # ---------------------------------------------------------
    # Helper: Merge locally computed attention heads.
    #
    # Shape:
    #     (B, N_HEADS/n, T, HEAD_DIM)
    #          ->
    #     (B, T, D_MODEL/n)
    # ---------------------------------------------------------

    def merge_local_heads(x):
        B, H, T, HD = x.shape

        return x.transpose(
            0, 2, 1, 3
        ).reshape(
            B, T, H * HD
        )

    # ---------------------------------------------------------
    # 1. First LayerNorm
    #
    # h1 = LN1(x)
    #
    # LayerNorm operates on each rank's local sequence rows.
    # ---------------------------------------------------------

    h1_list = []
    ln1_caches = []

    for r in range(n):

        h1, ln1_cache = ln_forward(
            xs[r],
            lps[r]["ln1_g"],
            lps[r]["ln1_b"]
        )

        h1_list.append(h1)
        ln1_caches.append(ln1_cache)

    # ---------------------------------------------------------
    # 2. Enter the first tensor-parallel region
    #
    # Standard TP:
    #     Copy the full activation.
    #
    # Sequence TP:
    #     All-gather sequence shards along axis 1.
    # ---------------------------------------------------------

    a_list = region.enter(h1_list)

    # ---------------------------------------------------------
    # 3. Column-parallel Q, K and V projections
    #
    # q = a @ Wq[r]
    # k = a @ Wk[r]
    # v = a @ Wv[r]
    #
    # Every rank computes only its assigned output columns.
    # ---------------------------------------------------------

    o_heads_list = []
    attn_caches = []

    for r in range(n):

        q = a_list[r] @ lps[r]["wq"]
        k = a_list[r] @ lps[r]["wk"]
        v = a_list[r] @ lps[r]["wv"]

        # Split the local projection outputs into local heads.
        q_heads = split_local_heads(q)
        k_heads = split_local_heads(k)
        v_heads = split_local_heads(v)

        # Perform causal attention using only this rank's heads.
        o_heads, attn_cache = causal_attention(
            q_heads,
            k_heads,
            v_heads
        )

        o_heads_list.append(o_heads)
        attn_caches.append(attn_cache)

    # ---------------------------------------------------------
    # 4. Merge locally computed attention heads
    #
    # om[r] has shape (B, T, D_MODEL/n).
    # ---------------------------------------------------------

    om_list = [
        merge_local_heads(o_heads)
        for o_heads in o_heads_list
    ]

    # ---------------------------------------------------------
    # 5. Row-parallel attention output projection
    #
    # partial[r] = om[r] @ Wo[r]
    #
    # Each rank produces a partial full-hidden-dimension result.
    # region.exit combines those partial results.
    # ---------------------------------------------------------

    attention_partials = [
        om_list[r] @ lps[r]["wo"]
        for r in range(n)
    ]

    attention_outputs = region.exit(
        attention_partials
    )

    # First residual connection.
    x2_list = [
        xs[r] + attention_outputs[r]
        for r in range(n)
    ]

    # ---------------------------------------------------------
    # 6. Second LayerNorm
    #
    # h2 = LN2(x2)
    # ---------------------------------------------------------

    h2_list = []
    ln2_caches = []

    for r in range(n):

        h2, ln2_cache = ln_forward(
            x2_list[r],
            lps[r]["ln2_g"],
            lps[r]["ln2_b"]
        )

        h2_list.append(h2)
        ln2_caches.append(ln2_cache)

    # ---------------------------------------------------------
    # 7. Enter the second tensor-parallel region
    #
    # Sequence TP gathers sequence shards again.
    # ---------------------------------------------------------

    a2_list = region.enter(
        h2_list
    )

    # ---------------------------------------------------------
    # 8. Column-parallel first MLP layer
    #
    # u[r] = a2[r] @ W1[r]
    # z[r] = GELU(u[r])
    # ---------------------------------------------------------

    u_list = []
    z_list = []

    for r in range(n):

        u = a2_list[r] @ lps[r]["w1"]

        # GELU activation.
        z = gelu(u)

        u_list.append(u)
        z_list.append(z)

    # ---------------------------------------------------------
    # 9. Row-parallel second MLP layer
    #
    # partial[r] = z[r] @ W2[r]
    #
    # region.exit combines the partial outputs.
    # ---------------------------------------------------------

    mlp_partials = [
        z_list[r] @ lps[r]["w2"]
        for r in range(n)
    ]

    mlp_outputs = region.exit(
        mlp_partials
    )

    # Second residual connection.
    ys = [
        x2_list[r] + mlp_outputs[r]
        for r in range(n)
    ]

    # ---------------------------------------------------------
    # 10. Construct caches for the corresponding backward pass
    #
    # Preserve the exact cache keys required by the exercise.
    # ---------------------------------------------------------

    caches = []

    for r in range(n):

        caches.append({
            "ln1": ln1_caches[r],
            "a": a_list[r],
            "attn": attn_caches[r],
            "om": om_list[r],
            "ln2": ln2_caches[r],
            "a2": a2_list[r],
            "u": u_list[r],
            "z": z_list[r],
        })

    return ys, caches

# Step 10 - tp_block_backward
def tp_block_backward(lps, caches, dys, region):
    """
    Backward pass of one tensor-parallel Transformer block,
    supporting both standard tensor parallelism and sequence
    parallelism.

    Backward computation:

        1. Backpropagate through the second MLP projection.
        2. Backpropagate through GELU and the first MLP projection.
        3. Apply enter_backward() and LayerNorm 2 backward.
        4. Backpropagate through the attention output projection.
        5. Backpropagate through causal multi-head attention.
        6. Backpropagate through Q, K and V projections.
        7. Apply enter_backward() and LayerNorm 1 backward.
        8. Accumulate gradients through residual connections.

    Parameters
    ----------
    lps : list[dict]
        Tensor-parallel parameter shards, one per rank.

    caches : list[dict]
        Forward-pass caches from tp_block_forward().
        Required keys:
            ln1, a, attn, om, ln2, a2, u, z.

    dys : list[np.ndarray]
        Gradients with respect to each rank's block output.

    region : TPRegion
        Tensor-parallel communication region.

    Returns
    -------
    dxs : list[np.ndarray]
        Per-rank gradients with respect to the block inputs.

    grads : list[dict]
        Per-rank parameter gradients, preserving the same
        keys, shapes, and ordering as lps.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs and determine local head dimensions
    # ---------------------------------------------------------

    n = len(lps)

    if n < 1 or len(caches) != n or len(dys) != n:
        raise ValueError(
            "lps, caches, and dys must contain one entry per rank."
        )

    if region.comm.n != n:
        raise ValueError(
            "The number of communication ranks must match lps."
        )

    if N_HEADS % n != 0:
        raise ValueError(
            "Number of ranks must divide N_HEADS."
        )

    local_heads = N_HEADS // n
    local_dim = local_heads * HEAD_DIM

    # ---------------------------------------------------------
    # 2. Local head-layout conversion helpers
    #
    # Each rank owns only N_HEADS / n attention heads.
    # ---------------------------------------------------------

    def split_local_heads(x):
        """
        Convert local model layout:
            (B, T, local_dim)

        Into local attention layout:
            (B, local_heads, T, HEAD_DIM).
        """

        B, T, D = x.shape

        if D != local_dim:
            raise ValueError(
                f"Expected local dimension {local_dim}, received {D}."
            )

        return x.reshape(
            B, T, local_heads, HEAD_DIM
        ).transpose(0, 2, 1, 3)

    def merge_local_heads(x):
        """
        Convert local attention layout:
            (B, local_heads, T, HEAD_DIM)

        Into local model layout:
            (B, T, local_dim).
        """

        B, H, T, HD = x.shape

        return x.transpose(
            0, 2, 1, 3
        ).reshape(
            B, T, H * HD
        )

    # ---------------------------------------------------------
    # 3. Backward through the second region's exit
    #
    # Forward:
    #     partial = z @ W2
    #     y = x2 + region.exit(partial)
    #
    # Backward:
    #     exit_backward() produces the gradient with respect
    #     to each rank's local MLP partial output.
    # ---------------------------------------------------------

    mlp_dys = region.exit_backward(dys)

    # ---------------------------------------------------------
    # 4. Backward through the second MLP projection and GELU
    #
    # Forward:
    #     u = a2 @ W1
    #     z = GELU(u)
    #     partial = z @ W2
    # ---------------------------------------------------------

    dw2_list = []
    dw1_list = []
    da2_partials = []

    for r in range(n):

        lp = lps[r]
        cache = caches[r]

        # Cached forward activations.
        a2 = cache["a2"]
        u = cache["u"]
        z = cache["z"]

        # Gradient with respect to W2.
        dw2 = np.einsum(
            "bti,btj->ij",
            z,
            mlp_dys[r]
        )

        # Gradient with respect to z.
        dz = mlp_dys[r] @ lp["w2"].T

        # Backward through GELU.
        du = gelu_backward(
            u,
            dz
        )

        # Gradient with respect to W1.
        dw1 = np.einsum(
            "bti,btj->ij",
            a2,
            du
        )

        # Partial gradient with respect to the MLP input.
        da2_partial = du @ lp["w1"].T

        dw2_list.append(dw2)
        dw1_list.append(dw1)
        da2_partials.append(da2_partial)

    # ---------------------------------------------------------
    # 5. Backward through the second region's entry
    #
    # This combines the partial gradients from W1.
    #
    # Standard TP:
    #     All-reduce.
    #
    # Sequence TP:
    #     Reduce-scatter along sequence axis.
    # ---------------------------------------------------------

    dh2s = region.enter_backward(
        da2_partials
    )

    # ---------------------------------------------------------
    # 6. LayerNorm 2 backward and second residual connection
    #
    # Forward:
    #     h2 = LN2(x2)
    #     y = x2 + ...
    #
    # Therefore:
    #     dx2 = dys + gradient_from_LN2
    # ---------------------------------------------------------

    dx2s = []

    dln2_g_list = []
    dln2_b_list = []

    for r in range(n):

        dx2_ln, dln2_g, dln2_b = layer_norm_backward(
            caches[r]["ln2"],
            dh2s[r]
        )

        # Add the direct residual gradient.
        dx2 = dys[r] + dx2_ln

        dx2s.append(dx2)

        dln2_g_list.append(dln2_g)
        dln2_b_list.append(dln2_b)

    # ---------------------------------------------------------
    # 7. Backward through the first region's exit
    #
    # Forward:
    #     partial = om @ Wo
    #     x2 = x + region.exit(partial)
    #
    # Backward:
    #     exit_backward() returns the gradient with respect
    #     to each rank's attention partial output.
    # ---------------------------------------------------------

    attention_dys = region.exit_backward(
        dx2s
    )

    # ---------------------------------------------------------
    # 8. Backward through attention output projection Wo
    #
    # Forward:
    #     partial = om @ Wo
    # ---------------------------------------------------------

    dwo_list = []
    dom_list = []

    for r in range(n):

        om = caches[r]["om"]
        dy_attn = attention_dys[r]

        # Gradient with respect to this rank's Wo shard.
        dwo = np.einsum(
            "bti,btj->ij",
            om,
            dy_attn
        )

        # Gradient with respect to local attention output.
        dom = dy_attn @ lps[r]["wo"].T

        dwo_list.append(dwo)
        dom_list.append(dom)

    # ---------------------------------------------------------
    # 9. Backward through causal multi-head attention
    #
    # causal_attention_backward expects head layout:
    #     (B, local_heads, T, HEAD_DIM)
    # ---------------------------------------------------------

    dq_list = []
    dk_list = []
    dv_list = []

    for r in range(n):

        # Convert the gradient into local head layout.
        dom_heads = split_local_heads(
            dom_list[r]
        )

        # Backpropagate through the local attention heads.
        dq_heads, dk_heads, dv_heads = (
            causal_attention_backward(
                caches[r]["attn"],
                dom_heads
            )
        )

        # Convert gradients back to local model layout.
        dq = merge_local_heads(dq_heads)
        dk = merge_local_heads(dk_heads)
        dv = merge_local_heads(dv_heads)

        dq_list.append(dq)
        dk_list.append(dk)
        dv_list.append(dv)

    # ---------------------------------------------------------
    # 10. Backward through Q, K and V projections
    #
    # Forward:
    #     q = a @ Wq
    #     k = a @ Wk
    #     v = a @ Wv
    # ---------------------------------------------------------

    dwq_list = []
    dwk_list = []
    dwv_list = []

    da_partials = []

    for r in range(n):

        lp = lps[r]

        # Cached input to the column-parallel projections.
        a = caches[r]["a"]

        dq = dq_list[r]
        dk = dk_list[r]
        dv = dv_list[r]

        # Parameter gradients.
        dwq = np.einsum(
            "bti,btj->ij",
            a,
            dq
        )

        dwk = np.einsum(
            "bti,btj->ij",
            a,
            dk
        )

        dwv = np.einsum(
            "bti,btj->ij",
            a,
            dv
        )

        # Each rank calculates its partial gradient with
        # respect to the common input of Q, K and V.
        da_partial = (
            dq @ lp["wq"].T
            + dk @ lp["wk"].T
            + dv @ lp["wv"].T
        )

        dwq_list.append(dwq)
        dwk_list.append(dwk)
        dwv_list.append(dwv)

        da_partials.append(da_partial)

    # ---------------------------------------------------------
    # 11. Backward through the first region's entry
    #
    # Standard TP:
    #     All-reduce the partial input gradients.
    #
    # Sequence TP:
    #     Reduce-scatter along sequence axis.
    # ---------------------------------------------------------

    dh1s = region.enter_backward(
        da_partials
    )

    # ---------------------------------------------------------
    # 12. LayerNorm 1 backward and first residual connection
    #
    # Forward:
    #     h1 = LN1(x)
    #     x2 = x + ...
    #
    # Therefore:
    #     dx = dx2 + gradient_from_LN1
    # ---------------------------------------------------------

    dxs = []

    dln1_g_list = []
    dln1_b_list = []

    for r in range(n):

        dx_ln1, dln1_g, dln1_b = layer_norm_backward(
            caches[r]["ln1"],
            dh1s[r]
        )

        # Combine both residual-gradient paths.
        dx = dx2s[r] + dx_ln1

        dxs.append(dx)

        dln1_g_list.append(dln1_g)
        dln1_b_list.append(dln1_b)

    # ---------------------------------------------------------
    # 13. Assemble per-rank parameter gradients
    #
    # Preserve exactly the same keys and insertion order
    # as the corresponding rank's parameter dictionary.
    # ---------------------------------------------------------

    grads = []

    for r in range(n):

        grads_by_name = {
            "ln1_g": dln1_g_list[r],
            "ln1_b": dln1_b_list[r],
            "wq": dwq_list[r],
            "wk": dwk_list[r],
            "wv": dwv_list[r],
            "wo": dwo_list[r],
            "ln2_g": dln2_g_list[r],
            "ln2_b": dln2_b_list[r],
            "w1": dw1_list[r],
            "w2": dw2_list[r],
        }

        rank_grads = {
            name: grads_by_name[name]
            for name in lps[r]
        }

        grads.append(rank_grads)

    return dxs, grads

# Step 11 - ContextParallelBlock
class ContextParallelBlock:
    """
    One Transformer block with context parallelism.

    The sequence is divided across n ranks. Each rank stores
    a complete copy of the block parameters but processes
    only its own sequence segment.

    Forward:
        1. Apply LayerNorm to local sequence tokens.
        2. Compute local Q, K and V projections.
        3. All-gather K and V across all ranks.
        4. Compute globally causal attention for local queries.
        5. Apply attention output projection and residual.
        6. Apply the MLP and its residual connection.

    Backward:
        1. Backpropagate through the MLP and residual.
        2. Backpropagate through the attention output projection.
        3. Compute local Q and global K/V gradients.
        4. Reduce-scatter K and V gradients.
        5. Backpropagate through projections and LayerNorm.

    Parameters
    ----------
    comm : Comm
        Communication layer containing n simulated ranks.
    """

    def __init__(self, comm):
        self.comm = comm
        self.n = comm.n

    def _layer_norm_forward(self, x, gamma, beta):
        """
        Call the existing LayerNorm forward implementation.
        Returns normalized activations and its backward cache.
        """

        forward_fn = globals().get("layer_norm_forward")

        if forward_fn is None:
            forward_fn = globals().get("layer_norm")

        if forward_fn is None:
            raise NameError(
                "LayerNorm forward helper was not found."
            )

        return forward_fn(x, gamma, beta)

    def _global_causal_attention(self, q, k, v, offset):
        """
        Compute causal attention for local queries against
        keys and values from the complete sequence.

        Unlike ordinary causal_attention(), this method supports
        an explicit global query offset.

        Parameters
        ----------
        q : np.ndarray
            Local queries:
            (B, N_HEADS, T_LOCAL, HEAD_DIM).

        k : np.ndarray
            Global keys:
            (B, N_HEADS, T_TOTAL, HEAD_DIM).

        v : np.ndarray
            Global values:
            (B, N_HEADS, T_TOTAL, HEAD_DIM).

        offset : int
            Global starting position of this rank's queries.

        Returns
        -------
        out : np.ndarray
            Local attention output.

        cache : tuple
            Cache compatible with causal_attention_backward():
            (q, k, v, attention_weights).
        """

        B, H, T_LOCAL, D = q.shape
        T_TOTAL = k.shape[2]

        # Scaled dot-product attention scores.
        scores = np.matmul(
            q,
            np.swapaxes(k, -1, -2)
        ) / np.sqrt(D)

        # Determine the global positions of queries and keys.
        query_positions = offset + np.arange(T_LOCAL)
        key_positions = np.arange(T_TOTAL)

        # A query can attend only to keys at or before
        # its global sequence position.
        causal_mask = (
            key_positions[None, :]
            > query_positions[:, None]
        )

        # Apply the global causal mask.
        scores = np.where(
            causal_mask[None, None, :, :],
            -1e9,
            scores
        )

        # Numerically stable softmax.
        scores = scores - np.max(
            scores,
            axis=-1,
            keepdims=True
        )

        exp_scores = np.exp(scores)

        attention_weights = exp_scores / np.sum(
            exp_scores,
            axis=-1,
            keepdims=True
        )

        # Weighted sum of global values.
        out = np.matmul(
            attention_weights,
            v
        )

        # Preserve the cache layout expected by the
        # existing causal_attention_backward() function.
        cache = (
            q,
            k,
            v,
            attention_weights
        )

        return out, cache

    def forward(self, lps, xs):
        """
        Context-parallel forward pass.

        Each rank processes its own sequence chunk while
        gathering global keys and values for attention.

        Returns
        -------
        ys : list[np.ndarray]
            Local Transformer block outputs.

        caches : list[dict]
            Per-rank backward caches.
        """

        n = self.n

        if len(lps) != n or len(xs) != n:
            raise ValueError(
                "lps and xs must contain one entry per rank."
            )

        if n < 1:
            raise ValueError("At least one rank is required.")

        # All ranks must have identical local activation shapes.
        local_t = xs[0].shape[1]

        if any(x.shape != xs[0].shape for x in xs):
            raise ValueError(
                "All ranks must have identical activation shapes."
            )

        total_t = local_t * n

        # -----------------------------------------------------
        # 1. First LayerNorm and local Q, K, V projections
        # -----------------------------------------------------

        h1_list = []
        ln1_caches = []

        q_list = []
        k_list = []
        v_list = []

        for r in range(n):

            lp = lps[r]

            h1, ln1_cache = self._layer_norm_forward(
                xs[r],
                lp["ln1_g"],
                lp["ln1_b"]
            )

            h1_list.append(h1)
            ln1_caches.append(ln1_cache)

            # Compute local projections.
            q = h1 @ lp["wq"]
            k = h1 @ lp["wk"]
            v = h1 @ lp["wv"]

            # Convert to attention head layout.
            q_list.append(split_heads(q))
            k_list.append(split_heads(k))
            v_list.append(split_heads(v))

        # -----------------------------------------------------
        # 2. Gather global keys and values
        #
        # Head layout:
        # (B, N_HEADS, T_LOCAL, HEAD_DIM)
        #
        # Axis 2 is the sequence dimension.
        # -----------------------------------------------------

        full_keys = self.comm.all_gather(
            k_list,
            axis=2
        )

        full_values = self.comm.all_gather(
            v_list,
            axis=2
        )

        # -----------------------------------------------------
        # 3. Global causal attention
        #
        # Rank r's local queries begin at position:
        # r * T_LOCAL.
        # -----------------------------------------------------

        attn_outputs = []
        attn_caches = []

        for r in range(n):

            offset = r * local_t

            attn_out, attn_cache = (
                self._global_causal_attention(
                    q_list[r],
                    full_keys[r],
                    full_values[r],
                    offset
                )
            )

            attn_outputs.append(attn_out)
            attn_caches.append(attn_cache)

        # -----------------------------------------------------
        # 4. Merge attention heads and apply output projection
        # -----------------------------------------------------

        om_list = [
            merge_heads(attn_out)
            for attn_out in attn_outputs
        ]

        x2_list = []

        for r in range(n):

            attention_output = (
                om_list[r] @ lps[r]["wo"]
            )

            # First residual connection.
            x2 = xs[r] + attention_output

            x2_list.append(x2)

        # -----------------------------------------------------
        # 5. Second LayerNorm and MLP
        # -----------------------------------------------------

        ys = []
        caches = []

        for r in range(n):

            lp = lps[r]

            h2, ln2_cache = self._layer_norm_forward(
                x2_list[r],
                lp["ln2_g"],
                lp["ln2_b"]
            )

            u = h2 @ lp["w1"]

            z = gelu(u)

            mlp_output = z @ lp["w2"]

            # Second residual connection.
            y = x2_list[r] + mlp_output

            ys.append(y)

            # Store activations required by backward().
            caches.append({
                "ln1": ln1_caches[r],
                "ln2": ln2_cache,
                "h1": h1_list[r],
                "h2": h2,
                "attn": attn_caches[r],
                "om": om_list[r],
                "u": u,
                "z": z,
                "x2": x2_list[r],
            })

        return ys, caches

    def backward(self, lps, caches, dys):
        """
        Context-parallel backward pass.

        Key and value gradients are accumulated across all
        query ranks through two reduce-scatter operations.

        Returns
        -------
        dxs : list[np.ndarray]
            Gradients with respect to local input chunks.

        grads : list[dict]
            Per-rank parameter gradients.
        """

        n = self.n

        if len(lps) != n or len(caches) != n or len(dys) != n:
            raise ValueError(
                "lps, caches, and dys must contain one entry per rank."
            )

        # -----------------------------------------------------
        # 1. MLP backward pass
        # -----------------------------------------------------

        dx2_list = []

        dw1_list = []
        dw2_list = []

        dh2_list = []

        for r in range(n):

            lp = lps[r]
            cache = caches[r]
            dy = dys[r]

            # Residual gradient.
            dx2 = dy.copy()

            # W2 gradient.
            dw2 = np.einsum(
                "bti,btj->ij",
                cache["z"],
                dy
            )

            # Backward through W2 and GELU.
            dz = dy @ lp["w2"].T

            du = gelu_backward(
                cache["u"],
                dz
            )

            # W1 gradient.
            dw1 = np.einsum(
                "bti,btj->ij",
                cache["h2"],
                du
            )

            # Gradient with respect to h2.
            dh2 = du @ lp["w1"].T

            dx2_list.append(dx2)
            dw1_list.append(dw1)
            dw2_list.append(dw2)
            dh2_list.append(dh2)

        # -----------------------------------------------------
        # 2. LayerNorm 2 backward
        # -----------------------------------------------------

        dx2_total = []

        dln2_g_list = []
        dln2_b_list = []

        for r in range(n):

            dx_ln2, dln2_g, dln2_b = layer_norm_backward(
                caches[r]["ln2"],
                dh2_list[r]
            )

            dx2_total.append(
                dx2_list[r] + dx_ln2
            )

            dln2_g_list.append(dln2_g)
            dln2_b_list.append(dln2_b)

        # -----------------------------------------------------
        # 3. Attention output projection backward
        # -----------------------------------------------------

        dwo_list = []
        dom_list = []

        for r in range(n):

            dwo = np.einsum(
                "bti,btj->ij",
                caches[r]["om"],
                dx2_total[r]
            )

            dom = dx2_total[r] @ lps[r]["wo"].T

            dwo_list.append(dwo)
            dom_list.append(dom)

        # -----------------------------------------------------
        # 4. Global causal attention backward
        #
        # dq: local-query gradient.
        # dk, dv: gradients for the complete sequence.
        # -----------------------------------------------------

        dq_list = []
        dk_list = []
        dv_list = []

        for r in range(n):

            dom_heads = split_heads(dom_list[r])

            dq, dk, dv = causal_attention_backward(
                caches[r]["attn"],
                dom_heads
            )

            dq_list.append(dq)
            dk_list.append(dk)
            dv_list.append(dv)

        # -----------------------------------------------------
        # 5. Reduce-scatter global K and V gradients
        #
        # Each rank receives the sum of gradients for its
        # own local sequence positions.
        # -----------------------------------------------------

        local_dk = self.comm.reduce_scatter(
            dk_list,
            axis=2
        )

        local_dv = self.comm.reduce_scatter(
            dv_list,
            axis=2
        )

        # -----------------------------------------------------
        # 6. Q, K and V projection backward
        # -----------------------------------------------------

        dwq_list = []
        dwk_list = []
        dwv_list = []

        dh1_list = []

        for r in range(n):

            lp = lps[r]
            h1 = caches[r]["h1"]

            # Local query gradients.
            dq = merge_heads(dq_list[r])

            # Reduced local key and value gradients.
            dk = merge_heads(local_dk[r])
            dv = merge_heads(local_dv[r])

            # Projection parameter gradients.
            dwq = np.einsum(
                "bti,btj->ij",
                h1,
                dq
            )

            dwk = np.einsum(
                "bti,btj->ij",
                h1,
                dk
            )

            dwv = np.einsum(
                "bti,btj->ij",
                h1,
                dv
            )

            # Gradient with respect to LayerNorm output.
            dh1 = (
                dq @ lp["wq"].T
                + dk @ lp["wk"].T
                + dv @ lp["wv"].T
            )

            dwq_list.append(dwq)
            dwk_list.append(dwk)
            dwv_list.append(dwv)
            dh1_list.append(dh1)

        # -----------------------------------------------------
        # 7. LayerNorm 1 backward and residual connection
        # -----------------------------------------------------

        dxs = []

        dln1_g_list = []
        dln1_b_list = []

        for r in range(n):

            dx_ln1, dln1_g, dln1_b = layer_norm_backward(
                caches[r]["ln1"],
                dh1_list[r]
            )

            # Combine attention and residual gradients.
            dx = dx_ln1 + dx2_total[r]

            dxs.append(dx)

            dln1_g_list.append(dln1_g)
            dln1_b_list.append(dln1_b)

        # -----------------------------------------------------
        # 8. Collect parameter gradients
        # -----------------------------------------------------

        grads = []

        for r in range(n):

            grads_by_name = {
                "ln1_g": dln1_g_list[r],
                "ln1_b": dln1_b_list[r],
                "wq": dwq_list[r],
                "wk": dwk_list[r],
                "wv": dwv_list[r],
                "wo": dwo_list[r],
                "ln2_g": dln2_g_list[r],
                "ln2_b": dln2_b_list[r],
                "w1": dw1_list[r],
                "w2": dw2_list[r],
            }

            # Preserve the exact parameter key ordering.
            grads.append({
                name: grads_by_name[name]
                for name in lps[r]
            })

        return dxs, grads

# Step 12 - split_model_step
def split_model_step(states, tokens, targets, comm, lr, layout):
    """
    Perform one complete Transformer training step under
    tensor parallelism, tensor + sequence parallelism,
    or context parallelism.

    Supported layouts:
        "tp"    : Tensor Parallelism.
        "tp_sp" : Tensor Parallelism + Sequence Parallelism.
        "cp"    : Context Parallelism.

    All ranks process the same original batch.

    For TP:
        - Every rank processes the full sequence.
        - Transformer weights are tensor-sharded.
        - Standard TPRegion communication is used.
        - Replicated parameters already have identical gradients.
        - No additional gradient all-reduce is required.

    For TP + SP:
        - The sequence is divided across ranks.
        - TPRegion with sequence parallelism is used.
        - Replicated parameter gradients are synchronized
          through one bucketed all-reduce.

    For CP:
        - The sequence is divided across ranks.
        - ContextParallelBlock performs global K/V communication.
        - All parameter gradients are synchronized through
          one bucketed all-reduce.

    Parameters
    ----------
    states : list[dict]
        Per-rank Adam states. Each state contains its own
        parameter tree under "params".

    tokens : np.ndarray
        Input token IDs with shape (B, T).

    targets : np.ndarray
        Next-token target IDs with shape (B, T).

    comm : Comm
        Communication layer shared by all ranks.

    lr : float
        Adam learning rate.

    layout : str
        One of "tp", "tp_sp", or "cp".

    Returns
    -------
    float
        Mean loss across all ranks.
    """

    # ---------------------------------------------------------
    # 1. Validate the layout and rank configuration
    # ---------------------------------------------------------

    if layout not in ("tp", "tp_sp", "cp"):
        raise ValueError(
            "layout must be 'tp', 'tp_sp', or 'cp'."
        )

    n = comm.n

    if len(states) != n:
        raise ValueError(
            "The number of Adam states must equal comm.n."
        )

    if n < 1:
        raise ValueError("At least one rank is required.")

    tokens = np.asarray(tokens)
    targets = np.asarray(targets)

    if tokens.shape != targets.shape:
        raise ValueError(
            "tokens and targets must have identical shapes."
        )

    if tokens.ndim != 2:
        raise ValueError(
            "tokens and targets must have shape (B, T)."
        )

    B, T = tokens.shape

    # Retrieve the original model unit ordering.
    units = list(states[0]["params"])

    # Ensure that every rank has the same model units.
    for r in range(n):
        if list(states[r]["params"]) != units:
            raise ValueError(
                "All ranks must have the same parameter units."
            )

    block_units = [
        unit for unit in units
        if unit.startswith("block")
    ]

    # ---------------------------------------------------------
    # 2. Prepare local token and target batches
    #
    # TP:
    #     Every rank processes all sequence positions.
    #
    # TP + SP and CP:
    #     Every rank processes its own sequence chunk.
    # ---------------------------------------------------------

    local_tokens = []
    local_targets = []
    starts = []

    if layout == "tp":

        for r in range(n):
            local_tokens.append(tokens)
            local_targets.append(targets)
            starts.append(0)

    else:

        if T % n != 0:
            raise ValueError(
                "Sequence length must be divisible by the "
                "number of ranks for tp_sp and cp."
            )

        local_t = T // n

        for r in range(n):

            start = r * local_t
            end = start + local_t

            local_tokens.append(
                tokens[:, start:end]
            )

            local_targets.append(
                targets[:, start:end]
            )

            starts.append(start)

    # ---------------------------------------------------------
    # 3. Initialize the appropriate parallel communication
    # ---------------------------------------------------------

    if layout == "tp":

        region = TPRegion(
            comm,
            sp=False
        )

        cp_block = None

    elif layout == "tp_sp":

        region = TPRegion(
            comm,
            sp=True
        )

        cp_block = None

    else:

        region = None

        cp_block = ContextParallelBlock(
            comm
        )

    # ---------------------------------------------------------
    # 4. Embedding forward pass
    #
    # Each rank uses its own embedding parameters.
    # Positional embeddings use the correct global offset.
    # ---------------------------------------------------------

    activations = []

    for r in range(n):

        x = embed_forward(
            states[r]["params"]["embed"],
            local_tokens[r],
            start=starts[r]
        )

        activations.append(x)

    # ---------------------------------------------------------
    # 5. Transformer blocks forward pass
    #
    # Save every block's cache for reverse-order
    # backpropagation.
    # ---------------------------------------------------------

    block_caches = {}

    for unit in block_units:

        # Gather each rank's local parameter shard or
        # full parameter copy for the current block.
        lps = [
            states[r]["params"][unit]
            for r in range(n)
        ]

        if layout == "cp":

            # Context Parallelism.
            activations, caches = cp_block.forward(
                lps,
                activations
            )

        else:

            # Tensor Parallelism or Tensor + Sequence Parallelism.
            activations, caches = tp_block_forward(
                lps,
                activations,
                region
            )

        block_caches[unit] = caches

    # ---------------------------------------------------------
    # 6. Output head and local loss
    #
    # TP:
    #     Every rank processes the full sequence.
    #     scale = 1.
    #
    # TP + SP / CP:
    #     Every rank processes T/n tokens.
    #     scale = 1/n, so the local gradients are contributions
    #     to the gradient of the global mean loss.
    # ---------------------------------------------------------

    scale = 1.0 if layout == "tp" else 1.0 / n

    losses = []
    dxs = []
    head_grads = []

    for r in range(n):

        loss, dx, hp_grads = head_loss(
            states[r]["params"]["head"],
            activations[r],
            local_targets[r],
            scale=scale
        )

        losses.append(loss)
        dxs.append(dx)
        head_grads.append(hp_grads)

    # ---------------------------------------------------------
    # 7. Transformer blocks backward pass
    #
    # Process blocks in reverse order.
    # ---------------------------------------------------------

    block_grads = {}

    for unit in reversed(block_units):

        lps = [
            states[r]["params"][unit]
            for r in range(n)
        ]

        caches = block_caches[unit]

        if layout == "cp":

            # Context-parallel backward:
            # K/V gradients are reduce-scattered internally.
            dxs, grads = cp_block.backward(
                lps,
                caches,
                dxs
            )

        else:

            # Tensor-parallel backward.
            dxs, grads = tp_block_backward(
                lps,
                caches,
                dxs,
                region
            )

        block_grads[unit] = grads

    # ---------------------------------------------------------
    # 8. Embedding backward pass
    #
    # Each rank calculates gradients only for its own
    # sequence positions when sequence splitting is enabled.
    # ---------------------------------------------------------

    embed_grads = []

    for r in range(n):

        grad = embed_backward(
            local_tokens[r],
            dxs[r],
            start=starts[r]
        )

        embed_grads.append(grad)

    # ---------------------------------------------------------
    # 9. Assemble the complete per-rank gradient dictionaries
    #
    # Preserve the original unit order and parameter keys.
    # ---------------------------------------------------------

    all_grads = []

    for r in range(n):

        grads_by_unit = {
            "embed": embed_grads[r],
            "head": head_grads[r],
        }

        # Add Transformer block gradients.
        for unit in block_units:
            grads_by_unit[unit] = block_grads[unit][r]

        # Restore the original model unit ordering.
        rank_grads = {
            unit: grads_by_unit[unit]
            for unit in units
        }

        all_grads.append(rank_grads)

    # ---------------------------------------------------------
    # 10. Synchronize replicated parameter gradients
    #
    # TP:
    #     No additional all-reduce.
    #     Replicated gradients are already identical because
    #     every rank processes the same complete sequence.
    #
    # TP + SP:
    #     Synchronize embeddings, head parameters, and the
    #     replicated LayerNorm parameters.
    #     Exclude the six tensor-sharded block weights.
    #
    # CP:
    #     Synchronize every parameter because each rank only
    #     processes its own sequence positions.
    #
    # Exactly one bucketed all-reduce is performed for
    # tp_sp and cp.
    # ---------------------------------------------------------

    if layout in ("tp_sp", "cp"):

        replicated_trees = []

        for r in range(n):

            replicated_tree = {}

            for unit in units:

                selected = {}

                for name, grad in all_grads[r][unit].items():

                    # In TP + SP, exclude weights split
                    # across tensor-parallel ranks.
                    is_tp_sharded = (
                        layout == "tp_sp"
                        and unit.startswith("block")
                        and name in TP_SPLIT
                    )

                    # CP has no tensor-sharded parameters.
                    # Every parameter is replicated.
                    if not is_tp_sharded:
                        selected[name] = grad

                if selected:
                    replicated_tree[unit] = selected

            replicated_trees.append(replicated_tree)

        # Flatten the replicated gradients into one bucket
        # per rank, preserving the same tree structure.
        replicated_buckets = [
            np.asarray(
                flatten(tree),
                dtype=float
            ).reshape(-1)
            for tree in replicated_trees
        ]

        # Exactly one all-reduce for replicated gradients.
        reduced_buckets = comm.all_reduce(
            replicated_buckets
        )

        # Restore the summed gradients into their original
        # parameter trees.
        for r in range(n):

            summed_tree = unflatten(
                reduced_buckets[r],
                replicated_trees[r]
            )

            for unit, unit_grads in summed_tree.items():

                for name, grad in unit_grads.items():

                    all_grads[r][unit][name] = grad

    # ---------------------------------------------------------
    # 11. Adam update on every rank
    #
    # Every rank updates its own parameter and optimizer state.
    # ---------------------------------------------------------

    for r in range(n):

        adam_step(
            states[r],
            all_grads[r],
            lr
        )

    # ---------------------------------------------------------
    # 12. Return the mean loss across ranks
    #
    # For TP all ranks report the same full-batch loss.
    # For TP + SP and CP, averaging equal-sized local
    # sequence losses gives the complete batch loss.
    # ---------------------------------------------------------

    return float(np.mean(losses))

# Step 13 - pipeline_1f1b_step
def pipeline_1f1b_step(states, micro_batches, comm, lr):
    """
    Perform one pipeline-parallel training step using the
    one-forward-one-backward (1F1B) schedule.

    Each simulated rank represents one pipeline stage.

    Forward operations:
        F{i}: Process micro-batch i through the stage.
             The first stage runs embed_forward().
             Transformer stages run block_forward().
             The last stage runs head_loss().

    Backward operations:
        B{i}: Backpropagate micro-batch i through the stage.
             Transformer stages run block_backward().
             The first stage additionally runs embed_backward().

    Communication:
        - Forward activations are sent to the next stage.
        - Backward gradients are sent to the previous stage.
        - Each communication transfer uses comm.send().

    Schedule:
        For stage s, the warmup count is:

            w = min(p - s - 1, m)

        The stage first performs w forward operations,
        then alternates forward and backward operations,
        and finally performs its remaining backward operations.

    Parameters
    ----------
    states : list[dict]
        One Adam state per pipeline stage.
        states[s]["params"] contains the consecutive model
        units assigned to stage s.

    micro_batches : list[tuple]
        List of m (tokens, targets) pairs.
        All micro-batches have the same shape.

    comm : Comm
        Communication layer with p pipeline ranks.

    lr : float
        Adam learning rate.

    Returns
    -------
    dict
        {
            "loss": float,
            "ticks": int,
            "peak_stored": list[int],
            "order": list[list[str]]
        }

        loss:
            Mean loss across all micro-batches.

        ticks:
            Number of scheduling ticks.

        peak_stored:
            Maximum number of forward-computed micro-batches
            whose backward pass has not yet run, for each stage.

        order:
            Actual operation order for every pipeline stage.
    """

    # ---------------------------------------------------------
    # 1. Validate pipeline configuration
    # ---------------------------------------------------------

    p = comm.n
    m = len(micro_batches)

    if p < 1:
        raise ValueError("At least one pipeline stage is required.")

    if len(states) != p:
        raise ValueError(
            "The number of Adam states must equal comm.n."
        )

    if m < 1:
        raise ValueError(
            "At least one micro-batch is required."
        )

    for tokens, targets in micro_batches:
        if tokens.shape != targets.shape:
            raise ValueError(
                "Every micro-batch must have matching token "
                "and target shapes."
            )

    # ---------------------------------------------------------
    # 2. Build the 1F1B schedule independently for each stage
    #
    # F{i} represents the forward pass of micro-batch i.
    # B{i} represents the backward pass of micro-batch i.
    # ---------------------------------------------------------

    schedules = []

    for s in range(p):

        # Number of warmup forward operations for this stage.
        w = min(p - s - 1, m)

        stage_schedule = []

        # Warmup: execute the initial forward passes.
        for i in range(w):
            stage_schedule.append(("F", i))

        # Steady state: alternate forward and backward.
        for i in range(m - w):

            stage_schedule.append(("F", i + w))
            stage_schedule.append(("B", i))

        # Cooldown: execute the remaining backward passes.
        for i in range(m - w, m):
            stage_schedule.append(("B", i))

        schedules.append(stage_schedule)

    # Track the next operation for each stage.
    pointers = [0] * p

    # Record the executed operation order.
    order = [[] for _ in range(p)]

    # ---------------------------------------------------------
    # 3. Initialize gradient accumulation buffers
    #
    # Every stage accumulates gradients over all micro-batches
    # and performs exactly one Adam update at the end.
    # ---------------------------------------------------------

    grad_sums = []

    for s in range(p):

        stage_params = states[s]["params"]

        stage_grad_sum = {}

        for unit, unit_params in stage_params.items():

            stage_grad_sum[unit] = {
                name: np.zeros_like(param, dtype=float)
                for name, param in unit_params.items()
            }

        grad_sums.append(stage_grad_sum)

    def accumulate_gradients(stage, unit, gradients):
        """
        Add one micro-batch's gradients to a stage's running sum.
        """

        for name, grad in gradients.items():
            grad_sums[stage][unit][name] += grad

    # ---------------------------------------------------------
    # 4. Initialize communication buffers and forward caches
    # ---------------------------------------------------------

    # Forward activations sent from one stage to the next.
    forward_inputs = {}

    # Backward input gradients sent from one stage to the previous.
    backward_inputs = {}

    # Saved Transformer caches for each stage and micro-batch.
    forward_caches = {}

    # Head gradients generated by the final stage's forward pass.
    head_input_grads = {}

    # Store the losses of individual micro-batches.
    losses = np.zeros(m, dtype=float)

    # ---------------------------------------------------------
    # 5. Track completed operations for scheduling dependencies
    # ---------------------------------------------------------

    completed_forwards = [
        set() for _ in range(p)
    ]

    completed_backwards = [
        set() for _ in range(p)
    ]

    # Micro-batches whose forward pass has run but whose
    # backward pass has not yet run on each stage.
    in_flight = [
        set() for _ in range(p)
    ]

    peak_stored = [0] * p

    # ---------------------------------------------------------
    # 6. Forward execution for one stage and micro-batch
    # ---------------------------------------------------------

    def run_forward(stage, micro_idx):

        stage_params = states[stage]["params"]

        tokens, targets = micro_batches[micro_idx]

        # Stage 0 starts with token embeddings.
        if stage == 0:
            x = embed_forward(
                stage_params["embed"],
                tokens,
                start=0
            )

        else:
            # Other stages receive activations from the
            # immediately preceding pipeline stage.
            key = (stage, micro_idx)

            if key not in forward_inputs:
                raise RuntimeError(
                    "Forward activation is not available."
                )

            x = forward_inputs.pop(key)

        # Store caches for all Transformer blocks in this stage.
        stage_caches = {}

        # Execute the stage's units in their original order.
        for unit in stage_params:

            if unit == "embed":
                # Embedding was already computed at stage 0.
                continue

            elif unit.startswith("block"):

                x, cache = block_forward(
                    stage_params[unit],
                    x
                )

                stage_caches[unit] = cache

            elif unit == "head":

                # The output head calculates the loss and
                # its gradients for the current micro-batch.
                loss, dx, head_grads = head_loss(
                    stage_params["head"],
                    x,
                    targets,
                    scale=1.0 / m
                )

                losses[micro_idx] = float(loss)

                # Save the gradient for the backward pass.
                head_input_grads[(stage, micro_idx)] = dx

                # Accumulate output-head gradients.
                accumulate_gradients(
                    stage,
                    "head",
                    head_grads
                )

        # Keep the block caches until the corresponding
        # backward operation executes.
        forward_caches[(stage, micro_idx)] = stage_caches

        # Send activations to the next pipeline stage,
        # unless this is the final stage.
        if stage < p - 1:

            forward_inputs[(stage + 1, micro_idx)] = (
                comm.send(
                    x,
                    stage,
                    stage + 1
                )
            )

    # ---------------------------------------------------------
    # 7. Backward execution for one stage and micro-batch
    # ---------------------------------------------------------

    def run_backward(stage, micro_idx):

        stage_params = states[stage]["params"]

        tokens, targets = micro_batches[micro_idx]

        # The last stage receives its initial gradient from
        # head_loss(), which was calculated during its F pass.
        if stage == p - 1:

            key = (stage, micro_idx)

            if key not in head_input_grads:
                raise RuntimeError(
                    "Head gradient is not available."
                )

            dx = head_input_grads.pop(key)

        else:

            # Other stages receive gradients from the next stage.
            key = (stage, micro_idx)

            if key not in backward_inputs:
                raise RuntimeError(
                    "Backward gradient is not available."
                )

            dx = backward_inputs.pop(key)

        # Retrieve caches retained during the forward pass.
        caches = forward_caches.pop(
            (stage, micro_idx)
        )

        # Traverse stage units in reverse order.
        for unit in reversed(stage_params):

            if unit == "head":
                # Head gradients were already calculated by
                # head_loss() during the forward pass.
                continue

            elif unit.startswith("block"):

                dx, block_grads = block_backward(
                    stage_params[unit],
                    caches[unit],
                    dx
                )

                # Accumulate this block's parameter gradients.
                accumulate_gradients(
                    stage,
                    unit,
                    block_grads
                )

            elif unit == "embed":

                # Embedding backward pass runs only on stage 0.
                embed_grads = embed_backward(
                    tokens,
                    dx,
                    start=0
                )

                accumulate_gradients(
                    stage,
                    "embed",
                    embed_grads
                )

        # Send the input gradient to the preceding stage.
        if stage > 0:

            backward_inputs[(stage - 1, micro_idx)] = (
                comm.send(
                    dx,
                    stage,
                    stage - 1
                )
            )

    # ---------------------------------------------------------
    # 8. Execute the schedule in discrete ticks
    #
    # Each stage executes at most one operation per tick.
    #
    # Forward operations require the previous stage's
    # corresponding forward operation to have completed
    # in an earlier tick.
    #
    # Backward operations require the next stage's
    # corresponding backward operation to have completed
    # in an earlier tick.
    # ---------------------------------------------------------

    ticks = 0

    while any(
        pointers[s] < len(schedules[s])
        for s in range(p)
    ):

        # Take snapshots so that dependencies satisfied
        # during the current tick cannot be used until
        # the following tick.
        ready_forwards = [
            completed_forwards[s].copy()
            for s in range(p)
        ]

        ready_backwards = [
            completed_backwards[s].copy()
            for s in range(p)
        ]

        progress = False

        for s in range(p):

            # This stage has completed all its operations.
            if pointers[s] >= len(schedules[s]):
                continue

            operation, micro_idx = schedules[s][pointers[s]]

            # Determine whether the next operation is ready.
            if operation == "F":

                if s > 0 and micro_idx not in ready_forwards[s - 1]:
                    continue

                run_forward(s, micro_idx)

                completed_forwards[s].add(micro_idx)

                in_flight[s].add(micro_idx)

                peak_stored[s] = max(
                    peak_stored[s],
                    len(in_flight[s])
                )

            else:

                if (
                    s < p - 1
                    and micro_idx not in ready_backwards[s + 1]
                ):
                    continue

                run_backward(s, micro_idx)

                completed_backwards[s].add(micro_idx)

                in_flight[s].remove(micro_idx)

            # Record the actual operation order.
            order[s].append(
                f"{operation}{micro_idx}"
            )

            pointers[s] += 1

            progress = True

        ticks += 1

        # Detect scheduling deadlocks rather than looping forever.
        if not progress:
            raise RuntimeError(
                "Pipeline schedule deadlock: no stage "
                "could execute its next operation."
            )

    # ---------------------------------------------------------
    # 9. Perform exactly one Adam update per stage
    #
    # Gradients were scaled by 1/m in head_loss().
    # Therefore, the accumulated gradients already represent
    # the mean gradient across the micro-batches.
    # ---------------------------------------------------------

    for s in range(p):

        adam_step(
            states[s],
            grad_sums[s],
            lr
        )

    # ---------------------------------------------------------
    # 10. Return pipeline metrics
    # ---------------------------------------------------------

    return {
        "loss": float(np.mean(losses)),
        "ticks": int(ticks),
        "peak_stored": peak_stored,
        "order": order,
    }

# Step 14 - compare_layouts
def compare_layouts(n_steps, lr, seed):
    """
    Train the same Transformer model under all seven training
    layouts and compare their final parameters against
    single-device training.

    Layouts:
        single : Single-device training.
        dp     : Data parallelism (2 ranks).
        zero3  : ZeRO-3 (4 ranks).
        tp     : Tensor parallelism (2 ranks).
        tp_sp  : Tensor + sequence parallelism (4 ranks).
        cp     : Context parallelism (4 ranks).
        pp     : Pipeline parallelism (4 stages).

    Every layout starts with identical initialization and
    receives the same sequence of global training batches.

    Parameters
    ----------
    n_steps : int
        Number of training steps.

    lr : float
        Adam learning rate.

    seed : int
        Initialization and batch-generation seed.

    Returns
    -------
    dict
        Results for every layout, containing:

        ranks:
            Number of simulated ranks.

        losses:
            Training loss at every step.

        max_param_diff:
            Maximum absolute difference between the final
            parameters and single-device training.

        sent_per_step:
            Number of values sent by each rank per step.
    """

    if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer.")

    n_steps = int(n_steps)

    # ---------------------------------------------------------
    # 1. Prepare identical global training batches
    #
    # All seven layouts receive exactly the same batches.
    # Each batch contains four sequences.
    # ---------------------------------------------------------

    training_batches = [
        make_batch(seed + 1 + k, 4)
        for k in range(n_steps)
    ]

    # ---------------------------------------------------------
    # 2. Helper: calculate maximum parameter difference
    # ---------------------------------------------------------

    def max_parameter_difference(candidate, reference):
        """
        Calculate the largest absolute parameter difference
        between two complete model parameter trees.
        """

        maximum = 0.0

        for unit in UNITS:

            for name in reference[unit]:

                difference = np.max(
                    np.abs(
                        np.asarray(candidate[unit][name])
                        - np.asarray(reference[unit][name])
                    )
                )

                maximum = max(
                    maximum,
                    float(difference)
                )

        return float(maximum)

    # ---------------------------------------------------------
    # 3. Helper: calculate communication volume per step
    # ---------------------------------------------------------

    def communication_per_step(comm):
        """
        Return the values sent by each rank per training step.

        Integer division follows the project specification.
        """

        return [
            int(values) // n_steps
            for values in comm.sent
        ]

    # ---------------------------------------------------------
    # 4. Helper: construct a result entry
    # ---------------------------------------------------------

    def make_result(
        rank_count,
        losses,
        comm,
        final_params,
        reference_params
    ):
        return {
            "ranks": int(rank_count),
            "losses": [float(loss) for loss in losses],
            "max_param_diff": max_parameter_difference(
                final_params,
                reference_params
            ),
            "sent_per_step": communication_per_step(comm),
        }

    results = {}

    # =========================================================
    # LAYOUT 1: SINGLE-DEVICE TRAINING
    # =========================================================

    # Start from the prescribed initialization.
    single_params = init_params(seed)

    single_state = make_state(single_params)

    single_comm = Comm(1)

    single_losses = []

    for tokens, targets in training_batches:

        # Complete forward and backward pass on one device.
        loss, grads = model_loss_and_grads(
            single_state["params"],
            tokens,
            targets
        )

        # Update the complete model.
        adam_step(
            single_state,
            grads,
            lr
        )

        single_losses.append(float(loss))

    # Save the trained single-device model.
    reference_params = single_state["params"]

    # Reference model has zero difference from itself.
    results["single"] = make_result(
        1,
        single_losses,
        single_comm,
        reference_params,
        reference_params
    )

    # =========================================================
    # LAYOUT 2: DATA PARALLELISM (2 RANKS)
    # =========================================================

    dp_params = init_params(seed)

    dp_comm = Comm(2)

    # Every rank receives a complete independent model copy.
    dp_states = [
        make_state(init_params(seed))
        for _ in range(2)
    ]

    dp_losses = []

    for tokens, targets in training_batches:

        # Rank r processes sequences 2r and 2r + 1.
        # Each sequence is one micro-batch.
        dp_batches = [
            [
                (
                    tokens[2 * r + j:2 * r + j + 1],
                    targets[2 * r + j:2 * r + j + 1]
                )
                for j in range(2)
            ]
            for r in range(2)
        ]

        loss = data_parallel_step(
            dp_states,
            dp_batches,
            dp_comm,
            lr
        )

        dp_losses.append(float(loss))

    # All data-parallel replicas must contain identical parameters.
    dp_final_params = dp_states[0]["params"]

    results["dp"] = make_result(
        2,
        dp_losses,
        dp_comm,
        dp_final_params,
        reference_params
    )

    # =========================================================
    # LAYOUT 3: ZeRO-3 (4 RANKS)
    # =========================================================

    zero3_params = init_params(seed)

    zero3_comm = Comm(4)

    # Split every model unit into four equal parameter shards.
    zero3_shards = zero3_shard(
        zero3_params,
        4
    )

    # Every rank stores only its parameter and optimizer shards.
    zero3_states = [
        make_state(zero3_shards[r])
        for r in range(4)
    ]

    zero3_losses = []

    for tokens, targets in training_batches:

        # Rank r processes sequence r.
        zero3_batches = [
            (
                tokens[r:r + 1],
                targets[r:r + 1]
            )
            for r in range(4)
        ]

        loss = zero3_step(
            zero3_states,
            zero3_batches,
            zero3_comm,
            lr
        )

        zero3_losses.append(float(loss))

    # ---------------------------------------------------------
    # Reconstruct the complete ZeRO-3 parameter tree.
    #
    # Concatenate shards in rank order, remove trailing padding,
    # and restore the original unit parameter structures.
    # ---------------------------------------------------------

    zero3_final_params = {}

    for unit in UNITS:

        # Each rank owns one flat slice of the unit.
        combined = np.concatenate(
            [
                zero3_states[r]["params"][unit]
                for r in range(4)
            ]
        )

        # Remove the padding introduced during sharding.
        original_size = flatten(
            zero3_params[unit]
        ).size

        combined = combined[:original_size]

        # Reconstruct the original parameter dictionary.
        zero3_final_params[unit] = unflatten(
            combined,
            zero3_params[unit]
        )

    results["zero3"] = make_result(
        4,
        zero3_losses,
        zero3_comm,
        zero3_final_params,
        reference_params
    )

    # =========================================================
    # HELPER: RECONSTRUCT TENSOR-PARALLEL PARAMETERS
    # =========================================================

    def rebuild_tp_params(states, template, n):
        """
        Reconstruct a complete model from tensor-parallel shards.

        TP_SPLIT specifies which parameters are partitioned and
        the axis along which their shards must be concatenated.

        All replicated parameters are taken from rank 0.
        """

        reconstructed = {}

        for unit in UNITS:

            reconstructed[unit] = {}

            for name in template[unit]:

                if (
                    unit.startswith("block")
                    and name in TP_SPLIT
                ):

                    # Reconstruct sharded block weights.
                    axis = TP_SPLIT[name]

                    value = np.concatenate(
                        [
                            states[r]["params"][unit][name]
                            for r in range(n)
                        ],
                        axis=axis
                    )

                else:

                    # Replicated parameters are identical across ranks.
                    value = states[0]["params"][unit][name].copy()

                reconstructed[unit][name] = value

        return reconstructed

    # =========================================================
    # LAYOUT 4: TENSOR PARALLELISM (2 RANKS)
    # =========================================================

    tp_params = init_params(seed)

    tp_comm = Comm(2)

    # Partition the model's specified Transformer weights.
    tp_shards = tp_shard(
        tp_params,
        2
    )

    tp_states = [
        make_state(tp_shards[r])
        for r in range(2)
    ]

    tp_losses = []

    for tokens, targets in training_batches:

        # Every rank processes the complete batch.
        loss = split_model_step(
            tp_states,
            tokens,
            targets,
            tp_comm,
            lr,
            "tp"
        )

        tp_losses.append(float(loss))

    # Reconstruct full model parameters from the two TP ranks.
    tp_final_params = rebuild_tp_params(
        tp_states,
        tp_params,
        2
    )

    results["tp"] = make_result(
        2,
        tp_losses,
        tp_comm,
        tp_final_params,
        reference_params
    )

    # =========================================================
    # LAYOUT 5: TENSOR + SEQUENCE PARALLELISM (4 RANKS)
    # =========================================================

    tp_sp_params = init_params(seed)

    tp_sp_comm = Comm(4)

    tp_sp_shards = tp_shard(
        tp_sp_params,
        4
    )

    tp_sp_states = [
        make_state(tp_sp_shards[r])
        for r in range(4)
    ]

    tp_sp_losses = []

    for tokens, targets in training_batches:

        loss = split_model_step(
            tp_sp_states,
            tokens,
            targets,
            tp_sp_comm,
            lr,
            "tp_sp"
        )

        tp_sp_losses.append(float(loss))

    # Reconstruct the complete model from four TP/SP ranks.
    tp_sp_final_params = rebuild_tp_params(
        tp_sp_states,
        tp_sp_params,
        4
    )

    results["tp_sp"] = make_result(
        4,
        tp_sp_losses,
        tp_sp_comm,
        tp_sp_final_params,
        reference_params
    )

    # =========================================================
    # LAYOUT 6: CONTEXT PARALLELISM (4 RANKS)
    # =========================================================

    cp_params = init_params(seed)

    cp_comm = Comm(4)

    # Unlike ZeRO-3, every context-parallel rank owns a
    # complete copy of the model.
    cp_states = [
        make_state(init_params(seed))
        for _ in range(4)
    ]

    cp_losses = []

    for tokens, targets in training_batches:

        loss = split_model_step(
            cp_states,
            tokens,
            targets,
            cp_comm,
            lr,
            "cp"
        )

        cp_losses.append(float(loss))

    # All context-parallel replicas should be identical
    # after replicated-gradient synchronization.
    cp_final_params = cp_states[0]["params"]

    results["cp"] = make_result(
        4,
        cp_losses,
        cp_comm,
        cp_final_params,
        reference_params
    )

    # =========================================================
    # LAYOUT 7: PIPELINE PARALLELISM (4 STAGES)
    # =========================================================

    pp_params = init_params(seed)

    block_units = [
        unit for unit in UNITS
        if unit.startswith("block")
    ]

    p = len(block_units)

    if p != 4:
        raise ValueError(
            "The pipeline layout requires exactly four "
            "Transformer blocks."
        )

    pp_comm = Comm(p)

    # ---------------------------------------------------------
    # Divide the model into four consecutive stages.
    #
    # Stage 0: embed + block0
    # Stage 1: block1
    # Stage 2: block2
    # Stage 3: block3 + head
    # ---------------------------------------------------------

    stage_params = []

    for s, block_name in enumerate(block_units):

        stage = {}

        # The first stage owns the embedding unit.
        if s == 0:
            stage["embed"] = pp_params["embed"]

        # Every stage owns one consecutive Transformer block.
        stage[block_name] = pp_params[block_name]

        # The last stage owns the output head.
        if s == p - 1:
            stage["head"] = pp_params["head"]

        stage_params.append(stage)

    # Each pipeline stage maintains its own Adam state.
    pp_states = [
        make_state(stage_params[s])
        for s in range(p)
    ]

    pp_losses = []

    for tokens, targets in training_batches:

        # Every sequence becomes one micro-batch.
        pp_micro_batches = [
            (
                tokens[i:i + 1],
                targets[i:i + 1]
            )
            for i in range(tokens.shape[0])
        ]

        output = pipeline_1f1b_step(
            pp_states,
            pp_micro_batches,
            pp_comm,
            lr
        )

        pp_losses.append(
            float(output["loss"])
        )

    # ---------------------------------------------------------
    # Reconstruct the complete pipeline model.
    #
    # Every model unit is retrieved from the stage that owns it.
    # ---------------------------------------------------------

    pp_final_params = {}

    for unit in UNITS:

        found = False

        for s in range(p):

            if unit in pp_states[s]["params"]:

                pp_final_params[unit] = (
                    pp_states[s]["params"][unit]
                )

                found = True
                break

        if not found:
            raise RuntimeError(
                f"Pipeline reconstruction failed for unit '{unit}'."
            )

    results["pp"] = make_result(
        p,
        pp_losses,
        pp_comm,
        pp_final_params,
        reference_params
    )

    # ---------------------------------------------------------
    # 8. Return results in the required layout order
    # ---------------------------------------------------------

    return results

