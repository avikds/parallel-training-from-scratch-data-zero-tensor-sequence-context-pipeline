# Parallel Training from Scratch: One Transformer Under Data, ZeRO-3, Tensor, Sequence, Context and Pipeline Parallelism

Train one small causal Transformer language model in NumPy on simulated devices, called ranks, and show that every way of splitting the work gives the same model as a single device. A rank is an entry of a Python list, and a collective (all-reduce, all-gather, reduce-scatter, send) is a function over that list that counts every value it moves. You write the single-device backward pass that all layouts are checked against and the ring collectives. Then you split the training step six ways, forward and backward: data parallelism with gradient accumulation and one bucketed all-reduce; ZeRO-3, where parameters, gradients and Adam states are sharded and each layer's weights are gathered when needed and their gradients reduce-scattered; Megatron-style tensor parallelism with column-linear and row-linear layers and attention split by heads; sequence parallelism, which keeps the LayerNorm regions split along the sequence; context parallelism, where attention gathers keys and values from every rank and reduce-scatters their gradients; and pipeline parallelism under a one-forward-one-backward (1F1B) schedule with micro-batches. The final script trains the model under every layout on the same batches, prints the loss curves and the largest parameter difference from single-device training, a table of the values each rank sends per step, the pipeline bubble against the number of micro-batches, and a 300-step run of the sequence-parallel layout that learns the task and still matches one device.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** block_backward
- [x] **2.** model_loss_and_grads
- [x] **3.** Comm
- [x] **4.** data_parallel_step
- [x] **5.** zero3_shard
- [x] **6.** zero3_step
- [x] **7.** tp_shard
- [x] **8.** TPRegion
- [x] **9.** tp_block_forward
- [x] **10.** tp_block_backward
- [x] **11.** ContextParallelBlock
- [x] **12.** split_model_step
- [x] **13.** pipeline_1f1b_step
- [x] **14.** compare_layouts

## Results

```
[1] a causal Transformer language model: 4 blocks, width 16, 4 heads, MLP width 64, vocabulary 13
    parameters: 13248 in total; embed 464, block0 3136, block1 3136, block2 3136, block3 3136, head 240
    task: sequences that count up modulo 13 by a stride of 1, 2 or 3, e.g. [6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    loss of a uniform guess: ln 13 = 2.5649

[2] 8 Adam steps (learning rate 0.01) on the same batches of 4 sequences x 16 tokens, every layout
    step        single        dp     zero3        tp     tp_sp        cp        pp
       1      2.761347  2.761347  2.761347  2.761347  2.761347  2.761347  2.761347
       2      2.682533  2.682533  2.682533  2.682533  2.682533  2.682533  2.682533
       3      2.472688  2.472688  2.472688  2.472688  2.472688  2.472688  2.472688
       4      2.331267  2.331267  2.331267  2.331267  2.331267  2.331267  2.331267
       5      2.452136  2.452136  2.452136  2.452136  2.452136  2.452136  2.452136
       6      2.461981  2.461981  2.461981  2.461981  2.461981  2.461981  2.461981
       7      2.255077  2.255077  2.255077  2.255077  2.255077  2.255077  2.255077
       8      2.216728  2.216728  2.216728  2.216728  2.216728  2.216728  2.216728

    layout                                        largest |loss difference|  largest |parameter difference|
    one device                                                      0.0e+00                         0.0e+00
    data parallel, 2 ranks x 2 micro-batches                        4.4e-16                         9.7e-15
    ZeRO-3, 4 ranks                                                 4.4e-16                         9.7e-15
    tensor parallel, 2 ranks                                        4.4e-16                         1.3e-14
    tensor + sequence parallel, 4 ranks                             4.4e-16                         1.3e-14
    context parallel, 4 ranks                                       4.4e-16                         1.2e-14
    pipeline 1F1B, 4 stages x 4 micro-batches                       4.4e-16                         9.7e-15
    every layout matches one device to 1e-09 in loss and in every parameter after 8 steps: True

[3] values sent per rank in one training step (parameter count psi = 13248)
    layout                                                         per rank  max / psi
    one device                                                          [0]      0.000
    data parallel, 2 ranks x 2 micro-batches                 [13248, 13248]      1.000
    ZeRO-3, 4 ranks                              [29280, 29280, 29280, 29280]      2.210
    tensor parallel, 2 ranks                                 [16384, 16384]      1.237
    tensor + sequence parallel, 4 ranks          [26016, 26016, 26016, 26016]      1.964
    context parallel, 4 ranks                    [32160, 32160, 32160, 32160]      2.428
    pipeline 1F1B, 4 stages x 4 micro-batches      [1024, 2048, 2048, 1024]      0.155
    dp: one all-reduce of the gradient bucket. zero3: 10 all-gathers of weights, 6 reduce-scatters of gradients.
    tp: 16 all-reduces of activations. tp_sp: 16 all-gathers + 16 reduce-scatters of activations + 1 all-reduce of 960 replicated gradients.
    cp: 8 all-gathers of keys and values, 8 reduce-scatters of their gradients, 1 all-reduce of all gradients. pp: 24 point-to-point sends.

[4] parameters stored per rank (Adam keeps two more numbers per parameter, on the same rank)
    one device                                                      [13248]      1.000
    data parallel, 2 ranks x 2 micro-batches                 [13248, 13248]      1.000
    ZeRO-3, 4 ranks                                [3312, 3312, 3312, 3312]      0.250
    tensor parallel, 2 ranks                                   [7104, 7104]      0.536
    tensor + sequence parallel, 4 ranks            [4032, 4032, 4032, 4032]      0.304
    context parallel, 4 ranks                    [13248, 13248, 13248, 13248]      1.000
    pipeline 1F1B, 4 stages x 4 micro-batches      [3600, 3136, 3136, 3376]      0.272

[5] 1F1B on 4 stages, one tick per forward or backward pass of a micro-batch on a stage
    micro-batches   ticks   ideal   bubble (ticks - ideal) / ideal   (p - 1) / m   peak stored per stage   all-forward-first stores
                1       8       2                           3.0000        3.0000            [1, 1, 1, 1]                          1
                2      10       4                           1.5000        1.5000            [2, 2, 2, 1]                          2
                4      14       8                           0.7500        0.7500            [4, 3, 2, 1]                          4
                8      22      16                           0.3750        0.3750            [4, 3, 2, 1]                          8
               16      38      32                           0.1875        0.1875            [4, 3, 2, 1]                         16

[6] 300 steps: tensor + sequence parallelism on 4 ranks next to one device
    step    one device    4 ranks (tp_sp)    |difference|
       1        2.7258             2.7258         0.0e+00
      51        1.0931             1.0931         4.4e-16
     101        0.2746             0.2746         7.3e-15
     151        0.2102             0.2102         1.4e-13
     201        0.1660             0.1660         7.3e-14
     251        0.0772             0.0772         2.1e-13
     300        0.1124             0.1124         8.9e-13
    largest parameter difference after 300 steps: 4.4e-11
    held-out loss on 64 new sequences: 0.1263; next-token accuracy from the second target on: 0.998
    values sent per rank per step: 26016
```
