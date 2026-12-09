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

---

Built on Deep-ML.
