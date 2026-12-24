Training throughput: which lever, in what order
================================================

Every acceleration mechanism in this framework is wired and reachable from YAML,
and a default run uses almost none of them:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Lever
     - Where it is declared
   * - Gradient accumulation
     - ``optimization.gradient.accumulation_steps``
   * - AMP (autocast)
     - ``optimization.precision.enabled`` / ``.dtype``
   * - Gradient checkpointing
     - ``optimization.gradient.enable_checkpointing``
   * - ``torch.compile``
     - ``optimization.compile.enabled``
   * - FSDP / DeepSpeed
     - ``parallel.strategy``
   * - Fused optimizer step
     - ``optimization.optimizer.fused``

So the common case is a single-GPU, eager, fp32 run. That is usually not a
deliberate choice — it is the default nobody revisited.

No in-repo speedup numbers exist
--------------------------------

This page orders the levers by cost-to-try and states what each one trades. It
deliberately quotes **no speedup figures**, because none have been measured on
this framework's models and data. The ordering below is a starting point for
your own measurement, not a result. If you benchmark a lever, land the numbers
here.

The ladder
----------

Work down it. Each rung costs more to adopt and is harder to attribute a result
to, so stopping early is usually right.

**1. Gradient accumulation** — ``optimization.gradient.accumulation_steps``

Buys effective batch size at no memory cost and no numerical change, and is the
cheapest of these to adopt. Not a throughput win on its own: it trades
wall-clock for batch size, so reach for it when the batch is the constraint, not
when the clock is.

**2. Fused optimizer step** — ``optimization.optimizer.fused: true``

The cheapest genuine throughput lever: one line, no numerical change to the
update, no interaction with anything else. It collapses the per-parameter
elementwise step into a single multi-tensor kernel, so the win scales with
parameter-tensor **count** rather than size — which suits the deep U-Nets and
unrolled cascades here. Requires CUDA parameters. Declaring it on an optimizer
whose constructor has no such argument **raises** rather than silently training
un-fused.

Left unset, ``adam`` and ``adamw`` default to fused when every trainable parameter
is a real floating CUDA tensor (the default is stamped in provenance as
``applied_defaults``). An explicit ``fused: false`` wins; a complex or CPU parameter
keeps the unfused path.

**3. AMP** — ``optimization.precision: {enabled: true, dtype: bfloat16}``

The largest single-GPU lever, and the first one that changes numerics.

Prefer ``bfloat16``: fp32 exponent range, so no ``GradScaler``, no overflow, no
scale-collapse, and it works under complex autocast. ``float16`` is viable but
carries the loss-scaler failure modes documented in :doc:`troubleshooting`.

.. important::

   **Diffusion arms are excluded.** They train in full fp32 —
   ``precision: {enabled: false, dtype: float32}`` — and
   ``check_diffusion_precision_policy`` makes anything else a hard audit error,
   for bf16 as well as fp16. Training a noise-prediction objective under
   autocast is exactly the failure it exists to catch. The policy and the
   reasoning are under "Mixed precision" in :doc:`troubleshooting`.

   (Referenced by page rather than by label so this page does not depend on the
   merge order of the PR that adds the label.)

**4. ``torch.compile``** — ``optimization.compile.enabled: true``

Real gains on stable-shape models, but the highest failure rate of anything
here: compilation failure **raises** by design, because silently training an
eager model while reporting compiled throughput is a lie about what ran. It is
mutually exclusive with DeepCompile (``check_compile_with_sharded_strategy``).

.. important::

   **Complex / k-space arms are excluded, and not because they crash.** Measured
   on torch 2.11 against this repo's ``fft2c``/``ifft2c`` round-trip,
   compilation *succeeds* under ``fullgraph=True`` and is numerically correct
   (max abs error 3.2e-07). Torchinductor emits one warning — *"does not support
   code generation for complex operators"* — and runs them eagerly. The arm then
   reports a compiled run while its complex regions execute eagerly, possibly
   slower than not compiling at all. ``check_compile_with_complex_model`` makes
   the combination a hard audit error. Details under
   "Complex / k-space arms do not torch.compile" in :doc:`troubleshooting`.

   A GAN that pairs a real-valued model with one that works on k-space compiles only
   the real one: ``optimization.compile.apply_to: [generator]`` (or ``[discriminator]``)
   leaves the other eager, and the check then passes with an info line instead of an
   error. Naming a subset asserts the compiled models never see complex tensors; the
   check still refuses ``generator`` when the registry marks the generator complex.

   Note this is about complex **dtype**, not complex arithmetic:
   ``ComplexConv2d`` stores real and imaginary parts as separate real tensors
   and compiles cleanly.

**4b. Channels-last** — ``optimization.compile.channels_last: [generator]``

Converts the named models to the NHWC memory format, which cuDNN and oneDNN run 2-D
convolutions fastest in. It uses the ``apply_to`` target names and is independent of
``compile.enabled``, so a GAN can convert its image-domain model and leave the k-space one
alone. A model with no 4-D real weight is refused. The converted models are recorded on
``TrainingEnvironment.memory_format``. Off by default and unmeasured: time it per arm on the
target GPU before adopting it.

**5. Gradient checkpointing** — ``optimization.gradient.enable_checkpointing``

Listed here to be clear that it is **not** a throughput lever: it trades compute
for memory, recomputing activations in the backward pass. Reach for it to fit a
model that will not otherwise fit, then use the headroom for a larger batch.

The knob reaches the model through its own ``set_grad_checkpointing`` hook, and the
build **raises** for any model without one — a memory claim that silently did not
happen OOMs later with nothing to point at (non-negotiable 3). There is no generic
fallback: only the model knows which blocks hold activations worth discarding.
Under FSDP this is also the switch; ``parallel.fsdp.activation_checkpointing`` was
removed. Implemented for ``complex_unet``,
``swin_diff_rec``, ``swin_diff_rec_kan``, ``diff_varnet``, ``diff_varnet_kan``,
``nafnet``, the Mamba stacks (``ct_mamba``, ``crm_mamba``, ``hw_mamba``,
``mm_mamba``, ``hdsf_hld_mamba``, per layer), ``graph_unet`` (``gat_unet`` backbone,
per GAT layer) and ``temporal_coherence_4d``; measured on a ``[2, 8, 128, 128]`` batch, peak allocation falls
by 49–61 % on the latter three and the forward output is unchanged. It is a
**training-only** lever: ``_checkpointing_active()`` requires ``self.training``
and ``torch.is_grad_enabled()``, so the reverse sampler used for validation
takes the plain path, where there is nothing saved for backward to shrink.

One consequence is easy to miss when adding a checkpointed block: PyTorch ends a
non-reentrant recompute by raising ``_StopRecomputationError`` **through** the
code it is re-running, so a ``try``/``except Exception`` anywhere inside a
checkpointed block catches it. The DC layer's shape diagnostic did, and turning
the knob on reported ten ``[DC LAYER CRASH]`` errors per ``diff_varnet`` run
that trained to completion. Catch the error class you are diagnosing --
``RuntimeError`` for a broadcast failure -- never ``Exception``.

**Activation offload** — ``optimization.gradient.activation_offload: none | cpu``

A memory lever that composes with checkpointing. ``cpu`` wraps the training
forward and loss in ``torch.autograd.graph.save_on_cpu(pin_memory=True)``, so the
tensors autograd saves for backward are copied to pinned host memory and copied
back during ``backward()``. It applies under every parallel strategy because it
wraps the closure the step executor calls, not a strategy's own code. Validation
never enters the context. The cost is a device-to-host copy per saved tensor per
step plus the pinned allocation, so it helps only when the run is memory-bound
and the transfer hides behind compute. Not yet measured on the GPU lane; profile
one arm with and without ``-O optimization.gradient.activation_offload=cpu``.

**6. Sharding** — ``parallel.strategy: fsdp | deepspeed``

Only once a single GPU is genuinely the constraint. Needs a launcher
(``torchrun``); there is no auto-detection, and forgetting it is an error rather
than a fallback. ZeRO-2 partitions optimizer state and gradients; ZeRO-3 adds
parameters and admits CPU/NVMe offload. DeepSpeed also brings DeepCompile and
ZenFlow. All of it — including the ways each can be declared and stay inert — is
in :doc:`distributed_training`.

DeepSpeed is deliberately excluded from the ``[all]`` and ``[dev]`` extras::

    pip install -e '.[deepspeed]'

``check_deepspeed_extra_installed`` catches a missing extra at audit time
(~100 ms) rather than after the cluster node has built the whole training
environment.

Backend flags are process-level
-------------------------------

TF32, cuDNN and its autotuner are process-level, set once by
:func:`spectramr.accelerator.initialize_accelerator` /
:func:`spectramr.accelerator.seed_everything` and logged
(``[Accelerator] determinism=… cudnn.enabled=… cudnn.benchmark=… allow_tf32=…
float32_matmul_precision=… (source=…)``).

* TF32 defaults **off**: runs are true fp32 on every GPU family. V100 and P100
  have no TF32, so a TF32 run on Ada is not comparable to the same seed on the
  other nodes. An arm opts in with ``optimization.precision.allow_tf32: true``
  and ``float32_matmul_precision: high`` (or ``medium``); the two must agree, and
  the schema refuses a contradictory pair. After applying the policy the
  accelerator reads the backend flags back and raises if torch holds anything
  else; ``provenance.json`` stamps the declared and applied values under
  ``fp32_precision`` together with the GPU name and compute capability. TF32 is
  a separate axis from determinism: it is reproducible, merely lower-precision.
* ``cudnn.benchmark`` follows ``deterministic``. The autotuner is **not** a free
  win: it re-benchmarks on every new input shape, so variable patch sizes, coil
  counts and last-batch remainders can make it a net loss.
* ``training.enable_cudnn`` (default ``true``) is the one per-arm backend knob.
  ``false`` disables cuDNN (and the autotuner) and logs a WARNING: convolutions
  and RNNs fall back to PyTorch's native CUDA kernels, which are slower and may
  use more memory. Use it only to isolate a cuDNN-specific fault or source of
  nondeterminism, and measure the cost on the target GPU before an arm keeps it.

Start from a reference arm, not from scratch
---------------------------------------------

``experiments/inprogress/workflow_baselines/`` holds a seed-matched ladder whose
members differ from the control in exactly one respect:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Arm
     - What it adds over ``b1``
   * - ``b1_structural_recon_m4raw``
     - the control — plain single-GPU reconstruction
   * - ``b2_..._fsdp``
     - ``parallel:`` only, FSDP
   * - ``b3_..._deepspeed``
     - ``parallel:`` only, DeepSpeed ZeRO-2
   * - ``b4_..._zero3_offload``
     - ``parallel:`` only, DeepSpeed ZeRO-3, optimizer on the CPU

That single-knob discipline is the point: none of b2–b4 may change *what* is
optimised, only how it is scheduled and where it lives, so a seed-matched
``b1``/``bN`` comparison is the check that they did not. Copy the ``parallel:``
block from the closest one rather than writing it fresh — several of its fields
must agree with each other, and the audit enforces the agreement rather than
guessing.

Before committing GPU time
---------------------------

Run the audit. It rejects most misconfigurations of everything above in ~100 ms::

    spectramr audit experiments/inprogress/<paradigm>/<arm>.yaml

Add ``--probe`` for the Tier-2 synthetic forward pass, which is what catches AMP
and OOM problems — and note it must run on an accelerator, because a CPU probe
cannot see CUDA OOM or a GradScaler trap, the two things it exists for.

.. seealso::

   :doc:`distributed_training`
       FSDP / DeepSpeed / ZeRO-3 / DeepCompile / ZenFlow in full.

   :doc:`troubleshooting`
       Autocast dtypes, the diffusion fp32 policy, and the grep-under-reports trap.

   :doc:`accelerated_run_contract`
       Why a heavy pipeline raises instead of falling back to CPU.

Defaults that favour throughput
-------------------------------

``checkpoint.async_write`` defaults to ``true``: the checkpoint file write moves to a
background thread, and a failed write surfaces at the next save or at the end of the
loop. Set it to ``false`` to write on the training thread. ``data.loader.persistent_workers``
also defaults to ``true`` (workers, and their per-worker caches, stay alive between epochs).

Transforms on the accelerator
=============================

When the run's device is a CUDA device, the transform chain (augmentation, degradation and
normalization) of a training or validation loader runs there. No key turns it on: the device is
the run's own (``run.device``, or ``--device``). The workers read the items and stack them
untransformed, the feed copies the batch, and the chain runs on the copy before the step sees it. The random
draws are keyed by the same seed, pass and sample index as on the CPU, so a batch matches the CPU
chain within the tolerance ``spectramr_io`` declares for each stage; it is not bitwise equal.
``device: cpu`` runs the chain in the workers.

The coil head of a dataset (``coil_processing_mode: rss``, ``rss_image``, ``flatten``, ``magnitude``)
is the first stage there: the workers read and stack every coil, and the device combines them. The
batch copied is then larger by the number of coils, except under ``flatten``. The head stays in the
workers, with one warning and the reason in the record, when a coil-map store is checked against the
combined k-space, when another step of the source follows it (M4Raw triplets, Cartesian BART), when
the device refuses it on item 0, or when the patch queue below fits the device only with combined
volumes.

On the patch queue's route each volume is copied raw when the first of its patches is to be served,
goes through the whole chain once, and is cut on the device; volume statistics are therefore those of
the whole volume, as on the CPU. The patches, their corners, their order and the point a resumed run
continues from are the CPU queue's for the same seed. The volumes are read in the order their first
patch is served, so a refill does not wait for every volume of the fill. A thread of the feed pulls
the volumes and runs their chains, ahead of the training step by ``data.loader.device_prefetch``
batches.

The run's queue record states what the device holds at most, under ``device_bound``:

* ``max_patches_waiting``: ``queue_length + samples_per_volume - 2 + batch_size`` cut patches,
* ``max_batches``: ``device_prefetch + 2`` finished batches (those ready, the one being made and the
  one in the training step), and ``max_patches``, the patches of both,
* ``max_volumes``: the raw volumes one batch first needs, at most ``batch_size``.

The first volume shows what a patch and a volume weigh. When the bound does not fit in the memory
free at that point, the coils are combined in the workers again, and if that is not enough the run
goes on with the CPU queue from its first patch, with the same draws.
It logs one warning, which names the ``queue_length`` that would fit, or the other settings to lower
when none does, and ``chain_device`` records the reason. The memory a training step allocates later
is not known then and is not counted. A run resumed from a checkpoint whose transforms ran on the
CPU keeps its patch queue there.

A loader keeps its whole chain on the CPU, with one warning that names the reason, when

* its route is a meta-learning collate, a multi-domain balancer or ``enable_slice_2d``,
* its patch sampler reads a voxel map (``weighted``, ``label``),
* a stage has no device form, takes no image of the items' dtype, or would change the items through
  host code (item 0 is tried on the device at the build),
* the batch is assembled by a collate other than ``image``, or precision is not single.

A batch the device refuses once the run is going (a later item on another grid, or of another dtype,
than item 0) is made by the host chain with the same draws and copied over; on the patch queue's
route that is every batch with a patch of a refused volume. The run logs one warning per loader and
counts these batches.

``data_split.plane.chain`` in the run's provenance records, for ``train`` and ``val``, the
``chain_device`` that applied (``cuda``, ``cpu`` or ``cpu (<reason>)``), ``host_stages`` and
``device_stages``; ``coil_head`` says where a coil head runs, when the dataset has one.
``transform_chain`` in ``run_summary.json`` repeats it at the end of the run with
``host_batches``, the refused batches of all ranks, and ``host_batch_reason``. A checkpoint
operation puts the same record in its report under ``data.chain``.

Calibration, the checkpoint operations and the sanity check keep batches or move them themselves, so
the chain runs on the device and each batch is copied back to host memory.

Validation holds one whole volume on the device at a time, whatever ``validation.loader.device_prefetch``
says, because a volume is scored slice by slice and a raw multi-coil volume can take gigabytes.
``device_prefetch: 0`` in the record above says that this applied. Batches of single slices are
prefetched as declared.

A checkpoint records the device type of its training chain. Resuming it with the chain on another
one is refused, because the training inputs would change at the resume step; ``--validate-only``
warns instead. A file written before the record existed counts as ``cpu``.

Data checks (a NaN in a batch, a stage's error) are read without waiting for the GPU, so one may be
raised a few steps after its batch. Before a checkpoint is written, every rank waits for the checks
of the batches its steps have used, and a failure on one rank stops all of them. A batch that was
only prefetched does not count.

Node-local data staging
-----------------------

A random slice read from the shared filesystem costs tens of milliseconds, and a loader that
does one per item per repetition can starve the GPU. ``data.staging.mode: node_local`` copies
the k-space files the train, validation and test indices name (and, for M4Raw, the coil-map
files they use) under ``data.staging.root`` (default ``/tmp``) once, in the main process before
any worker starts, and reads the copies. The default ``off`` reads in place.

Copies live in a per-user directory (``<root>/<user>/spectramr_stage``, mode 0700) and are
versioned by the source's size, mtime and ctime, so a changed source, including one replaced by
``cp -p``, ``rsync -a`` or ``tar``, is copied again and never overwrites a file another job has
open. A source that changes while it is copied leaves no copy. Jobs on a node share copies per file and never copy one twice; a copy interrupted by a
kill is discarded and made again. Each staging call is one set of files, and the process holds a
shared lease on that set (one file descriptor per call) so a set in use is never evicted. A file
shared by several sets is removed only when none of them remains. When a set does not leave ``min_free_gb`` free, ``when_full: evict``
(the default) removes this user's least-recently-used entries that no live job holds and that were
last used more than ``evict_min_age_hours`` ago. If that still does not fit, ``when_full_after_evict``
decides: ``read_in_place`` (the default, logged as a warning) or ``raise``. ``when_full: raise``
skips eviction. Under torch.distributed, ranks meet after the data build on a gloo group with
``barrier_timeout_s``, so copy time does not count against the NCCL timeout. Wired so far: M4Raw
and the fastMRI-style HDF5 route (``kspace`` / ``image`` with an index); other dataset types read
in place.

``data.staging.when`` says when the copies are made. ``before`` (the default) finishes them before
the first batch. ``during`` starts training on the shared filesystem at once and copies the files
while the run reads:

* the files of the running pass are copied first, in the order the loader uses them, on at most two
  threads, and each file is read from its copy once that is complete;
* a dataset whose file order is unknown is named in the log, and its files are copied in the order
  they were queued;
* a file that cannot be copied stays on the shared filesystem, smaller ones are still tried, and one
  warning gives the count;
* on a tmpfs root, ``min_free_gb`` applies to the job's memory limit and to the node's available
  memory as well as to the disk. A set over the job's limit evicts nothing;
* the audit refuses ``during`` when the installed spectramr_io cannot redirect reads;
* inputs copied as whole directories (coil maps, BART pairs, image folders) are still copied before
  the first batch, and the log names them;
* ``provenance.json`` records the files copied, the bytes and the time to finish under
  ``data_staging.background``, rewritten when the run ends. ``readers.served`` and
  ``readers.source`` count this run's file opens from a copy and from the source in the main
  process. The run's end waits at most ten seconds for a copy that hangs.

The maintainer-tree ``simulate_staging.py`` models the mechanism on a synthetic tree; it does not
measure any cluster.
