.. _config_schema_reference:

=================================================
Configuration Schema Reference — v1.0
=================================================

.. sectionauthor:: spectraMR Research

Every training run is driven by a single YAML file loaded once via
``TrainingSettings.from_yaml(path)`` and validated immediately. After
loading the object is **frozen** (Pydantic ``frozen=True``) — no
downstream code may mutate it.

.. contents:: Table of Contents
   :depth: 2
   :local:


Top-Level Structure
===================

.. code-block:: yaml

   config_version: '1.0'        # required — validated on load; the ONLY accepted value
   device: cuda                 # cuda | cpu | mps | auto
   seed: 42
   model_domain: kspace         # OPTIONAL convenience knob — image | kspace | (omit)
   deep_supervision_weight: 0.0

   # ---- required nested blocks ----
   data:           { ... }      # DataConfigSchema
   model:          { ... }      # ModelConfigSchema
   optimization:   { ... }      # OptimizationConfigSchema
   logging:                     # LoggingConfigSchema
     experiment_name: my_experiment   # NOT a top-level key
     ...

   # ---- optional nested blocks (default None or default_factory) ----
   training:       { ... }      # TrainingStrategyConfigSchema
   losses:         { ... }      # LossConfigSchema
   metrics:        { ... }      # MetricsConfigSchema (default_factory)
   checkpoint:     { ... }      # CheckpointConfigSchema
   validation:     { ... }      # ValidationConfigSchema
   early_stopping: { ... }      # EarlyStoppingConfigSchema
   ema:            { ... }      # EMAConfigSchema
   loss_logging:   { ... }      # LossLoggingConfigSchema
   undersampling:  { ... }      # AccelerationConfigSchema (was `acceleration:`)
   physics:        { ... }      # PhysicsConfigSchema
   adapters:       { ... }      # AdaptersConfigSchema (declarative chains)
   reporting:      { ... }      # ReportingSettings (end-of-training report)
   parallel:       { ... }      # ParallelismConfigSchema (DDP / FSDP / PEFT)
   metadata:       { ... }      # ExperimentMetadataSchema (name/description/tags/...
                                #   + first-class hypothesis / baseline / primary_metric
                                #   + status (closed: ready | needs_implementation | inert |
                                #     blocked | needs_data | method_demonstration |
                                #     wiring_demonstrator | baseline_control) and
                                #     status_reason; `train` refuses needs_implementation /
                                #     inert / blocked unless --allow-status names it)
   workflow:                    # WorkflowConfigSchema — declared imaging regime × task
     regime: mri_structural     #   Regime enum (closed) — what the signal IS
     task: reconstruction       #   Task enum (closed, optional) — what the arm DOES to it
     signal_domain: image       #   SignalDomain (optional) — which domain the arm CONSUMES
     spatial_rank: 2            #   int (optional) — 2 = slices, 3 = volumes

   # ---- additive blocks ----
   acquisition:    { ... }      # AcquisitionConfigSchema (PILOT codesign, BALD)
   certification:  { ... }      # CertificationConfigSchema (conformal / CHD / PRC / PAC-Bayes)
   audit:          { ... }      # AuditConfigSchema (Tier-3 KSD defensibility)
   mrf:            { ... }      # MRFConfigSchema (MR-fingerprinting metadata)

.. note::

   Post-training compression is not a training block: ``compress_ptq`` and ``prune_static`` are
   checkpoint operations (``spectramr checkpoint-op run``, blocks in
   ``spectramr.config.schemas.compression``); a top-level ``compression:`` key is refused.

.. note::

   Compute settings — mixed precision, compilation, gradient checkpointing and
   gradient accumulation — are configured under ``optimization:``, not here.

   **``enforce_nested``.** Cold diffusion's forward process is
   ``x_t = M_t * x_0`` and assumes the masks are *nested* — k-space is only ever
   removed as ``t`` grows, never added. Several families break that by re-drawing
   their pattern per timestep instead of truncating one fixed ranking, and the
   reverse loop has no mechanism to undo an addition. Setting
   ``undersampling.enforce_nested: true`` makes the guarantee structural: the
   cascade is intersected, so ``M_t`` becomes ``M_0 and ... and M_t``.

   Two consequences worth knowing before enabling it:

   * Enforcement can only **remove** samples. A family that re-draws heavily
     collapses towards the ACS, so the accelerator raises when the enforced mask
     retains less than ``nested_tolerance`` (default ``0.5``) of what that
     timestep's **own raw draw** kept, rather than training on a degenerate
     cascade. The denominator is the raw draw, deliberately, and not the
     continuous ``1 / declared_R``: Cartesian families quantise in whole k-space
     lines, so no realised fraction can ever equal a continuous target, and a
     continuous denominator makes the guard fire on sub-line rounding -- which
     leaves ``nested_tolerance: 1.0`` unsatisfiable even for families that nest
     perfectly. Against the raw draw, ``1.0`` is the meaningful strict setting:
     *enforcement must be a no-op*. Whether a family's raw draw honours its declared ``R`` is a
     separate question, answered by ``declared_ladder_defects``.
     Measured at 256² with the default ``0.5``:
     ``radial``, ``spiral`` and ``multi_mask`` raise (``equispaced`` raises only
     at the strict ``1.0``);
     ``variable_density``, ``variable_density_cava``,
     ``fractional_variable_density``, ``random_cartesian`` and ``nested`` pass
     through byte-identical because they already nest.
   * It applies to the **fixed-seed cascade only**. ``enable_dynamic_mask``
     deliberately varies the pattern per sample at training time, where each
     sample sees exactly one ``t`` and nesting is irrelevant; that path is left
     unenforced. Nesting has to hold along the fixed-seed path the reverse
     trajectory and validation walk, which is what this flag covers.

   Default ``false``, so every existing run is byte-identical until it opts in.

   **``certification``.** Optional estimates measured offline with
   ``core/metrics/manifold_diagnostics.py``, one entry per ladder level:

   .. code-block:: yaml

      undersampling:
        certification:
          per_level:
            - {t: 1, delta_hat: 0.9, tau_hat: 2.4, theta_hat: 0.31}

   ``spectramr audit`` reports a level whose step-to-reach ratio
   ``kappa = delta_hat / tau_hat`` exceeds 1/2 (``schedule.step_to_reach_cap``), and one
   whose tangential defect ``theta_hat`` is not below ``1 - kappa``
   (``schedule.tangential_defect_margin``; an entry without ``theta_hat`` is not judged on
   it). ``delta_hat`` and ``tau_hat`` must come from the same estimation law. The block
   never changes the forward process. ``t`` and ``delta_hat`` are at least 0, ``tau_hat`` is
   above 0, and every value is finite.

   **ACS floor and per-sample masks on the fixed-ranking point families.**
   ``random_cartesian`` and ``variable_density`` (with
   ``fractional_variable_density``) rank k-space once and take the top-K at each
   rung. Both place a centred disc of ``min_center_fraction`` of k-space
   (``center_fraction`` when no floor is declared) at the head of that ranking,
   so the disc is fully sampled at every rung whose budget covers it, and both
   raise at construction on a declared ``min_center_fraction`` above
   ``1 / max_acceleration``. ``mask_seed`` is part of the cached ranking on
   these families and on ``nested`` and ``density_nested``, so
   ``enable_dynamic_mask: true`` redraws per sample; on ``variable_density`` the
   seed only breaks ties within an equal-radius shell, so per-sample masks differ
   by a few boundary bins, and ``density_nested`` is the family whose draw is
   genuinely random. The two pattern families also differ in kind:
   ``random_cartesian`` has a flat periphery and ``variable_density`` a radially
   decaying one, and both select individual ``(k_y, k_x)`` bins, so neither
   samples whole phase-encode lines the way ``equispaced`` does.

.. note::

   **Default hygiene: a disabled block must not carry sub-flags that default ON.**
   When a block's own gate is ``enabled: false``, a sub-flag defaulting ``true``
   misdescribes the run in the resolved config, and enabling the parent silently
   buys every such flag. This holds for every schema class.

The full list of accepted top-level keys lives on
:class:`spectramr.config.settings.TrainingSettings`. See
``src/spectramr/config/schemas/templates/v1.0_reference.yaml`` — the single
canonical, round-trip-tested reference template, with inline
``# options:`` comments for every constrained field. It is the only reference
template: two references would be two SSOTs.

.. note::

   **Top-level** ``model_domain`` is an *optional* convenience knob, not the
   field consumers read. It defaults to ``None`` ("unspecified — defer to the
   nested value") and, when supplied, propagates into ``model.model_domain`` /
   ``model.target_domain`` (the fields the strategies actually consume) and
   **raises** on a genuine conflict with an explicit nested value. Prefer
   setting only ``model.model_domain`` (or ``model.target_domain``). The default is
   ``None`` ("unspecified"), which keeps ``--override`` round-trips idempotent.

.. note::

   The experiment name lives **under** ``logging:``, not at the top level.
   ``TrainingSettings`` is ``extra="forbid"``, so a top-level
   ``experiment_name`` makes the YAML unloadable. Its path is
   ``logging.identity.experiment``.

Python access:

.. code-block:: python

   from spectramr.config.settings import TrainingSettings

   cfg = TrainingSettings.from_yaml("experiments/<paradigm>/<your-arm>.yaml")

   # ✅ CORRECT: nested access, at the depth the schema actually has
   cfg.training.training_mode
   cfg.optimization.optimizer.learning_rate
   cfg.data.loader.batch_size
   cfg.losses.image_losses          # list[LossComponentConfig]

   # ❌ FORBIDDEN: flat aliases, never on the schema
   cfg.lr                           # AttributeError
   cfg.lambda_l1                    # AttributeError


---

``data:`` — DataConfigSchema
==============================

``data:`` is decomposed into named sub-blocks (phases 9a-9g).  The order below
is the order a reader needs the answers in: *where is the data, what pairs with
what, how are samples drawn, how are they loaded, what is done to the values,
what representation comes out.*

.. code-block:: yaml

   data:
     # `dataset_type` is deliberately NOT inside `source:` -- it is a DISPATCH
     # key, not a location, and is bound to `workflow.regime` by the plan.
     dataset_type: m4raw

     source:                     # WHERE the bytes come from
       root: /path/to/databases
       layout: flat              # flat | bids
       index_path: null          # enumerates the TRAIN split
       validation_index_path: null   # null = carve from index_path
       paired_manifest_path: null    # v4 paired JSON (ULF/HF)
       preprocessing_dir: null       # a *_image/ preprocessing output tree

     pairing:                    # what counts as INPUT and what as TARGET
       contrasts: null           # input-side filter; null = all available
       sessions: null
       target_contrasts: null    # null = mirror the input counterpart
       target_sessions: null
       single_contrast: false    # true = no cross-contrast pairing at all
       bidirectional_mode: ulf_to_hf   # <input>_to_<target>
       hf_resolution: null       # highres | lowres | unknown
       allow_unpaired: false     # admit records with no partner

     split:                      # how the corpus is divided
       type: auto
       validation_fraction: 0.1
       holdout_site: null
       train_sites: null
       site_file_name_pattern: null  # regex with (?P<site>...); only for records with no metadata.site
       test_sites: null  # sites dropped from train and val; recorded in split_sites.json
       few_shot: null  # {num_subjects, seed?}: nested seeded subject subset of train; unset seed derives from run.seeds.split
       holdout_subject: null
       loso_fold: null
       max_train_subjects: null
       max_val_subjects: null

     sampling:                   # how samples are DRAWN from a volume
       patch_size: [320, 320, 1]
       samples_per_volume: 8
       queue_length: 200
       enable_slab_mode: false
       enable_slice_2d: false
       val_whole_volume: false   # with enable_slice_2d: validation/test serve whole volumes
       num_synthetic_samples: 10

     loader:                     # how they reach the GPU
       batch_size: 4
       num_workers: 4
       persistent_workers: true  # default; forced off for 0-worker and single-pass loaders
       reserved_cores: 2         # worker ceiling = max(1, cpus_per_rank - reserved_cores)
       prefetch_factor: auto     # or an int >= 1: batches per worker (plain route), subjects per worker (queue route)
       pin_memory: true

     processing:                 # what is done to the VALUES
       enable_kspace_normalization: false
       kspace_percentile: 0.99   # a FRACTION, not a percent
       kspace_scale_domain: kspace
       kspace_scale_reference: target   # or input: measure the scale on what deployment sees
       enable_log_scaling: false
       log_scaling_center_fraction: 0.25
       normalization_type: none
       normalization_kwargs: {}
       enable_image_normalization: false
       enable_image_rescale: false
       rescale_range: [-1.0, 1.0]
       rescale_percentiles: [0.0, 100.0]
       data_range: null
       transforms: []

     domain:                     # what representation comes out
       output: image             # image | kspace | complex_image | ...
       target_channels: 1
       input_artifact: null
       target_artifact: null
       graph_type: null
       enable_graph_encoding: false

     coils:                      # coil combination
       processing_mode: none     # rss | flatten | sense | svd | none
       num_virtual_coils: 4
       svd_calibration_lines: null
       whitening:                # ZCA coil whitening at the chain head
         enabled: false
         source: committed       # committed (M4Raw matrix) | scan (noise_covariance_root store)
       dropout:                  # train-only coil dropout, before the whitening
         probability: 0.0
         min_coils: 2
       eval_keep: null           # coils kept at validation and predict, e.g. [0, 1, 2]
       eval_keep_reference: full # full | subset; what an eval_keep pass is scored against

     expose:                     # opt-in extra batch keys (all default false)
       acquisition_params: false
       scanner_id: false
       site_id: false
       field_strength: false
       field_strength_target: true    # the one expose_* that defaults ON
       conformal_jacobian: false
       cortex_flatten_grid: false
       glm_design_matrix: false

``loader.prefetch_factor`` is the one prefetch knob. On the plain DataLoader route (and
for the validation loader, which is always plain) ``auto`` is torch's 2 and an int is
batches per worker. On the patch-queue route it is the ``prefetch_factor`` of the loader that
feeds subjects to the training ``tio.Queue``: a refill needs
``ceil(queue_length / samples_per_volume)`` subjects, and torch's default of 2 per
worker leaves most of them to load while the GPU waits (#2673), so ``auto`` sizes it
to one refill, ``ceil(ceil(queue_length / samples_per_volume) / num_workers)``,
never below 2. The value changes how many subjects are in flight, not which are
drawn or their order. It costs host RAM of ``(prefetch - 2) x num_workers`` whole
subjects over the old default. The resolved value is logged at build as
``[QUEUE] Train queue subject prefetch: declared=..., resolved=...``. ``data.sampling.subject_prefetch``
no longer exists; a YAML that sets it fails validation.

``coils.whitening`` mixes every coil-carrying key (input, target, the held-out and
measured k-space, ``sensitivity_complex``) by the Hermitian ``Sigma^{-1/2}`` before the
k-space normalisation, so the served noise is unit per coil and its level after the
normalisation is ``1 / kspace_scale``. It requires ``coils.processing_mode: none`` and
``physics.data_consistency.noise_sigma_source: whitened``, and that source requires it.
``source: scan`` reads each scan's ``Sigma`` from ``data.noise_covariance_root`` (a group
missing from the store raises). The val chain publishes ``Sigma^{1/2}`` as
``coil_unwhitener``, and cold-diffusion predict maps its output back to raw coils with it.

``coils.dropout`` (train chain) and ``coils.eval_keep`` (val chain, so predict too) zero
the dropped physical coils in every coil-carrying key, renormalise the maps to unit
coil-RSS and zero the dropped rows and columns of ``noise_covariance``, before the
whitening. The whitening then uses the kept block's own ``Sigma_KK^{-1/2}``. The coil count
stays fixed, so batches collate; the kept set is published as ``coil_keep``. Both require
``coils.whitening.enabled`` and a ``coil_agnostic`` backbone (``sense_combined_unet``),
and are refused at load otherwise.

``coils.eval_keep_reference`` says what an ``eval_keep`` pass is scored against. With
``full`` (the default), ``coil_subset`` keeps the unmasked target as ``target_full_coil``,
which is normalised with the target but never whitened.

The image metrics (the main pass, the zero-filled baseline and the measured-map family) then
compare two combined images:

- the full-coil target, combined with maps estimated from its own ACS;
- the prediction's kept coils, combined with the same maps restricted to them (the measured-map
  family uses its measured maps instead), each side divided by its coverage ``sum |S|^2``
  (``coil_combine_sense``).

Both sides are scored only on the **kept support**: the pixels where the kept coils' coverage
reaches 0.01 of the full-coverage peak, and ``val_kept_coverage_fraction`` reports the share of
the object support it holds. Every image metric is normalised over that support, not over the
grid, so a row that keeps fewer coils gains nothing from its smaller support:

- ``mse`` and ``nmse`` are sums over the support;
- ``psnr`` comes from that ``mse``, with the usual data range;
- ``ssim`` is the Gaussian SSIM map averaged over the support eroded by the window radius.

These are the only image metrics a ``full`` row scores. Other configured image metrics are not
scored on it, and an arm that configures none of the four is refused at the first scored batch. On that
support a perfect subset reconstruction reads as the full-coil image, so a row measures the
reconstruction rather than the coverage the dropped coils took with them. Maps renormalised over
the kept coils alone return ``rho * |S_kept|``, a coverage shading. The measured-map family
carries that shading by construction, because measurement-only maps cannot know the dropped
coils' share.

Under ``full`` every ``eval_keep`` row takes this path, including one that keeps every coil, so
rows differ only by the kept coils. Score the all-coils row with ``eval_keep`` listing every coil.

The loss, the per-coil k-space metrics (ring judge, gain, spread, bin errors) and the
measurement-aware functionals are defined per coil, so they stay on the kept coils of the target.
A dropped coil's zero prediction is never compared with a non-zero target.

Only ``validation.scoring.output_transform: ifft_sense_adjoint`` with
``validation.sampling.ensemble_samples: 1`` has this pairing; anything else is refused at load.
``subset`` scores every metric against the masked target. The choice and the reading of each
metric family are stamped in the snapshot provenance under ``coil_subset``.

Naming inside ``pairing:`` is deliberately un-prefixed.  ``contrasts`` is **not**
renamed to ``input_contrasts``, because singular-vs-plural would be the only
thing distinguishing it from the adjacent ``data.input_contrast`` normalization
block.  The block prefix already carries that meaning.

**Dataset types** (``dataset_type``) — the complete accepted set, from the
field validator:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Value
     - Description
   * - ``kspace``
     - Raw k-space H5 (FastMRI-style single/multi-coil)
   * - ``m4raw``
     - M4Raw 0.3T multi-contrast (repetition-aware)
   * - ``nifti``
     - NIfTI volumes (3D or 2D+time)
   * - ``nifti_paired``
     - Paired NIfTI (input + target directories)
   * - ``contrast_aware_paired``
     - Paired records carrying per-contrast metadata. **Also requires**
       ``data.input_contrast`` and ``data.target_contrast`` (each at least a
       ``name:``) — these are ``ContrastConfigSchema`` normalization specs,
       not the ``pairing.contrasts`` filter.
   * - ``npy_slice``
     - Pre-extracted ``.npy`` slices
   * - ``image``
     - Generic 2D image directory
   * - ``dicom``
     - Clinical DICOM series
   * - ``synthetic``
     - Physics-simulated synthetic MRI
   * - ``graph_mri``
     - Graph-encoded MRI (see ``domain.graph_type``)
   * - ``preprocessed``
     - A ``*_image/`` preprocessing output tree
   * - ``pde_synthetic``
     - PDE-generated fields (PINN arms)
   * - ``quantitative``
     - Quantitative maps (T1/T2/PD)
   * - ``cine``
     - Cardiac cine (2D+t)
   * - ``bart_kspace``
     - BART-format k-space
   * - ``bids_paired``
     - BIDS-layout paired low/high field
   * - ``png_paired``
     - Paired PNG (input + target)
   * - ``field_ref``
     - Field-strength reference volumes
   * - ``ismrmrd_kspace``
     - ISMRMRD-format raw k-space
   * - ``oracle_bssfp``
     - Oracle bSSFP simulation
   * - ``mrixfields``
     - MRIxFields multi-field cohort

**Coil channel arithmetic:**

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - ``data.coils.processing_mode``
     - ``in_channels``
     - Notes
   * - ``rss``
     - 1
     - Root-sum-of-squares → magnitude
   * - ``flatten``
     - ``2 × num_coils``
     - Real + imaginary per coil
   * - ``sense``
     - 2
     - SENSE-combined complex (real + imag)
   * - ``none``
     - ``num_coils``
     - Raw coil images


---

``model:`` — ModelConfigSchema
================================

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Description
   * - ``model_type``
     - ``"standard_unet"``
     - Generator registry key (see :doc:`models_reference`)
   * - ``in_channels``
     - ``1``
     - Must match ``data.in_channels``
   * - ``out_channels``
     - ``1``
     - Must match ``data.out_channels``
   * - ``discriminator_type``
     - ``"patch_gan"``
     - Discriminator registry key (GAN mode)
   * - ``model_kwargs``
     - ``{}``
     - Extra kwargs to the generator's constructor
   * - ``pretrained_encoder``
     - ``null``
     - Path to encoder checkpoint
   * - ``freeze_encoder``
     - ``false``
     - Freeze encoder weights during training
   * - ``initialization``
     - ``{scheme: default}``
     - Weight initialisation of the generator; see `model.initialization`_ below

Example:

.. code-block:: yaml

   model:
     model_type: kspace_cold_diffusion_generator
     in_channels: 2
     out_channels: 2
     model_kwargs:
       num_timesteps: 1000
       rician_noise_std: 0.05

``model.initialization``
------------------------

Re-initialises the generator's convolution and linear weights once, after construction and
before any warm start, EMA restore or resume. A checkpoint or EMA restore therefore overwrites
the scheme. Without the block, or with ``scheme: default``, nothing is drawn or written and the
generator starts from exactly the weights it has today.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - ``scheme``
     - Reads
     - Draw
   * - ``default``
     - nothing
     - each module keeps its own initialisation
   * - ``kaiming_normal``
     - ``nonlinearity``, ``negative_slope``, ``mode``, ``bias``, ``targets``
     - ``N(0, gain^2 / fan)``, with ``fan`` = fan-in or fan-out per ``mode``
   * - ``kaiming_uniform``
     - as ``kaiming_normal``
     - uniform with the same variance
   * - ``xavier_normal``
     - ``nonlinearity``, ``negative_slope``, ``bias``, ``targets``
     - ``N(0, gain^2 * 2 / (fan_in + fan_out))``
   * - ``xavier_uniform``
     - as ``xavier_normal``
     - uniform with the same variance
   * - ``orthogonal``
     - ``nonlinearity``, ``negative_slope``, ``bias``, ``targets``
     - orthonormal rows or columns scaled by the gain
   * - ``trunc_normal``
     - ``std``, ``bias``, ``targets``
     - ``N(0, std^2)`` truncated to ``[-2, 2]``

The fields: ``nonlinearity`` (``linear``, ``relu``, ``leaky_relu``, ``tanh``, ``sigmoid``,
``selu``; required by every scheme that reads it, it sets the gain through
``torch.nn.init.calculate_gain``), ``negative_slope`` (required with ``leaky_relu`` and refused otherwise),
``mode`` (``fan_in`` or ``fan_out``, default ``fan_in``; fans follow ``torch.nn.init``, so a
transposed convolution's ``fan_in`` is ``out_channels / groups * kernel``), ``std`` (default
``0.02``, at most ``0.5`` because the truncation bounds are absolute),
``bias`` (``zeros`` or ``keep``, default ``zeros``) and ``targets`` (default
``[conv, linear]``). A field the chosen scheme does not read must stay at its default, and an
unregistered scheme name is refused at load. ``model_kwargs.weight_init`` together with a
non-default scheme is refused as two owners of the same thing. A complex layer draws its real
and imaginary parts so that ``E|w|^2`` matches the real scheme's variance.

The scheme writes only layer types registered exactly (``nn.Conv1d/2d/3d``, their transposes,
``nn.Linear``, ``ComplexConv2d``, ``ComplexConvTranspose2d``, ``ComplexLinear``). It never
re-initialises:

* modules marked with ``mark_init_protected``, which covers the zero or identity gates
  (timestep and geometry gains, FiLM projections, zero-initialised attention outputs) and
  weights loaded from a pretrained model in a constructor;
* every KAN layer, declared by type, which owns its spline initialisation; plain convolutions
  in the blocks around KAN layers are still written;
* norms, embeddings and raw ``nn.Parameter`` tensors, which are not registered layer types,
  nor a subclass of a registered type that is not registered itself;
* parametrised weights and frozen (``requires_grad=False``) weights.

A targeted weight that is constant, constant per channel, an identity or Dirac pattern, or a
single element, or a bias outside the default ``|b| <= 1/sqrt(fan_in)`` range, is refused as
an undeclared deliberate initialisation; mark that module instead. A non-default scheme is
also refused for a model that builds layers after construction, and by the strategies that
build a generator outside the model builder (CycleGAN, StarGAN v2, the pipeline strategy, and
CUT when it falls back to its own generator). Discriminators keep their constructor
initialisation. The
draws come from a separate CPU generator seeded from ``run.seed``, so the global random stream
is unchanged.

The run records the block in ``provenance.json`` under ``initialization``: ``declared`` is the
block as loaded, and ``applied`` holds the scheme, the resolved parameters and gain, the stream
seed, the count of re-initialised tensors per layer type, the skipped and protected parameters
with their reasons, and ``initial_weights_sha256``, a hash of the weights before any restore.


---

``optimization:`` — OptimizationConfigSchema
==============================================

Five named sub-blocks, plus the scheduler keys that are still flat:

.. code-block:: yaml

   optimization:
     optimizer:
       type: adamw
       learning_rate: 2.0e-4
       weight_decay: 1.0e-4
       betas: [0.9, 0.999]
     gradient:
       accumulation_steps: 2
       enable_checkpointing: false
       clip: {enabled: true, method: norm, value: 1.0}
     precision:
       enabled: true
       dtype: bfloat16
     compile:
       enabled: false
     memory:
       enable_monitoring: false

     # still flat -- see the scheduler note below
     lr_scheduler_strategy: cosine
     scheduler: {T_max: 50000, eta_min: 1.0e-6, warmup_steps: 500}

``optimizer:``

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Key
     - Default
     - Description
   * - ``type``
     - ``"adamw"``
     - Closed vocabulary (``OptimizerType``); an unknown name raises at load.
   * - ``learning_rate``
     - ``1e-5``
     - Base LR. Multiplied per role for GAN TTUR.
   * - ``generator_learning_rate`` / ``discriminator_learning_rate``
     - ``None``
     - Explicit per-role LR; overrides the base × multiplier.
   * - ``weight_decay``
     - ``1e-4``
     - Forwarded only to optimizers whose signature accepts it.
   * - ``beta1`` / ``beta2`` / ``betas``
     - ``0.5`` / ``0.999`` / ``None``
     - ``betas`` wins; declaring both with different values raises.
   * - ``discriminator_betas``
     - ``None``
     - Beta pair for the discriminator's optimizer only; unset, it uses the generator's.
       See :ref:`critic-loss-scaling-and-lazy-r1`.
   * - ``eps``, ``momentum``, ``nesterov``, ``amsgrad``
     - see schema
     - Dropped silently if left at default and unaccepted; **raises** if declared.
   * - ``kwargs``
     - ``{}``
     - Escape hatch, validated against the optimizer's signature.
   * - ``param_groups``
     - ``None``
     - Per-prefix overrides. A key matching zero parameters raises.
   * - ``lookahead``
     - ``{enabled: false}``
     - Wrapper applied after the base optimizer is built.

``gradient:`` — ``accumulation_steps`` (1), ``enable_checkpointing`` (false),
``detect_anomalies`` (false), and ``clip: {enabled, method, value}``.

``precision:`` — ``enabled`` (false) and ``dtype``. Note the third state:
``dtype: float32`` disables AMP even when ``enabled: true``. The fp32 backend
policy lives here too: ``allow_tf32`` (false; TF32 for cuBLAS matmuls and cuDNN
convolutions) and ``float32_matmul_precision`` (``highest``; ``high`` or
``medium`` only with ``allow_tf32: true``). The default is true fp32 on every
GPU family; see :doc:`training_throughput`.

``compile:`` — ``enabled`` (false), ``mode``, ``backend``, ``fullgraph``,
``dynamic``. Compilation failure raises rather than falling back to eager.

``memory:`` — ``enable_monitoring``, ``safety_margin``.
Diagnostics only.

.. admonition:: A declared scheduler family is honoured with or without a dict
   :class: note

   ``optimization.lr_scheduler_strategy: cosine`` resolves on its own. Its
   period defaults to the number of steps the main scheduler takes in the run:
   ``training.max_iterations // gradient.accumulation_steps`` optimizer steps,
   less ``warmup_steps``. An epoch-bounded run (``max_iterations: -1``) must
   declare ``T_max``. A ``scheduler:`` dict is only needed to *parameterise*
   the family.

   The cosine is ``MonotoneCosineLR``: closed form in the step count, held at
   ``eta_min`` past ``T_max``, and on resume it keeps the configured ``T_max``
   and ``eta_min`` rather than the checkpoint's, so a run resumed under a longer
   budget continues its decay instead of restarting it.

   The field carries ``default="cosine"``, so every resolved config presents a
   family name. Only a name you actually declared is honoured — declare neither
   key and the run resolves to no scheduler.

.. admonition:: A warmup-bearing name must declare a warmup length
   :class: warning

   ``warmup_cosine``, ``warmup`` and ``linear_warmup`` name two things: a decay
   family and a warmup. The alias table resolves only the decay half — the
   warmup comes from the wrapper that ``warmup_steps`` selects — so one of
   these names without a warmup length **raises**. Declare
   ``optimization.warmup_steps`` (or ``scheduler.warmup_steps``) above zero,
   or name the decay family (``cosine``) directly.

.. admonition:: AMP + NaN Gradients
   :class: warning

   On V100 GPUs, ``float16`` AMP can produce NaN gradients in complex
   loss compositions. Use ``precision.dtype: bfloat16`` or
   ``precision.enabled: false`` if training is unstable. K-space losses are
   most susceptible.


---

``training:`` — TrainingStrategyConfigSchema
=============================================

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Description
   * - ``training_mode``
     - ``"reconstruction"``
     - Strategy dispatch key (see :doc:`strategies_reference`)
   * - ``seed``
     - ``42``
     - Global random seed
   * - ``max_iterations``
     - ``100000``
     - Total training iterations. **Three different mechanisms can produce this
       number**, so the launch banner names which one did:
       ``[Pipeline] Starting training for N iterations (budget source: …)``.
       The sources are this key as the config file declares it, an
       ``--override``/``-O training.max_iterations=…`` on the command line, or
       -- when the key is absent or non-positive -- ``training.epochs`` x the
       train-loader length, derived at runtime. Sanity-check mode is a fourth:
       it *forces* 5000 **after** overrides are applied, so it reports itself
       along with the budget it replaced (``sanity-check mode (forced;
       overrides the 30000 from …)``). Without that attribution a log showing
       ``5000`` could not distinguish an operator's ``-O …=5000`` from the
       mode's hardcoded 5000. The banner deliberately does **not** claim the operator
       typed the override: ``main.py`` injects overrides of its own and the
       smoke dispatcher injects ``training.max_iterations=<cap>``, all by the
       same route. Its claim is the one that matters -- *this value did not
       come from the config file*.
   * - ``iteration_budget_scope``
     - ``"per_rank"``
     - How ``max_iterations`` is read under ``world_size > 1``. ``per_rank``
       (the default) means **every rank runs the
       full count** -- data parallelism buys effective batch, not a shorter
       run, so a 4-GPU launch costs ~4x the GPU-hours for ~1x the wall-clock.
       ``global`` would divide the bound by ``world_size`` and currently
       **raises**: nothing shards the stream, and dividing the
       bound silently reshapes every iteration-keyed schedule (the diffusion
       curriculum, the EMA horizon, the validation cadence).
   * - ``log_interval``
     - ``50``
     - Log every N steps
   * - ``save_images_interval``
     - ``1000``
     - Save validation images every N steps

**Paradigm sub-schemas** (nested under ``training:``):

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Sub-key
     - Schema file
   * - ``training.diffusion``
     - ``training/base.py``
   * - ``training.gan``
     - ``training/gan.py``
   * - ``training.vae``
     - ``training/vae.py``
   * - ``training.reconstruction``
     - ``training/reconstruction.py``
   * - ``training.ssl``
     - ``training/ssl.py``
   * - ``training.meta_learning``
     - ``training/meta_learning.py``
   * - ``training.tto``
     - ``training/tto.py``
   * - ``training.geomamba_ulf``
     - ``training/geomamba_ulf.py``


---

``losses:`` — LossConfigSchema
================================

Replaces all legacy ``objectives:`` + ``lambda_*`` flat keys.

.. code-block:: yaml

   losses:
     policy:                       # how the objective is ASSEMBLED, not which terms
       output_domain: image        # image | complex_image | kspace | latent
       exclude_defaults: []        # e.g. ['mse'] drops the paradigm's implicit MSE
     image_losses:
       - name: l1
         weight: 10.0
         enabled: true
     kspace_losses:
       - name: data_consistency
         weight: 1.0
         enabled: true
     complex_losses:
       - name: complex_l1
         weight: 0.5
         enabled: true

**Domain routing:**

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - ``output_domain``
     - Active Lists
     - Notes
   * - ``image``
     - ``image_losses``
     - Direct image-space
   * - ``complex_image``
     - ``image_losses`` + ``complex_losses``
     - FFT bridge inserted
   * - ``kspace``
     - ``kspace_losses`` + ``complex_losses``
     - Image losses skipped
   * - ``latent``
     - ``latent_losses``
     - Post-encoder losses. **No bridge exists into a latent** — the encoder that
       would produce one is a learned map, not a transform — so this row is the
       only one whose Active Lists column is exclusive. Declaring
       ``latent_losses`` alongside a kspace/image output raises.

**LossComponentConfig fields:**

.. list-table::
   :header-rows: 1
   :widths: 18 12 70

   * - Field
     - Default
     - Description
   * - ``name``
     - *required*
     - Registry key (see :doc:`losses_reference`)
   * - ``weight``
     - ``1.0``
     - Loss weight λ
   * - ``enabled``
     - ``true``
     - Set ``false`` to skip without removing
   * - ``kwargs``
     - ``{}``
     - The loss's constructor arguments other than the prediction and target tensors, by the registered name. An unknown key, or one the building strategy fixes itself, raises naming the loss and the accepted set. ``losses.entry_kwargs`` in the run record holds the declared kwargs only; ``losses.strategy_fixed_kwargs`` holds the arguments the strategy fixes itself. On ``helmholtz_pde``, ``k_sq`` is in coordinate^-2 (the PINN's SIREN differentiates in [-1, 1] coordinates) and must be > 0 under ``physics.pinn.pde_type: helmholtz`` and is refused (as is 0 under helmholtz) otherwise; the PINN strategy runs ``laplace`` (default) and ``helmholtz``. A wavenumber of k_pix rad/pixel on an N-pixel axis is ``k_sq = (k_pix * (N - 1) / 2)^2``. The PINN strategy reads them for its four terms (``helmholtz_pde``, ``data_consistency``, ``magnitude_tv``, ``unit_norm_coil``).

.. admonition:: Common Misconfiguration
   :class: warning

   ``output_domain: image`` + only ``kspace_losses`` = **all losses silently skipped**.


.. note::

   ``output_domain`` and ``disable_default_losses`` live in ``policy:`` — read
   ``config.losses.policy.output_domain``.

   ``disable_default_losses`` becomes ``exclude_defaults`` rather than being
   inverted to ``enable_default_losses``. The naming rule forbids a negated
   boolean, but this field is a ``list[str]`` of loss **names** — inverting it is
   meaningless, since ``enable_default_losses: ['mse']`` would read as "enable
   ONLY mse", the opposite of a filter. ``exclude_`` states the sense with
   nothing to invert.

---

``physics:`` — PhysicsConfigSchema
=====================================

.. list-table::
   :header-rows: 1
   :widths: 38 15 47

   * - Key
     - Default
     - Description
   * - ``data_consistency.enabled``
     - ``false``
     - Enable k-space data consistency
   * - ``data_consistency.method``
     - ``"hard"``
     - Which DC layer to build; must be a member of
       ``VALID_DC_METHODS``. ``hard`` is the projection default.
   * - ``data_consistency.weight``
     - ``1.0``
     - Soft-DC trust parameter only (``lambda_init`` / ``beta`` / ``hf_lambda``
       depending on family). **Inert under** ``method: hard``, whose blend is
       weight 1.0 by construction.
   * - ``data_consistency.train_noise_level``
     - ``0.01``
     - Noise added to measured k-space during training. Read by ``hard`` and
       the ``SimpleDataConsistency`` fallback; inert under the soft families.
   * - ``data_consistency.eval_noise_level``
     - ``0.005``
     - Same, at inference. Same readership as ``train_noise_level``.
   * - ``data_consistency.noise_type``
     - ``"gaussian"``
     - Only ``gaussian`` is implemented; anything else raises at construction
       rather than degrading silently.
   * - ``data_consistency.apply_at_predict``
     - ``false``
     - Hard projection onto the measured k-space as the last step of
       ``infer``. Read by the inference strategies only, so independent of
       ``enabled`` and ``method``. Needs the ``mask`` dataset of an HDF5 input
       and a k-space input route; raises when either is missing. See
       :doc:`running_pipelines`.
   * - ``kspace.enforce_hermitian_symmetry``
     - ``true``
     - Conjugate symmetry for real output
   * - ``b0_range_hz``
     - ``200.0``
     - ±B0 range in Hz
   * - ``b1_min``
     - ``0.5``
     - Minimum B1 scale
   * - ``b1_max``
     - ``1.5``
     - Maximum B1 scale

.. important::

   ``data_consistency.enabled: true`` is REQUIRED for all reconstruction
   experiments to prevent identity-mapping collapse.

.. note::

   **DC configuration SSOT (single source of truth).**
   ``physics.data_consistency`` is the only authoritative location for DC
   behaviour. Legacy YAML keys ``model.model_kwargs.dc_method`` and
   ``model.model_kwargs.dc_weight`` are still tolerated, but the
   ``ModelBuilder`` reconciles them against ``physics.data_consistency``
   on every build and raises :class:`ValueError` on disagreement
   (see :mod:`spectramr.infrastructure.training.builders.model_builder`,
   ``_reconcile`` helper). Generators that consume ``dc_method`` via
   ``**kwargs`` (e.g. :class:`~spectramr.models.generators.kspace_cold_diffusion_generator.KSpaceColdDiffusionGenerator`)
   are also reconciled — the contract inspector adds a ``"**kwargs"``
   sentinel for generators that accept arbitrary keyword arguments.


---

``checkpoint:`` — CheckpointConfigSchema
==========================================

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Description
   * - ``enabled``
     - ``true``
     - Enable checkpoint saving
   * - ``save_interval``
     - ``1000``
     - Save every N steps
   * - ``keep_last_n``
     - ``5``
     - After every step save, keep the N highest-step checkpoints
       (``step_NNNNNNNN.<format>``, every format of a step counted once) in
       ``<training.output_dir>/checkpoints`` and delete the older ones. ``best.<format>``
       and any other file are never touched, and neither are steps above the save that
       triggered the sweep. Must be ``>= 1``. Under DeepSpeed each pruned step's ZeRO tag
       directory (``checkpoints/deepspeed/<model>/step_NNNNNNNN``) is deleted with it; the
       ``best`` tag, the tag DeepSpeed's ``latest`` file names, and any directory not
       spelled like a step tag are kept. If the tag just written is not visible from rank
       0 (node-local storage), nothing is deleted and a warning is logged.
   * - ``best_metric_name``
     - ``"val_psnr"``
     - Metric for best-checkpoint selection
   * - ``best_metric_mode``
     - ``"max"``
     - ``max`` (PSNR/SSIM) or ``min`` (LPIPS/MSE)
   * - ``load_optimizer_state``
     - ``true``
     - On resume, restore the optimizers (including each multi-stage
       ``stage:<name>`` optimizer and the DeepSpeed engine's own). ``false`` restarts
       them from the configured values.
   * - ``load_scheduler_state``
     - ``true``
     - On resume, restore the LR schedulers
   * - ``format``
     - ``"safetensors"``
     - File format of every checkpoint the run writes: ``safetensors`` (no pickle),
       ``pt`` or ``pth`` (the same ``torch.save`` container). A resume reads each file in
       whatever format it has.
   * - ``async_write``
     - ``false``
     - Write checkpoint files and apply ``keep_last_n`` on a background thread; the
       state is copied to CPU on the training thread first. A failed write still stops
       the run, at the next save or at the end of training.
   * - ``produced_by_arm``
     - ``null``
     - Name of the upstream campaign arm that builds this arm's declared
       checkpoint. When set, the ``checkpoint_existence`` audit defers a
       still-absent, campaign-artefact-rooted checkpoint (info-pass under
       ``--strict``) instead of hard-failing — see
       :doc:`audit_ladder_user_guide`.

.. tip::

   For perceptual quality, use ``best_metric_name: val_lpips`` +
   ``best_metric_mode: min``.

.. note::

   **The whole** ``checkpoint:`` **block is optional.** A config that omits it
   receives a default ``CheckpointConfigSchema`` (every sub-field above is
   defaulted), so :func:`spectramr.bootstrap.build_container` builds a working
   checkpoint store rather than aborting.
   Declare the block only to override the defaults (e.g. ``save_interval``).
   Checkpoints are always written to ``<training.output_dir>/checkpoints``; the
   retired ``checkpoint_dir`` and its ``save_dir`` alias are refused at load
   (#2842).


---

``validation:`` — ValidationConfigSchema
==========================================

Seven sub-blocks, in the order a reader asks: *how often* (``schedule``), *on
what* (``loader``), *measuring what* (``metrics``), *failing on what*
(``gates``), *at which severities* (``cascade``), plus ``visualization`` and
diffusion-only ``sampling``. Every value below is the live schema default.

.. code-block:: yaml

   validation:
     enabled: true                       # see the inert-knob warning below
     split: 0.2                          # see the inert-knob warning below

     schedule:
       interval_steps: 1000              # validate every N steps
       on_epoch: true                    # also validate at each epoch end
       interval_epochs: 1                # ...every N epochs, in epoch mode

     loader:
       batch_size: null                  # null inherits the training batch size
       chunk_size: 2                     # micro-batch for chunked val inference
       num_batches: null                 # null = all batches
       num_samples: null                 # null = all samples
       shuffle: false

     scoring:                            # named `scoring`, not `metrics` -- see the note
       compute: null                     # e.g. [psnr, ssim]; null inherits training.metrics
       primary: psnr                     # early stopping / model selection
       domain: null                      # 'image' | 'kspace' | null to auto-detect
       output_transform: null            # 'ifft_magnitude' | 'ifft_mag_combine' | 'fft'
       change_probe: null                # injected change for the change_* metrics: {relative_change, blob_sigma_px, spacing_px, foreground, earlier_visit, pair_difference: {method, params, debias}}
       downstream_segmentation: null     # frozen segmenter scoring validation: {checkpoint, config}; see segmentation.rst
       coil_manifold_projection: false   # project a k-space output onto s s^H before scoring; needs coil maps
       coil_support_metrics: false       # mse, nmse, psnr, ssim also inside the coil-map support: val_support_<m>, val_zf_support_<m>
       measurement_maps: off             # 'off' | 'metrics': kspace_cold_diffusion only; adds val_<m>_measmaps scored with maps from the masked measurement
       recorrupted_inference: null       # R2R arms only: {samples: J, alpha | angle_deg}; score the mean over J recorruptions
       test_time_optimization: null      # bloch_parameter_bottleneck + data.coils.keep_measurement: {objective: bloch_signal, weight, steps, learning_rate}; SGD on the log-space maps before scoring (T1w slices skipped); refused by infer
       enable_image_metrics: true

     visualization:
       enabled: false
       interval: 1000

     sampling:                           # diffusion paradigms only
       steps: null                       # null falls back to training.diffusion.sampling_steps
       enable_multistep_cold: false
       sweep: null                       # {axis: nfe | cfg, values: [4, 8, 16]}: one extra held-out test
                                         # pass per value on the same weights -> sampler_sweep.json beside
                                         # final_eval.json, drawn as psnr_vs_nfe / psnr_vs_cfg. Values >= 1,
                                         # strictly increasing (integers <= timesteps for nfe); cfg only for
                                         # field_guided_diffusion. Refused at launch where the validation
                                         # sampler cannot take the argument (sampler_sweep_admission).

     cascade:                            # diffusion paradigms only
       levels: null                      # null = framework default (2, 8, 32)

     gates:                              # checks that can FAIL a run, not just measure it
       input_dependence_tol: null        # L4 measurement-independence (DC-blob) gate
       held_out_severity_eval: false
       held_out_severity_grid: null      # multipliers > 1 of the training severity (needs the switch on)
       held_out_accelerations: null      # diffusion only: rungs above base_acceleration, off cascade.levels;
                                         # val_<m>_heldout_<R>x
       held_out_severity_axes: null      # axes a level scales; null = motion, b0, b1 the simulator reads
       held_out_twin: null               # {levels: [1.0, 1.25, ...], twin: <digital_twin>}: a degradation-only
                                         # twin on the loaded input, val_<m>_valtwin_x<s>; not with a grid.
                                         # Corrupts in the domain the loader serves: k-space input takes
                                         # noise, spike_noise and rf_zipper only, on its acquired samples
       hallucination_test:
         enabled: false                  # diffusion cascade only; the audit rejects it elsewhere
         method: feature_insertion       # | lesion_swap | edge_jitter
         n_features: 5
         interval_validations: 4

     empty_cache_before_validation: true

On a ``physics.multi_acquisition`` arm a held-out severity level scales the
multi-acquisition simulator, and two of its constants are declared knobs:

.. code-block:: yaml

   physics:
     multi_acquisition:
       b1_range: null            # [lo, hi] B1 transmit scale; double_angle/afi/bloch_siegert
                                 # (null = [0.7, 1.3]) and mrf (null = no B1 field)
       temporal_noise_std: null  # lowrank_temporal only; noise std / clean std (null = 0.1)

Both are refused on a method that does not read them, and ``b1_range`` needs
``0 < lo <= hi``. The ``b1`` axis scales the deviation from 1, so ``[0.95, 1.05]``
at level 3 is ``[0.85, 1.15]``, and a level that drives ``lo`` to 0 or below is
refused. The ``noise`` axis multiplies ``temporal_noise_std`` and is refused
once the temporal SNR ``20 log10(1/std)`` falls below 1 dB. MRF draws its B1 field
after the tissue field, so declaring ``b1_range`` leaves the supervision target's
realisation unchanged. MRF does not read ``b0``: spoiled-GRE MRF at a fixed TE
carries B0 only as a common phase, which the magnitude transient discards, so a
``b0`` level on an MRF arm is refused with that reason. The values the simulator
trains with are stamped in the run provenance under
``digital_twin.training_values``. Leaving both knobs ``null`` reproduces the
synthesis of earlier runs exactly.

The held-out switch and its levels are declared together, and both directions are
**refused at load time**: ``held_out_severity_eval: true`` with none of
``held_out_severity_grid``, ``held_out_accelerations`` or ``held_out_twin``, and any
of them (or ``held_out_severity_axes``) declared with the switch off. The twin under
``held_out_twin.twin`` may not declare ``degradation_ranges`` or name a registry
operator in ``progressive_degradations``: a level scales the twin's nominal
strengths alone. A diffusion arm declares its held-out rungs as
``held_out_accelerations``: finite and strictly increasing (refused at load), each
above ``undersampling.base_acceleration`` and off ``validation.cascade.levels``
(``spectramr audit`` and the strategy refuse any other). A diffusion arm that declares
``held_out_severity_grid`` is refused with the new key named. The grid's former location,
``model.model_kwargs.digital_twin_kwargs.held_out_severity_grid``, is retired and
refused at load with the canonical key named.

``validation.cascade.levels`` is the acceleration ladder the cascading
validation sweep evaluates — one pass per rung, each written as its own row of
``validation_metrics.csv`` (``acceleration_level`` / ``timestep`` as values)
and as flat ``val_<metric>_<R>x`` columns. Leave it ``null`` for the default
ladder.

Levels are deduplicated and sorted ascending, and an integral rung stays an
``int`` so ``val_psnr_2x`` does not become ``val_psnr_2.0x`` — the L4 gate and
the accel-gap stamp look those names up and do not raise on a miss. An empty
ladder, a rung below 1x, a non-finite value and a boolean are all **refused at
load time**. Under ``undersampling.schedule_type: step`` a rung outside
``undersampling.acceleration_range`` has no timestep inverse and is skipped at
runtime; ``spectramr audit`` warns before the launch.

.. warning::

   ``schedule.interval_steps`` must not exceed ``training.max_iterations``.

   The loop gate is a bare ``iteration % interval_steps == 0``. Unlike its two
   sibling intervals (``logging.intervals.log`` and
   ``metrics.train_metric_interval``), it has **no** unconditional
   first/last-iteration force, so an interval above the budget produces *zero*
   validation events: early stopping never evaluates, no best checkpoint
   is written, and the run still exits reporting success.
   ``_execute_training_loop`` therefore rejects that combination at startup with
   a ``ConfigurationError``, unless ``on_epoch`` supplies events instead.

   ``interval_steps == max_iterations`` is legal but degenerate — validation
   runs exactly once, on the final iteration — and logs a warning: early
   stopping cannot act on a single event, and any validation-time failure costs
   the whole budget before it is seen.

   This is not a Pydantic validator because the budget lives in another block
   and can be derived from ``training.epochs`` × loader length at runtime. Watch
   it whenever you shorten a run with ``-O training.max_iterations=…``: the
   override moves the budget while the interval stays put. Sanity-check mode is
   the one exemption — it *forces* ``max_iterations`` to 5000 after overrides are
   applied, so it warns instead of raising rather than veto a budget the arm
   never chose. That exemption is about the *mode's* budget only: if the
   interval also exceeds the budget the arm **declared**, sanity mode still says
   so and names it a defect, because that arm is fatal on a full-length run and
   an all-clear there would waste the early warning.

.. note::

   Read the canonical paths: ``config.validation.schedule.interval_steps`` for
   the cadence and ``config.validation.loader.batch_size`` for the batch size.
   The metric block is named ``scoring``.

.. note::

   ``empty_cache_before_validation`` is the one live ungrouped scalar. It calls
   ``torch.cuda.empty_cache()`` before each validation pass to free the training
   allocator pool (training usually holds most of VRAM; the EMA weight-swap
   transiently doubles parameter memory). Default ``true`` preserves the OOM-safe
   behavior; set ``false`` on memory-headroom runs to avoid the allocator re-grow
   cost on the next train step.


---

``logging:`` — LoggingConfigSchema
====================================

Nine sub-blocks: *what the run is called* (``identity``), *where lines go*
(``sinks``), *how often* (``intervals``), *which ranks write* (``distributed``),
*how progress shows* (``progress``), plus ``images``, ``tracking``, ``snapshots``
and ``report_cases``. Every value below is the live schema default.

.. code-block:: yaml

   logging:
     identity:
       experiment: default_experiment
       run: null                       # null derives a run name
       notes: null
       tags: {}

     sinks:                            # where lines go, and how much of them
       level: info                     # debug | info | warning | error | critical
       silent: false
       to_console: true
       console_stream: split           # split | stdout | stderr  (split: INFO to stdout, WARNING+ to stderr)
       to_file: true
       dir: ./logs

     distributed:                      # what the ranks of a torchrun launch write
       console_ranks: rank0            # rank0 | all
       secondary_level: error          # floor on ranks != 0 when console_ranks is rank0
       file_ranks: rank0               # rank0 | all (all: <name>.rank<N>.log per rank)

     progress:                         # a bar on a TTY, one tracking line per N iterations in the log
       mode: auto                      # auto | bar | lines | off
       log_every_n_iterations: 1500

     intervals:                        # every-N-steps cadences
       log: 100
       save: 100
       validation_images: 1            # every N validations
       anomaly_check: 100

     images:
       log_input: false
       log_validation: true
       log_difference: true            # |prediction - target|
       save_validation: true           # to disk, as opposed to the tracker
       max_per_batch: 4

     tracking:
       enabled: true
       service: tensorboard            # tensorboard | wandb
       enable_tensorboard: true
       tensorboard_dir: null

     snapshots:                        # per-step debug tensor/JSON dumps
       enabled: true
       interval_steps: 0               # 0 = every step, bounded by max_calls
       max_calls: 8                    # CALL budget per (run, tag) -- not a step bound
       save_images: true
       save_json: true
       log_steps: [0, 1, 2, 10]        # forces the diffusion anomaly LOG, not snapshots

     report_cases:
       enabled: true
       subdir: report_cases

     # wandb_project / wandb_entity: a non-null value RAISES; `null` (shown
     # here) is the only accepted declaration of either.
     wandb_project: null
     wandb_entity: null
     log_gradients: false

.. note::

   Read the canonical path ``config.logging.intervals.log``.

   The debug block is named ``snapshots``.

.. warning::

   **There is no Weights & Biases integration.** ``wandb_project`` and
   ``wandb_entity`` are the only fields that could configure one, and a
   non-null value **raises** — leave them unset or explicitly ``null``.
   Runs log to TensorBoard.

   ``logging:`` refuses a key it does not declare, except a few that old configs still
   set (``enable_wandb``, ``project_name``, ``log_level`` and others in ``DEAD_KEYS``):
   those load and **have no effect**. The names that work are ``sinks.level``,
   ``sinks.to_console``, ``sinks.to_file`` and ``intervals.log``.


---

``ema:`` — EMAConfigSchema
============================

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Description
   * - ``enabled``
     - ``false``
     - Enable EMA of generator weights
   * - ``decay``
     - ``0.999``
     - EMA decay coefficient
   * - ``update_frequency``
     - ``1``
     - Update EMA every N steps
   * - ``warmup_steps``
     - ``0``
     - Steps before EMA starts
   * - ``enable_adaptive_ema``
     - ``false``
     - Ramp from ``initial_decay`` → ``final_decay``
   * - ``initial_decay``
     - ``0.0``
     - Starting decay for adaptive EMA
   * - ``final_decay``
     - ``0.999``
     - Final decay

**Recommended for diffusion:**

.. code-block:: yaml

   ema:
     enabled: true
     decay: 0.9999
     warmup_steps: 5000
     enable_adaptive_ema: true
     initial_decay: 0.99
     final_decay: 0.9999


---

``early_stopping:`` — EarlyStoppingConfigSchema
=================================================

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Key
     - Default
     - Description
   * - ``enabled``
     - ``false``
     - Enable early stopping
   * - ``metric``
     - ``"val_psnr"``
     - Metric name to monitor
   * - ``mode``
     - ``"max"``
     - ``max`` or ``min``
   * - ``patience``
     - ``10``
     - Checks without improvement before stop
   * - ``patience_min_iterations``
     - ``5000``
     - Don't stop before this iteration count
   * - ``min_delta``
     - ``1e-4``
     - Minimum improvement threshold


---

Enum Catalog
============

All enums from ``src/spectramr/config/schemas/enums.py``:

**TrainingMode values** → see :ref:`strategies_reference` for strategy dispatch.

.. list-table:: Optimizer Types
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Notes
   * - ``adam``
     - Standard Adam
   * - ``adamw``
     - **Recommended** — decoupled weight decay
   * - ``sgd``
     - Use with ``lr_scheduler: cyclic``
   * - ``rmsprop``
     - Useful for RNN-based decoders

.. list-table:: LR Schedulers
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Behaviour
   * - ``cosine``
     - Cosine annealing — recommended for diffusion
   * - ``linear``
     - Linear decay to 0
   * - ``cyclic``
     - Cyclic LR (Smith 2015)
   * - ``constant``
     - No decay
   * - ``cold_mri``
     - MRI-specific curriculum schedule

.. list-table:: Noise Schedules
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Description
   * - ``linear``
     - β linearly spaced
   * - ``cosine``
     - Cosine — avoids collapse at t→T
   * - ``cold_mri``
     - Deterministic undersampling-based

.. list-table:: Prediction Types
   :header-rows: 1
   :widths: 25 75

   * - Value
     - Loss Target
   * - ``noise``
     - Predict added noise ε (DDPM)
   * - ``sample``
     - Predict clean x₀ (cold diffusion)
   * - ``velocity``
     - Predict velocity v (rectified flow)


---

Config Validation & Health Checks
====================================

Dry-run before allocating GPU:

.. code-block:: bash

   spectramr train --config experiments/<paradigm>/<your-arm>.yaml --dry-run

This resolves your config and runs the health checks without allocating a GPU or
reading the dataset. The checks cover:

- **Required sections are present.**
- **The model resolves.** ``model.model_type`` names a registered model, and
  that model can actually be constructed from the ``model_kwargs`` you gave it.
- **The strategy resolves.** ``training.training_mode`` names a registered
  training strategy.
- **Domains line up.** ``model.in_channels`` is consistent with
  ``data.coils.processing_mode`` and the dataset type, and
  ``losses.policy.output_domain`` matches the loss lists you populated.
- **Loss weights are sane** — no all-zero weighting, no weight on a loss list
  that is empty.
- **Physics is coherent.** In reconstruction modes, this is where an arm that
  never enforces ``physics.data_consistency.enabled`` is flagged.

Warnings are errors here: ``audit`` is ``--strict`` by default and a warning
exits non-zero. Fix the warning rather than suppressing it — see
:doc:`audit_ladder_user_guide`.

**CLI overrides** (without editing YAML):

.. code-block:: bash

   spectramr train --config experiments/<paradigm>/<your-arm>.yaml \
       --override "optimization.optimizer.learning_rate=5e-5" \
       --override "data.batch_size=16"

An override takes the same dotted path the key has in YAML, and is applied
before validation — so an override that produces an invalid config fails the
same way an invalid YAML file would, rather than at first use.


---

References
==========

1. Pydantic V2 Documentation — https://docs.pydantic.dev/latest/


.. _naming-convention:

Naming convention (enforced)
----------------------------

A reader cannot skim a config whose keys follow no rule. These ratify the
plurality already present in the schema rather than imposing a new style.

=====================  ========================================================
Kind                   Rule
=====================  ========================================================
Boolean switch         ``enable_<thing>``
A block's own gate     bare ``enabled`` — never a feature flag
Count                  ``num_<thing>``
Loss weight            ``lambda_<term>``
Registry selector      ``<thing>_type``
Fraction in [0, 1]     ``<thing>_fraction``
Path                   ``_path`` file, ``_dir`` directory, ``_root`` tree root
Negation               forbidden — invert the sense instead
=====================  ========================================================

Two of these cannot be decided from a name alone, so follow them by hand: a
registry selector is not always distinguishable from a genuine mode
(``bidirectional_mode`` really is a mode), and whether a path names a file, a
directory or a tree root depends on what it points at.

One acquisition tuple, one definition
=====================================

An acquisition tuple — ``{name, TE, TR, TI, FA, B0, contrast_type,
include_concomitant}`` — is declared **once**, as
:class:`spectramr.config.schemas.data.AcquisitionParamsSchema`.
``spectramr.config.schemas.training.pmps.AcquisitionParam`` is an alias of it, kept so
``fixed_protocols`` and the module's ``__all__`` are unchanged for callers.

.. note::

   Ten acquisition-named constructs exist across the codebase, five of them config
   schemas (``AcquisitionConfigSchema`` is acquisition *design* — trajectory codesign
   and active acquisition — and is unrelated to this tuple;
   ``AcquisitionMetadataConfigSchema`` configures the metadata *loader*;
   ``AcquisitionParamsConfig`` in ``physics.py`` is a tighter 4-field SPGR descriptor
   using ``tr_ms``/``field_strength_t`` rather than ``TR``/``B0``). Before adding an
   eleventh, check whether one of these is the construct you want.
