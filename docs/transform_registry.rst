Config-declarable transform registry
====================================

``data.processing.transforms`` is the YAML seam for "run this transform on every
subject".

The registry
------------

:mod:`spectramr.data.chain.registry` makes registry membership the validator,
exactly as ``MetricsRegistry`` + ``check_metric_names_are_registered`` does for
``metrics.compute``: a name that is not registered **raises**, and every
registered transform is reachable from YAML.

.. code-block:: python

   @register_transform("phase_residual", produces=("phase_residual",))
   class PhaseResidualTransform(tio.Transform): ...

.. code-block:: yaml

   data:
     processing:
       transforms:
         - name: phase_residual
           kwargs: {kernel_size: 9}
         - name: scout_acquisition
           kwargs: {scout_resolution: [32, 32]}

Kwargs may be nested under ``kwargs:`` (preferred) or written flat beside
``name`` — the flat spelling is what the committed ``graph_encoding`` arms use,
so it keeps working. An unknown kwarg is *not* swallowed: it reaches the
transform constructor and surfaces as a ``TypeError`` naming the transform.

``produces`` lets an audit answer "is there any registered producer for the key
this strategy reads?" without importing every strategy — see :func:`~spectramr.data.chain.registry.transforms_producing`.

Where the transforms are applied
--------------------------------

:func:`~spectramr.data.chain.chain_steps._append_registry_transforms`
appends them to **both** the train and the val chain, last but one (before the
image→k-space bridge). Applying a declared transform to train only would
reproduce the normalization split this audit already found elsewhere: the model
would be graded on data the transform never touched.

Three layers of enforcement
---------------------------

#. **Schema** — ``TransformSpecSchema`` requires ``name``, which alone rejects
   the ``type:`` spelling at config load. Registry membership is deliberately
   *not* checked here: ``config/`` may not import ``data/``.
#. **Builder** — ``TorchIOTransformConfig.from_training_config`` resolves every
   name through the registry and raises ``KeyError`` listing the valid names,
   with an explicit hint when the name looks like a dotted import path.
#. **Audit** — ``check_transform_names_are_registered`` reports the same problem
   at Tier 1 (~100 ms), before anything loads data.

Adding a transform
------------------

#. Put the class in ``src/spectramr/data/plane/project/`` — transforms have one
   canonical home.
#. Decorate it with ``@register_transform("<name>", produces=(...))``.
#. Import the module from ``src/spectramr/data/plane/project/__init__.py`` — the
   decorator only runs when the module is imported, and a transform nobody
   imports is registered nowhere. This is the same maintenance contract as
   ``data/adapters/__init__.py``.
#. Add a test asserting it is registered and constructs with defaults.

Currently registered (re-measure with ``TRANSFORM_REGISTRY``, this list moves):
``complementary_rep_masking``, ``espirit_sensitivity``, ``foreground_mask``,
``graph_encoding``, ``homomorphic_bias_field``, ``joint_rotation``,
``phase_residual``, ``scout_acquisition``, ``select_middle_slice``,
``simulate_ulf_from_qmaps``, ``slab_to_channel``,
``slice_profile``, ``svd_coil_compression``.

``svd_coil_compression`` is the one SVD coil compressor. It fits one basis per slice on the
``input`` when a chain has one, and otherwise on ``kspace``, and applies that basis to every
coil-carrying image, so the input, target and reference k-space share one virtual-coil space.
``basis_solver`` selects the basis convention: ``svd`` (the default, used by the explicit
M4Raw declaration) or ``eigh`` (the covariance basis the loader used, used by
``coils.processing_mode: svd``). Real-stacked and complex coils are both compressed; an image
with a channel count other than the input's raises, and an image registered twice is compressed
once. Each sample's ``coil_compression`` stamp says what it got; :meth:`applied_record` states the
declaration. Under ``coils.processing_mode: svd`` the
loader serves raw k-space and the builder places this transform at the start of the chain, where
the loader had compressed on dev, before any spatial step. A complex multicoil target is
collapsed to its RSS magnitude by the loader, as on dev, and the transform passes that
single-channel target through (``target_coil_handling: rss_as_dev`` in the record). Declaring
both raises. It raises on a physical-coil key (coil maps, ``noise_covariance``).

``espirit_sensitivity`` estimates complex ESPIRiT maps from the subject's
k-space and writes ``sensitivity_complex`` and its magnitude ``sensitivity``.
Under ``data.coil_maps_root`` the M4Raw loader has already attached the group's
precomputed maps and stamped the calibration that made them; the transform
then estimates nothing, and raises if that calibration or the maps' shape
differs from its own ``acs_size``/``kernel_size``/``eigen_threshold``.

``complementary_rep_masking`` (``produces=("mask", "loss_mask", "measured_kspace")``) is the
CoNEX protocol's data side (the n2n cohort's paper draft, § 4; not in the public export): it
undersamples ``input`` by a mask :math:`M_1` drawn inside the acquired
phase-encode columns and emits ``loss_mask`` = :math:`M_2` for the
``masked_kspace_l2`` loss (:doc:`losses_reference`). ``mode`` selects how
:math:`M_2` relates to :math:`M_1` -- ``independent`` (a fresh draw),
``complementary`` (disjoint, subsampled to :math:`|M_2| = |M_1|` above R = 2),
``same`` and ``full_target`` (the two controls) -- and an unknown mode raises.
Seeds are a CRC32 of ``(file_id, slice, seed)`` so every arm of an ablation sees
the same :math:`M_1`. It also overwrites ``measured_kspace`` with the masked
input. The M4Raw dataset publishes that key as the unmasked ``input`` and serves
the reference under ``kspace``, so the strategy's measurement :math:`y` is the
acquired input on every M4Raw arm and never the target (#2761).

``pattern`` chooses the family of :math:`M_1`. ``cartesian_1d`` (the default) is the
uniform random line draw above. ``poisson_disk``, ``radial``/``golden_angle`` and
``spiral`` -- names resolved through ``SamplingPatternRegistry``, any other name
raising -- draw 2-D masks over the whole grid (``data/rep_mask_patterns.py``):
a variable-density Poisson-disc from ``MaskGenerator.variable_density_poisson_disc``,
or a seeded rotation of the golden-angle orderings rasterised onto the grid. R
means :math:`|M_1 \cap \mathrm{support}| = \mathrm{round}(|\mathrm{support}|/R)` for
every family, and every 2-D mask holds the centred
``round(center_fraction * W)``-square ESPIRiT window in both masks. A calibration
region that fills the budget raises instead of silently lowering R, and the achieved
R is stamped as ``realised_acceleration``.

``equispaced`` draws nothing: :math:`M_1` is every R-th line inside the acquired window plus
the centre block. There R is the line step, not the budget above: a declared 2 realises
1.77 on M4Raw. R must be an integer; there is no ``independent`` mode, and a mask that would
sample no line is refused.

``sim2rank_degradation`` applies one Sim2Rank degradation to ``input`` at the ``augmentation``
slot, before the k-space sync, the mask and image normalization, so it sees the un-normalized,
fully sampled image. Each depth slice is degraded as a
2-D slice with ``data.acquisition.phase_encode_axis`` on the simulator's phase-encode axis (the
chain builder injects it; restating it in the entry raises). ``source`` names where the
operation comes from, so the same name in two sources (``motion``) is never mixed:

* ``physics_registry`` (default): ``DEGRADATION_REGISTRY``, the physics SSOT that
  ``spectramr meta-evaluate`` and ``scripts/sim2rank`` sweep. Axes needing coil-resolved data
  run on complex multicoil input; q-map axes read the subject images named by
  ``input_keys: {qmaps: {t1: <key>, pd: <key>}}``; axes without a 2-D slice kernel are refused
  with the registry's own reason.
* ``core_library``: ``DEGRADATION_LIBRARY``, the dependency-free ops of
  ``meta-evaluate --core-degradations``.
* ``twin_native``: the digital twin's native stages (``NATIVE_DEGRADATION_AXES``, the legacy
  ``--axis-bank legacy`` vocabulary), each run alone through ``DigitalTwinSimulator.isolated``
  with ``theta`` as its corruption factor; ``axis_kwargs`` are twin constructor knobs.

``tests/unit/data/plane/project/test_sim2rank_sources.py`` runs every operation of those tables;
the two that read subject q-maps (``input_keys``) are refused by name. Seeding is not an option: every
sample draws from the seed plan's ``data_sample`` stream, keyed on its file and slice, and the
record stamps that stream as ``seed_stream``. The master seed of a sample is the one
``DigitalTwinDegradation`` draws for it, and a registry axis is applied by
``apply_registry_axis``, the twin's own stage-5 path: both transforms share the master seed and
the per-axis seed derivation. Outputs still differ where the twin's registry stage sees an input
its native stages have changed, or where its scanner profile conditions the kwargs; this
transform passes no profile. A ``twin_native`` stage is seeded
``derive_axis_seed(master, "twin_native/<axis>")``.
