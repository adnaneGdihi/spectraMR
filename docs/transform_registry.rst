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
``brain_extraction``, ``canonical_orientation``, ``complementary_rep_masking``, ``deface``, ``diffusion_motion_correction``,
``espirit_sensitivity``, ``foreground_mask``, ``gibbs_unringing``, ``graph_encoding``,
``homomorphic_bias_correction``, ``homomorphic_bias_field``, ``joint_rotation``,
``n4_bias_correction``, ``normalise_to_template``, ``phase_residual``, ``register_to_reference``,
``scout_acquisition``, ``select_middle_slice``, ``series_motion_correction``,
``simulate_ulf_from_qmaps``, ``slab_to_channel``, ``slice_profile``, ``slice_timing_correction``,
``spatial_smoothing``, ``susceptibility_unwarp``, ``svd_coil_compression``, ``target_scanner``
(:doc:`scanner_twin`).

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

``pattern: {name: partial_fourier, fraction: 0.75, side: positive}`` draws nothing either: :math:`M_1` is one run of the acquired lines, from one
edge of k-space past its centre. ``fraction`` in ``[0.5, 1)`` is its share of the acquired lines
and ``side`` the half it keeps whole: ``positive`` (up to the last line) or ``negative``. ``acceleration`` must be 1 (no regular undersampling on top) and ``mode``
is not ``independent``. A block that does not hold the centre line and the whole
``center_fraction`` block is refused. The achieved R is stamped: 1.34 for 0.75 on M4Raw.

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

Registration and brain extraction
---------------------------------

``register_to_reference`` lays images of a sample over another image of it, and
``brain_extraction`` finds the brain. Both call ``spectramr_io.spatial`` on the device the chain
runs on.

.. code-block:: yaml

   data:
     processing:
       transforms:
         - name: register_to_reference
           kwargs: {reference: target, moving: [input], kind: rigid}
         - name: brain_extraction
           kwargs: {image: target, apply_to: [input, target]}

``register_to_reference``
   Each image of ``moving`` gets its own fit and ends on the grid of ``reference``. ``kind`` is
   ``translation``, ``rigid`` (default) or ``affine``, which starts from a rigid fit. ``metric`` is
   ``mutual_information`` (default, for any two contrasts) or ``mean_squares`` (one contrast,
   matched intensities). ``interpolation`` is ``linear``, ``nearest`` or ``bspline``. Label maps
   are refused.

Both change every name of an image together: a NIfTI sample also serves its input as ``image`` and
``kspace``, and those change with it.

``brain_extraction``
   Adds the mask of ``image`` as ``brain_mask``. ``apply_to`` names images to clear outside the
   mask; by default none is changed. ``threshold`` in (0, 1) gives a larger mask when smaller.
   What lies more than ``height_mm`` below the top of the head counts as air, which keeps the mask
   out of the neck; ``null`` turns that off. Look at the masks before training on them: at 64 mT
   and with thick slices they are less reliable than at 3 T.

Without ``register_to_reference``, the images of a sample are laid over ``input`` by the positions in
their files. A pair whose positions cover less than half of the input is refused with the name of this
step: two scanners share no origin, so only the content can align their scans.

Both run in the order they are declared, after the metadata readers and before every image is given
one affine: from there on the positions of the scans are gone. Both need whole volumes, at least 8
voxels along each axis, with the affine of the scan. A slice, an identity affine and k-space input
are refused. What the two cost, and when to run them once offline instead, is under `What the steps
cost`_.

Clean-up, functional series and templates
-----------------------------------------

Nine steps act on whole volumes, in the slot of ``register_to_reference`` and in the order they are
declared, in the training, validation and inference chains. Each calls ``spectramr_io`` on the device
the chain runs on, and every option is part of the transform signature a checkpoint records. An
unknown option raises. K-space input is refused.

.. code-block:: yaml

   data:
     processing:
       transforms:
         - name: gibbs_unringing
           kwargs: {images: [input], axes: [0, 1]}
         - name: n4_bias_correction
           kwargs: {images: [input]}

What happens to the target
~~~~~~~~~~~~~~~~~~~~~~~~~~

The target is the ground truth, so a step that alters intensities leaves it alone unless ``images``
names it. A step that moves voxels never moves one of the two alone without being told to.
Other names of the input (a NIfTI sample holds it as ``image`` and ``kspace`` too) change with it: the
loader's names of one image are read once, before the chain. Two images that only hold equal voxels
stay two.

.. list-table::
   :header-rows: 1
   :widths: 28 34 38

   * - Step
     - Changes by default
     - The target
   * - ``gibbs_unringing``, ``n4_bias_correction``, ``spatial_smoothing``
     - ``images: [input]``
     - Unchanged, unless ``images`` names it.
   * - ``canonical_orientation``
     - every image and label
     - Turned like the input, each by its own affine.
   * - ``deface``
     - input and target
     - ``apply_to`` must name both. Any other image of the sample that would keep its face is
       refused by name.
   * - ``susceptibility_unwarp``
     - ``up`` (input) and ``down`` (target)
     - Always corrected with the input, by the same field.
   * - ``series_motion_correction``, ``slice_timing_correction``, ``diffusion_motion_correction``
     - ``image: input``
     - Declare ``target`` when it has as many volumes as the input: ``follow`` (the changes of the
       input), ``keep``, or ``own`` (a fit of its own, motion only).
   * - ``normalise_to_template``
     - input and ``apply_to: [target]``
     - Moves with the input. An image that would stay behind is refused.

The steps
~~~~~~~~~

``canonical_orientation``
   Turns every image and label to RAS+: axes are permuted and reversed, no voxel is resampled, and the
   affine follows. The same scan as a DICOM folder, as the NIfTI file ``dcm2niix`` writes and as a RAS
   NIfTI file is mirrored from one to the next; with this step the three give equal arrays, in training,
   validation and inference. ``spectramr infer`` then takes DICOM and NIfTI alike and writes each
   prediction in the axis order of its input. It has no options, is off unless declared, and is part of
   the transform signature: a model trained without it is not served with it.

   It serves the dataset types whose items carry the affine of their own file: ``nifti``,
   ``nifti_paired``, ``dicom`` and ``fmri``; the others and k-space are refused. Declare it before every
   other step on whole volumes. In slice mode the volume is turned first and the last axis is cut, so
   slices run from foot to head whatever the plane of the scan; ``sampling.patch_size`` must fit the
   turned plane. Images that lie on the scan's grid without an affine, and gradient directions, are
   refused.

``n4_bias_correction``
   Divides out the smooth shading of an image (N4). ``field_from`` divides all of ``images`` by the
   field of one image. ``mask`` is ``head`` (what is brighter than air), an image of the sample, or
   ``null``. ``shrink`` sets the size of the grid the field is fitted on.

   Prefer it to ``homomorphic_bias_correction`` for whole head volumes. The homomorphic steps are a
   low-pass of the log image: they also take slow changes of the anatomy itself, but they work on
   single slices and store the field (``input_log_bias``, or ``log_anatomy`` and ``log_bias`` for a
   model that reads them). Declare one of them, not both.

``gibbs_unringing``
   Removes ringing in the plane of the voxel ``axes``, by local subvoxel shifts. It expects images
   that were not interpolated or zero-filled, and is refused after a step that resamples.

``deface``
   Clears what lies in front of and below the brain. It is not a certified anonymisation: look at
   the result. ``mask`` names a brain mask, else one is made as ``brain_extraction`` does. A debug
   snapshot of a chain with this step records no loader stage before it. Files on disk keep the
   face.

``susceptibility_unwarp``
   Estimates the field from two echo-planar images with opposite phase-encode directions and adds
   it as ``susceptibility_field`` (voxels). ``dataset_type: fmri`` with ``target_source: sibling``
   serves such a pair; ``nifti_paired`` can, when the two images share one grid. The axis comes from ``data.fmri.phase_encode_axis``, or
   from ``axis`` (voxel axis) where the loader states none. The loader cannot see whether the two
   directions really are opposite: with a pair of equal directions the field is wrong.
   ``like_up`` and ``like_down`` name further images to correct. There is no route from a measured
   field map.

``diffusion_motion_correction``
   Lays every volume over the ``b = 0`` reference (``kind: affine`` also takes the linear eddy
   distortion) and turns the gradient directions with the head. It needs
   ``data.acquisition_metadata`` with ``fields: [b_value, bvec]``. ``b_vectors`` stay in the axes of
   the ``.bvec`` file.

``series_motion_correction``
   One rigid fit per volume of a functional series. Adds ``motion_parameters`` (``(T, 6)``: mm, then
   radians) and ``motion_covered``, the voxels seen in every volume.

``slice_timing_correction``
   ``times`` is ``sidecar`` (``SliceTiming`` of the BIDS ``.json``), ``header`` (the NIfTI slice
   code) or a list of seconds, which needs ``slice_axis``. The repetition time of the file, of
   ``data.fmri.tr_seconds`` and of ``tr_s`` must agree, and every time must lie below it. The slices
   are moved to ``reference_s``, by default the middle of the slice times. ``data.staging`` copies the images without
   their ``.json``, ``.bval`` and ``.bvec``, so turn it off for ``sidecar``.

``spatial_smoothing``
   A Gaussian of ``fwhm_mm`` on every volume, inside ``mask`` alone when one is named.

``normalise_to_template``
   Carries the sample to the grid of the file ``template``: rigid, affine, then a deformation. No
   template ships with spectraMR. ``interpolation`` is ``linear`` or ``nearest``. The signature holds the content of the template, not its path.
   Gradient directions are refused, as they would keep the axes of the scan.

``slice_timing_correction`` and ``susceptibility_unwarp`` are refused after ``register_to_reference``
and ``normalise_to_template``, which mix the slices and the phase-encode axis.

The fMRI loader gives each image the affine of its NIfTI header; a ``.npy`` run has none, and the
steps that count in millimetres refuse it, as they do for ``bids_paired``.

What one volume costs
~~~~~~~~~~~~~~~~~~~~~

Seconds for one sample on one core (Xeon E5-2680 v4, single run each, synthetic heads, default
options). The head is 192 x 216 x 180 voxels of 1 mm, the series 16 volumes of 64 x 72 x 40. The
motion steps fit one volume after the other.

.. list-table::
   :header-rows: 1

   * - Step
     - Sample
     - Seconds
   * - ``spatial_smoothing``
     - head / series
     - 0.3 / 0.1
   * - ``slice_timing_correction``
     - series
     - 0.2
   * - ``n4_bias_correction``
     - head
     - 1.4 (``shrink: 4``), 10 (``shrink: 2``)
   * - ``susceptibility_unwarp``
     - two series
     - 5
   * - ``brain_extraction``
     - head
     - 17
   * - ``deface``
     - head
     - 19 (most of it the brain mask)
   * - ``series_motion_correction``
     - series, ``target: keep``
     - 26
   * - ``gibbs_unringing``
     - head
     - 32
   * - ``diffusion_motion_correction``
     - series, ``target: keep``
     - 124
   * - ``normalise_to_template``
     - head
     - 618

The time on a GPU has not been measured.

These steps are repeated each time a sample is loaded. Let the chain run on the GPU where it can, or
run the slow ones once, offline, and train on the result: above a second per sample they starve the
GPU when they run in loader workers.

What the steps cost
~~~~~~~~~~~~~~~~~~~

Seconds on one core of a Xeon E5-2680 v4, for a head of 192 x 216 x 180 voxels or a series of 16
volumes of 64 x 72 x 40:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Step (default options)
     - Seconds
   * - ``n4_bias_correction``
     - 1.4 (10 with ``shrink: 2``)
   * - ``gibbs_unringing``
     - 32
   * - ``deface``
     - 19, of which 18 for its brain mask
   * - ``brain_extraction``
     - 17
   * - ``normalise_to_template``
     - 618
   * - ``register_to_reference``, a 106 x 130 x 40 scan onto 512 x 512 x 27
     - 10 to 19 with two threads
   * - ``spatial_smoothing``
     - 0.3 (head), 0.1 (series)
   * - ``slice_timing_correction``, series
     - 0.2
   * - ``susceptibility_unwarp``, series
     - 5
   * - ``series_motion_correction``, series
     - 26
   * - ``diffusion_motion_correction``, series
     - 124

The steps run again every time a volume is loaded: in every epoch and every validation.
``register_to_reference`` keeps the matrix it found for a pair, so later loads only resample.

- A chain whose options are fixed is better run once, offline. ``spectramr analyse`` writes the
  results of n4, unringing, defacing, registration, normalisation and the series corrections to files.
- With ``data.sampling.enable_slice_2d``, set ``data.slice_cache_size`` to the number of volumes or more.
  With fewer, a shuffled loader repeats the chain for most slices.
- Declare ``brain_extraction`` before ``deface`` with ``mask: brain_mask`` when the chain needs both:
  ``deface`` then makes no mask of its own.
- With random patches, keep ``data.sampling.samples_per_volume`` high enough that one load serves
  several batches, and ``queue_length`` to a few times that number.

The loader build runs none of the fits. It reads the extents they leave from their grids, and still
refuses a scan with an identity affine or too few voxels.
