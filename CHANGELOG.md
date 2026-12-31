# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.5.0] - 2026-12-31

Scanner and patient simulation, scanner files, serving and segmentation join the framework, and training
strategies run on one step engine with the losses their config declares. The new parts that train on simulated
patients are wiring: no trained model or real-data result comes with them.

**Upgrading**
- `spectramr-io==0.1.4` is required (1.4.1 took 0.1.0). Its PyPI wheel is Linux x86_64 only, with CUDA built in; other
  platforms build its source distribution, which needs a Rust toolchain.
- A config key that no block knows is refused when the file is loaded. Run `spectramr audit` on your configs first.
- Every loss a run trains on must be declared by its config; strategies no longer add terms of their own.
- `spectramr.models.factories` and the unused interfaces listed under Removed are gone. The scripting API is unchanged.
- The `registration` extra (ANTs) is gone: repeat sessions are registered by `spectramr-io`.
- Strategies take their losses and metrics from the registries, which changes some numbers, and paired scans on
  different grids and DICOM folders are read differently. Re-score 1.4.1 runs before comparing them, and do not
  resume them across this release.

### Added
- `brain/head` patients (`data.scanner_twin.head`): the outlines of a person from a T1-weighted volume, split into five tissues and scanned by the
  simulator. `protocols.*.pulse_ms` of a spin echo. A session file's `faults` reach the batch as `fault_strength` and `fault_known`.
- `spectramr fit-scanner` (`docs/scanner_fit.rst`): from the k-space of a known object back to the field, gradient errors, settings and movement
  behind it, each with an error bar, as a scanner preset that can be simulated again. A scan world model can propose the object and the settings;
  the proposals are ranked against the k-space. `infrastructure/physics/differentiable_scan.py` is the scan as a differentiable function.
- More arms run on several GPUs (`docs/distributed_training.rst`): the multi-parameter mapping strategy and its scan agent under `fsdp` and every
  `deepspeed` stage, the multi-stage pipeline under `ddp`. `parallel.fsdp.auto_wrap_policy: declared_blocks` shards the submodules a network's class names
  in `shard_blocks`. Fixed: lesion scores of a distributed run covered rank 0's patients only; under `fsdp` and `deepspeed` each rank validated with batch-norm statistics of its own; `deepspeed` clipped the gradient norm at 1.0
  when `optimization.gradient.clip` was off, so such runs train differently now; under `fsdp`, `ema.enabled` failed on a network with buffers, and a
  resume failed with a frozen network or with a 0-d parameter in the EMA shadow.
- Session files (`docs/session_file.rst`): `spectramr infer --input` serves the universal mapping arms from one HDF5 file per session, and
  `spectramr session-export` writes them. `infer` and `serve` run a chain of trained stages (`--chain`) and adapt the weights to each input on its own
  k-space (`--adapt-*`). `serve --save-sessions` keeps what was served, which `data.mixed.session_files` trains on. All off by default.
- `training.multi_parameter.scan_agent` (`docs/scanner_twin.rst`), all off by default: `visits` (episodes over several visits of a patient whose
  disease develops), `faults` (the policy is told, or rewarded for estimating, the faults of its scans), `redo` (discard the last scan and take
  it again), `reward.kspace_weight` and `reward.truth_free` (a reward without true maps); free settings offer `matrix`, `dwell_us`, `slice_mm` and
  echo trains as lists, and the families `fast_spin_echo`, `balanced_ssfp`, `echo_planar` and `spin_echo_planar`. Wiring only: nothing was trained.
  Fixed: an echo-planar menu row cost one repetition for each line; it costs one in all.
- New under `data.scanner_twin`: `published_values: [brain_t1]` (grey and white matter T1 of one 3 T study),
  `play_memory_gib`, `tracer.agent.permeability`, `protocols.*.sequence: {restore: true}` for a fast spin echo, and `patient_options.rest_unperfused`.
  A run whose protocols need a blood value (`contrast_minutes`, `asl`, `ivim`) of a tissue that has none is now refused at start; such a tissue
  counted as unperfused before, which `rest_unperfused: true` states.
  Fixed there: attributes past the eighth of an HDF5 group that h5py had extended were not read; `asl` needs no arrival time of a tissue without flow.
  Slices with `profile: shinnar_le_roux` are 1.39 times as bright as before: the library's kernel now has a gain of one.
- `scan_world_model` with `ScanWorldStrategy` (`training.scan_world`): one decoder-only transformer that predicts any block of a simulated session (tissue, fields, coils, settings, motion, faults, scan, clean image) from the others, so it runs from physics to image and back. Losses `laplace_likelihood`, `mixture_likelihood`, `masked_bce_with_logits`. Wiring only: nothing was trained.
- `generative_world_model`: `encoder: swin` and `reads_history`; `kspace_gpt`: `rollout` and `condition_on_field`; scan policies: `network.name: patch_transformer`. All off by default.
- Removed `models/foundation/data_module.py`, a placeholder loader that nothing called; `data.mixed` mixes sources.
- `data.scanner_twin.scan_record` (off by default): every simulated scan states the strength of 19 faults, whether each is known, and the
  path of its motion. `faults` is a new entry of `training.multi_parameter.universal.error_outputs`; `scanner_twin_universal` predicts it.
- More of the simulators in `data.scanner_twin` (`docs/scanner_twin.rst`), all off by default: the receiver, session drift, shims and
  noise presets of a scanner; the anatomies `thorax`, `female_pelvis` and `hip`; 41 diseases of the trunk, the head, the spine and the
  joints; `true_shape` of a brain, a lumbar spine, a neck, an abdomen and a prostate; `organ_perfusion`, `contrast_agent` and `through_lesion`;
  the aorta, the lung arteries or both in a thorax with their diseases (`vessel_physics.great_vessels`). With the new library
  the images of a `fetus`, a `thorax` and a `connected_body` change, which no experiment uses, and twin runs saved before refuse to resume.
- `data.scanner_twin.connected_body` takes a `female_pelvis` in `parts`, for the body of a woman. Fixed: with `patient_options.age_years` the parts of one body
  could have different sexes; all have that of the pelvis now.
  With the new library the data of the five `scanner_twin_flow4d_*` experiments change by 0.6 to 4 percent, since blood has the
  velocity it has when it is encoded. Twin runs saved before refuse to resume. A `slice_mm`
  below 1.2 mm now plays with a stronger `max_grad_mt_m` (80 reaches 0.6 mm) or a longer `pulse_ms`.
- `data.scanner_twin.connected_body` has a `thorax` for its chest, whose diseases `parts` takes; a `heart` in `parts` takes its place.
- Options of the finished simulators in `data.scanner_twin` (`docs/scanner_twin.rst`), all off by default: `quantity` and
  `tracer` items, EEG beside a BOLD run, rodents, connected bodies, label volumes, implants, blood products and iron, crossing
  fibres, published values, spin physics (exchange, blood history, motion in a readout), full RF pulses, 14 more sequence
  families, coupled coils, prescan, Halbach magnets, sequence limits, diseased vessels, cerebrospinal fluid.
  The library's corrected physics changes the data of 29 of the 95 twin experiments
  without a new option set, and twin runs saved before refuse to resume.
- `scanner_twin.cine.wall_history`: muscle that moves through the slice of a cine is brighter. Off by default; it overshoots real scans.
- `scanner_twin.head_height_cv`: a spread of the height of simulated brains, off by default. The measured 0.05 is from
  men of 20 to 30 years only. It is refused where no slice off the reference is served.
- `scanner_twin.physiology.filling` (`one_wave`, `early_and_atrial`) and `target_phase` (`end_diastole`, `gate`):
  a gated scan of a heart with physiological filling has the state at the gate as its target; an end-diastolic
  target is refused with it. Arms that set neither keep their items.
- **Model bundles.** `spectramr bundle pack|verify|infer` packs a checkpoint with its resolved config,
  required card fields and checksums into one versioned local folder, and runs inference from it
  (`docs/model_bundle.rst`). Checkpoints now record the `spectramr_io` version.
- **Segmentation.** `SegmentationStrategy` trains a label map from paired NIfTI files, `spectramr infer`
  writes it on the input's grid, and `validation.scoring.downstream_segmentation` scores another arm's
  validation images with that checkpoint (`docs/segmentation.rst`).
- `data.processing.normalization_type: as_stored` keeps images as written, label maps included.
- The `soft_dice_labels` loss.
- `label_measures: true` on an output channel of `data.modes.infer`: `infer` writes the volume, surface
  and extents of every label beside the label map (`docs/segmentation.rst`).
- **`spectramr serve`.** Reconstructs MRD (ISMRMRD) streams with a checkpoint or zero-filled
  (`docs/serve.rst`); **`spectramr view`** opens result volumes in ITK-SNAP or FSLeyes. Research
  use only; not tested on a scanner.
- **Scanner and patient twin.** `data.dataset_type: scanner_twin` trains on simulated scans of virtual
  patients, from 6 mT to 11.7 T, with Pulseq or closed-form sequences (`docs/scanner_twin.rst`).
- Simulated 4-D flow takes branching vessels, moving walls, turbulence, reversing flow, scans over real beats
  and a patient that moves (`scanner_twin.phase_contrast`: `vessel_physics`, `speeds.*.reversal_cm_s`, `views`).
- `vessel_physics.sex: male | female | drawn` gives the iliac arteries of an abdomen the calibres of that sex; unset, those of men.
- **`spectramr stress-test`.** Scores a trained image model under chosen fields, sequences, noise and
  scanner errors on the same SIMULATED patients, beside zero-filled and SENSE (`docs/stress_test.rst`).
- `scanner_twin.r2_prime: published | assumed` gives every tissue of any anatomy its reversible dephasing in
  every scan, not in a series only; off by default. Needs `spectramr_io.tissue_dephasing`.
- The scanner twin takes `scanner_twin.phase_encode_axis: -1`, `scanners.*.line_pattern: equispaced`
  and `coils.map_phase: first_coil`.
- The scanner twin scans a beating heart: `item: cine` (real time, prospectively or retrospectively
  gated), `heart_function`, irregular rhythms, missed and false triggers, `gate_ms`, and class maps with
  the true ejection fraction as targets; `cine.method: stepped` for 64 mT scanners with B0 across; `cine.inflow` for fresh blood in the slice. `physiology.breath_s`,
  `rr_ms` and `beat_start` set the ranges of breath and beat, `blood_flow.phase` the part of the beat a target shows. `training.segmentation.fold_frames` and the
  `absent_classes` option of `soft_dice_labels` train on them.
- **ASL, MT, CEST and temperature fits from a config.** `asl_cbf`, `asl_buxton`, `mtr`, `mtsat`, `wassr`,
  `cest_asym`, `cest_lorentzian` and `prf_temperature` run on `data.dataset_type: quantitative`, alone and
  in the `input_fit` seat. New: `acquisition_metadata` fields `PLD`, `LD`, `asl_label`, `offset_ppm`
  and `mt_state`, per-record delays, labels and offsets, the input maps `m0`, `shift` and `drift_reference`,
  `quantitative.input_holds` for signed and complex images, and `drift_order`, which takes the field drift
  off a temperature (`docs/classical_recon.rst`).
- **Change sensitivity.** `validation.scoring.change_probe` injects a known change between two real
  repetitions; the `change_*` metrics report the share an arm shows, the smallest change it can
  detect, and the bound that coil noise sets. `pair_*` score a pair reconstructed difference first.
- **Reconstruction with an earlier scan.** `training.ssdu.earlier_scan` with the `earlier_scan_unrolled` model
  reconstructs a new scan with the patient's earlier one; `change_probe.earlier_visit: full` scores it.
  `earlier_scan.scans: 2` with `earlier_visit: full_mean` averages two earlier scans.
- The `unit_gain` loss, which penalises the share of an injected change a network loses.
- **`spectramr analyse`.** Runs an ordered list of `spectramr_io` analyses from one YAML: functional and
  diffusion MRI, elastography, clean-up, registration, templates, labels, measurements, sequence
  estimates and RF pulses, with a provenance record (`docs/analyse.rst`). Research use only.
- **Clean-up, fMRI and template steps** under `data.processing.transforms`: `n4_bias_correction`,
  `gibbs_unringing`, `deface`, `susceptibility_unwarp`, `diffusion_motion_correction`,
  `series_motion_correction`, `slice_timing_correction`, `spatial_smoothing` and
  `normalise_to_template`. They run on the device of the chain, in training, validation and inference.
  A loader build runs none of their fits.
- **Scanner files.** `data.modes.infer.output.format: dicom` writes predictions as derived DICOM
  series, marked not for clinical use. `spectramr infer` takes DICOM, Bruker, Philips, GE, TWIX and
  ISMRMRD files, `spectramr import-scans` turns vendor files into a training set, and `data.scan_import`
  declares how (`docs/scanner_files.rst`). DICOM is never converted: every image arm reads it where it
  lies, and `import-scans` refuses it. No real Bruker, Philips or GE file has been read.
- `data.modes.infer.output.dicom_identity: none | source`: a DICOM output copies nothing that identifies
  the patient unless `source` is set. Outputs of DICOM inputs are then numbered, and the key to the numbers
  is written beside the output folder.
- `canonical_orientation` under `data.processing.transforms` turns every image and label to RAS+, so a
  scan is one array as DICOM and as any NIfTI file, and `spectramr infer` takes both. An arm without it
  refuses the file type it was not trained on.
- `data.caching.header_budget_mb`: how much of the file headers the readers keep, for training on many
  DICOM folders.
- The audit writes the sequence of every `data.scanner_twin` protocol and checks `data.scan_import`, so a
  value the run would refuse fails before the launch.
- The scanner twin plays `protocols.*.family: radial` and `spiral` (`docs/scanner_twin.rst`).

### Changed
- `data.scanner_twin`: a protocol whose echo or repetition time leaves no room for its gradients is refused when the scanner is made, with the
  protocol, the anatomy and the matrix, and no longer at the first item. `item: phase_contrast` and `quantity` are checked by the audit alone.
- A config key that no block knows is refused when the file is loaded, with the closest known name. 86 keys of old
  configs that nothing reads still load without effect (`DEAD_KEYS` on their block). Before, 42 blocks dropped any
  unknown key without a message.
- Simulated brains lose signal by the published T2' (`scanner_twin.r2_prime: published`) unless told otherwise, where a run has
  brains alone, a gradient echo and fields from 0.5 to 7 T; `off` gives the scans of before.
- The head of a simulated fMRI run moves as measured in adults unless `functional.nuisance.motion.kind` says otherwise. The sizes
  `walk_*` and `jerk_*` need `kind: walk`.
- Ten scanner twin arms with scanner errors set `ideal_spoiling` for their spin echoes, and `scanner_twin_volume_abdomen` and
  `scanner_twin_volume_grown_lesion` set `patient_field: tissue`. Their items differ from before, and runs do not resume across it.
- `spectramr infer` of a cascaded diffusion model draws with the seed of validation, so it gives the sample validation scored.
- `scanner_twin_heart`, `scanner_twin_heart_flow` and `scanner_twin_heart_gate` set `snr0` 70, not 6, as measured in 13
  people at 3 T: their items hold less noise, so results from before are not comparable.
- `val_divergence_normalised` of a flow volume is scored over the voxels whose neighbours along every axis are in the
  lumen: at walls and cut ends the true velocity has a step. Values of earlier runs are not comparable.
- 4-D flow items of an artery with moving walls have no `outlet_mask`, and so no `val_mass_conservation`: its walls take
  up blood. `metrics.best_metric_name` that names it for a vessel that loses blood is refused.
- **BOLD runs of the scanner twin use the measured T2\*** (`spectramr_io` #367): 60 ms in cortex at 3 T where it was
  78 ms. The input and target of the three `scanner_twin_bold_*` arms change by 5 to 9 % (rms), so scores from before
  and after do not compare. A run below 0.5 T or above 7 T is refused, because no T2* was measured there.
- `spectramr-io` moves from 0.1.0 to 0.1.4.
- `dataset_type: fmri` serves the affine of the NIfTI header instead of the identity.
- **Paired scans on different grids are laid over each other by their positions.** The chain dropped the
  positions first, so such a pair was matched by voxel index and showed different anatomy. A pair that
  overlaps by less than half, or of which one file has no affine, is now refused; `register_to_reference`
  aligns scans of two scanners. The four `exp_privileged_learning*` arms declare it. Their earlier
  results, and those of any pair on two grids, are not comparable. Pairs on one grid are unchanged.
- `data.resample` with `strategy: isotropic` now resamples to the declared spacing; it had no effect.
- Records of `dataset_type: nifti` that name a `target_path` are refused: the target was never served. Two
  images count as one grid when no corner lies further apart than a twentieth of a voxel, in every step.
- `brain_extraction` and `register_to_reference` change every name of an image: `image` and `kspace` of
  a NIfTI sample now follow `input`, which alone was cleared or moved before.
- The options of `brain_extraction` and `register_to_reference` are part of the transform signature, so
  a checkpoint trained with either holds an older one. It is refused under
  `data.modes.infer.strict_train_parity: true`, and an OOD gate with the older signature is refused
  always: fit the gate again. Checkpoints of other chains are not affected.
- **`data.dataset_type: dicom` serves `(1, x, y, z)` with a RAS affine, as NIfTI does.** It served
  slices before rows, with an affine that said otherwise, so runs trained on DICOM folders before are
  not comparable with new ones, and their checkpoints should be trained again.
- **`data.dataset_type: quantitative` reads a DICOM folder of a map or contrast the same way**, as
  `(1, x, y, z)` and no longer `(1, slice, row, column)`. Earlier results on such folders are transposed.
- `dataset_type: dicom` also reads pairs, single slices, one volume of a folder of several, and
  node-local copies, and `spectramr infer` reads its folders where they lie.
  `docs/examples/ulf_paired_b_ref_nafnet_dicom.yaml` trains on DICOM.
- Validation previews show evenly spaced slices with anatomy, not the first ones. `hfen` leaves out slices of air, so its
  values on volumes that have such slices are not comparable with earlier ones.

### Fixed
- `model_type: lesion_growth_prior_3d` is accepted: the model was registered but missing from `model_names.json`.
- `build_nist_mrf_manifest.py` gives every scan session of a person the same `subject_id`. Each session had its own, so a split could put one person in both training and validation. Rebuild `nist_mrf_qmaps.json`; results from the old list are not comparable.
- On the device chain, `brain_extraction` after `register_to_reference` read the affine from before the
  registration.
- A Pulseq file of the scanner twin that is not Cartesian is gridded again; it raised a `TypeError`.
  The image outside its circular field of view is now 0.

### Removed
- Interfaces and base classes that nothing in the package subclassed or annotated with. From `spectramr.domain.interfaces`:
  `IDiffusionModel`, `IDiffusionProcess`, `ITransformer` and the modules `dataset_interfaces`, `diffusion_process`,
  `model_card_interface` and `models`. Also `spectramr.domain.training`, `BasePatchGAN` and `BaseUNetGenerator`
  from `spectramr.models.base`, the generator protocols other than `IGeneratorProtocol`, `IConformalCalibrator`,
  `ISLATEcoder`, `ISLATDecoder`, both `ILoss` protocols,
  `IConfigurationService`, `ITrainableEntity`, `ITrainingState` and the other unused `I*` contracts.
- `spectramr.models.factories` (`ModelFactory`, `get_model_factory`). The builders construct a registered model through
  `spectramr.models.construction.construct`: `construct_generator(name, ...)` and `construct_discriminator(name, ...)`.
- The `registration` extra (`antspyx`).

## [1.4.1] - 2026-12-24

**`spectramr-io` is now the only data source.** Every training, validation and inference run reads,
splits, transforms, degrades, loads and writes its data through the
[`spectramr-io`](https://pypi.org/project/spectramr-io/) package (Rust and CUDA). There is no Python
or torchio data path left and no fallback: if `spectramr-io` is missing, `spectramr` raises.

**Upgrading**
- `spectramr-io==0.1.0` is a required dependency. Its PyPI wheel is Linux x86_64 only (glibc 2.28 or
  newer, CPython 3.12 or newer), with CUDA built in. Other platforms build its source distribution,
  which needs a Rust toolchain.
- Unset `SPECTRAMR_DATA_BACKEND`, `SPECTRAMR_READER_BACKEND`, `SPECTRAMR_KERNELS` and
  `SPECTRAMR_POISSON_MASK_BACKEND`. Any value, empty included, now raises at import.
- Random draws come from the run's `SeedPlan`, so seeded augmentations, masks and degradations differ
  from 1.4.0. Do not resume a 1.4.0 run or compare its scores with a new run without re-scoring.

### Added
- **Classical reconstruction.** `model.model_type: classical_recon` runs `spectramr_io` solvers from
  a config: parallel imaging, compressed sensing, k-t and low-rank methods, voxelwise T1, T2, B1 and
  ADC fits, and susceptibility mapping (`docs/classical_recon.rst`).
- **Off-grid k-space.** `data.dataset_type: noncartesian_samples` with `NonCartesianReconStrategy`
  reconstructs non-Cartesian samples.
- **Device transforms.** The transform chain, the patch queue's chains, SVD coil compression and a
  dataset's coil head run on the accelerator the config declares.
- **`data.staging.when: during`.** Training starts on the shared filesystem at once while its files
  are copied to node-local storage in the loader's order, and each file is read from its copy once
  that is complete. The default, `before`, is unchanged.
- Each epoch is split across data-parallel ranks.
- CPU use is measured per task and phase, and a run can request the cores it needs.
- Asynchronous pinned staging for checkpoints: the training step enqueues the copy and records an
  event instead of waiting for the device-to-host transfer.

### Changed
- Provenance: the `io_backend` block of the training record and of `run_summary.json` states the
  `spectramr_io` version, its compiled features and the data-plane digest.
- DICOM slices are ordered along the slice normal, not by `InstanceNumber`, with the header's LPS
  affine. The former series affine had the wrong slice-direction sign. A multi-frame file reads as
  float64 with an affine, and acquisition metadata carries no patient fields. A 4-D NRRD (DWI) is
  `(gradient, z, y, x)`, and the selector `(k,)` picks gradient `k`. JPEG reads are within 3 grey
  levels of Pillow.
- NIfTI, PNG, HDF5, `.npy` and `.npz` are written by `spectramr_io` through one `WriterService` in
  `spectramr.data.plane.writers`. The gzip streams differ from nibabel's; the decoded files are equal.
- **`spectramr infer` reads its inputs through the validation director.** The standalone reader
  (`_load_input`, `_reshape_to_batch`, `_normalize_like_training`, `_adapt_channels`, the
  min-max step of the output writer and the input-measured scale) is deleted. The loader owns the
  mask, the k-space normalization, the channel layout and the `pre_model` chain, and the strategy
  keeps its own sampling loop. **Outputs of standalone infer are not comparable with those of
  earlier releases:** they are de-normalized with the loader's scale, the `pre_model` chain is
  applied, and `results["pipeline_version"]` is 2 (also in `run_summary.json`).
- `data.modes.infer.input_sampling` is required (`retrospective` or `acquired`). An arm without
  it raises at infer with instructions.
- `input_sampling: acquired` serves the file's own lines. The val chain runs without its loader
  mask and without `complementary_rep_masking`, and the copy is never the model's config.
- `--acceleration` and `physics.data_consistency.apply_at_predict` raise at infer; they are not
  served through the director yet.
- `data.loader.prefetch_factor` is one knob for both loader routes: `"auto"` or an int >= 1,
  default `auto` (2 on the plain route, one queue refill on the patch-queue route). The queue
  route used to ignore it, so a queue arm that sets an explicit int now gets that int instead of
  the refill-sized prefetch, which changes its throughput but not its data.
  `data.modes.train.sampler.shuffle` is now read, and the applied loader values
  are stamped in the run record.
- The patch queue keeps its subject workers alive across passes when
  `data.loader.persistent_workers` is true and `num_workers > 0`. The served subjects and patches
  are unchanged; idle workers keep their memory and file handles between passes.

### Fixed
- Cold-diffusion reverse loops no longer treat never-acquired k-space lines as measured.
- The motion operator samples on `fft2c`'s axes, grid and scale.
- The M4Raw SSDU arms undersample along the phase-encode direction.
- `cycle_bloch` keeps the generator's gradient out of the critic's update, and `guided_sr` never puts
  the target in the reference channel.
- Arms with a distributed strategy run on one GPU and through the launcher, and `fsdp` runs survive
  the gradient log.

### Removed
- **torchio**, from the package and its extras. `spectramr[mri]` no longer installs it; SimpleITK
  moves to the new `eda` extra (in `all` and `dev`) and h5py from the core dependencies to `mri`.
- **The python reader and writer backends** and their selectors: the h5py, nibabel, pydicom, SimpleITK
  and Pillow read branches, `spectramr.data.writers`, `load_image_standard` and
  `SPECTRAMR_WRITER_BACKEND`. `spectramr inspect` and some offline tools still use h5py, pydicom or
  nibabel directly.
- **`data.sampling.subject_prefetch`.** A YAML that sets it now fails validation; use
  `data.loader.prefetch_factor`.

## [1.4.0] - 2026-11-02

### Changed
- `phase_contrast` is now a signal model, not a physics operator: the velocity encoding is
  nonlinear and has no adjoint. `create_physics_operator("phase_contrast")` raises, and the
  `mri_flow` profile declares `multi_coil_fft` plus the `phase_contrast` signal model.
- The flow metrics read masks, voxel spacing and measurement planes from the metric context
  instead of the target slot. `mass_conservation` now reports percent imbalance (lower is
  better), and `divergence` pairs velocity component *i* with spatial axis *i*, in 1/s.
- **Loss build set has one owner.** An arm trains only the loss terms it declares: the build
  set is a projection of the weight table (`models/losses/build_set.py`), and
  `LossConfigSchema.get_enabled_losses()` is deleted. An objective with no total raises. The
  VAE and VQ-VAE computers bind the declared `l1`/`l2` with no fallback, the VQ computer adds
  `vq_loss` at `lambda_vq`, and `latent_loss_type: vq_kl` / `beta_tc_vae` are refused.
- The diffusion-family strategies (EDM, flow matching, Schrödinger bridge, VF distillation,
  stochastic interpolants, field-guided, cross-contrast k-space) add the declared image
  losses to their objective, scored on each strategy's clean-endpoint estimate.
- `training.diffusion.degradation` is refused on any strategy other than GraphCold, the only
  reader. An arm that declares `prediction_type: epsilon` on the Gaussian pixel path trains
  ε, and its validation reverse-samples through the training `DiffusionScheduler`.
  Latent-diffusion predict binds the training schedule.
- `data.coil_maps_reference_root` is a `RENAMES` record with posture `raise`. Validation and
  test scoring use the batch's own coil maps, so the Rep-BV, certificate and SENSE metrics of
  the n2n and self_supervised arms change on re-scoring.
- `meta-evaluate` derives each content seed from `blake2b(seed:content_id)` (stamped
  `seed_scheme: blake2b_v1`), which moves its draws. Betting certification honours each
  metric's direction, and a metric with no direction raises.
- The default SLURM wall-clock limit for campaigns drops from 120 h to 96 h.

### Added
- **Model parallelism on FSDP2.** Tensor, spatial (depth-split) and context parallelism now
  compose with `parallel.strategy: fsdp`. Tensor-parallel checkpoints, optimizer moments and
  EMA gather to the unsplit keys, and gradient clipping uses one global norm over the tensor
  group (`clip_grad_norm_global_`). This also fixes clipping under `ddp` with a tensor mesh.
- **Context (sequence) parallelism** (`parallel.mesh.context`) for the DiT and U-ViT trunks
  under `ddp` and `fsdp`. K and V are all-gathered, and an equivalence gate runs before
  training. Tensor × context composes; any other pair of model-parallel axes is refused,
  each with its own reason.
- **Pipeline parallelism** (`parallel.mesh.pipeline`) for the unrolled cascades
  (`unrolled_reconstruction`, `unrolled_list`, `nc_pdnet`, `diff_varnet`) under `ddp` and
  `fsdp`, using a GPipe schedule. Before this, the knob built a mesh that nothing read.
- fp16 runs under tensor, context, spatial and pipeline parallelism. The gradient scaler's
  non-finite flag is all-reduced over the world whenever a model-parallel axis is above 1.
- **Sim2Rank.** Per-degradation local severity axes (`--severity-axes`, with a `log`
  schedule), damage bands with a banded leaderboard, `--preview-coverage`, and fixed
  per-metric figure scales. Every subject × contrast is swept and sharded, and metrics are
  ranked by a composite score per contrast with a subject bootstrap. 3-D sweeps run on real
  volumes (`data/datasets/kspace_volume_stack.py`) with a volume board. Severity ranges are
  committed for all 59 2-D axes and all 69 3-D axes (`scripts/sim2rank/ranges/`).
- Campaign arms take `compare_to: [...]` pairings, seed replicates (`tags.seed`) are pooled
  into one arm, and a lone seeded arm is refused when the campaign loads.
- `unrolled_reconstruction` takes `model_kwargs.residual` (a residual regulariser per stage)
  and `model_kwargs.learnable_dc` (a learnable soft-DC step per unroll). Both are off by
  default.
- Rep-BV by k-space band (`band_corrected_mse`, `band_bias_squared`, `band_cross_power`,
  `band_signal_deficit`, `band_input_cross_power`) for the n2n and self_supervised arms.
- `abs_bland_altman_bias` and `limits_of_agreement_halfwidth` agreement metrics.
- New components added by the in-progress cohort fix waves, among them: VE-SDE training
  with predictor-corrector sampling, a vMF diffusion model and sampler, an epsilon DDPM on
  complex k-space with hard DC, a two-stage spectral cascade diffusion strategy, a
  pretrained Stable Diffusion UNet with a ControlNet measurement adapter, multi-axis CFG for
  latent diffusion, a true-3D Swin UNETR baseline, an inter-frame temporal consistency loss
  and metric, post-training pruning / INT8 export with size metrics, an expected-CRLB MRF
  pulse design, a rotated-spiral MRF simulator, an I-JEPA objective with a frozen-encoder
  probe, a sequential cross-slice loader cache, a PAC-Bayes KL estimator, an attack-time
  adversarial validation pass, and a 64 mT synthetic k-space corpus with a cross-field
  manifest mode.
- `spectramr meta-evaluate --blackwell`: an opt-in gen-5 ranker that checks each metric
  against the certified Blackwell relations of a Fourier-diagonal degradation catalogue.
  It reports raw and display-canonicalised violation rates, mixture-probe violations,
  revealed-design coherence and a concordance score in `summary.json["blackwell"]`, and
  never enters the aggregate. Rankers registered with `opt_in=True` are skipped by
  `available_rankers`.
- `--blackwell-catalogue registry` evaluates the Blackwell ranker on the registry masks and
  k-space filters, probed and re-checked at the content shape, with an audited before- or
  after-noise placement. Also added: an equivalence display rate,
  `--blackwell-max-groups` for the exact coherence LP, and an incoherence certificate (a
  preference cycle or a convex dominance) whenever coherence is infeasible.
- `--blackwell-catalogue multicoil`: the opt-in `blackwell_relations` ranker on Cartesian
  masks with shared synthetic coils. Dominance is certified structurally, incomparability
  by real Lanczos witnesses, and the remaining pairs are reported as uncertified. Random
  line masks are ordered by coupling and refuted through the expected Fisher operator.
- `--blackwell-catalogue nuisance`: the phase-only registry codes (motion, drifts, eddy
  currents, ghosts), related to noise alone by unitary absorption. A fixed phase is
  equivalent to noise alone, and a seeded one is dominated by it. The multi-coil ranker is
  generalised to `blackwell_relations`, which takes any catalogue that certifies its own
  relations.
- `--blackwell-catalogue garbling` (clipping, quantisation and CS reconstruction applied
  to noisy data, each dominated by its base) and `--blackwell-envelope oracle_wiener`. The
  Blackwell ranker also takes mixed image sizes (centre-cropped to one shape) and 3-D
  volumes (central slices).
- `divergence_normalised` and `velocity_rmse_roi` flow metrics, and a polynomial
  background-phase fit for phase-contrast velocity maps.
- `dataset_type: flow_synthetic` with a `data.flow_synthetic` block: an analytic 4D-flow
  phantom (pulsatile flow in tilted tubes, coil maps, background phase, noise) served as
  readout slices of multicoil k-space, with exact velocity ground truth. Its venc and
  encoding scheme come from `data.phase_contrast`.
- `training_mode: phase_contrast_recon` (`PhaseContrastReconStrategy`): supervised k-t reconstruction
  of phase-contrast cine slices, trained on a scale-free image NMSE and a wrap- and background-free
  phasor loss (`losses.physics.lambda_phase_contrast_image_nmse` / `lambda_phase_contrast_phasor`).
  Validation assembles each subject's volume and reports vessel-ROI velocity RMSE, normalised
  divergence and mass conservation; it refuses a validation cap and multi-process backends. First
  arm: `pc4d_synth_supervised_r6` in the `phase_contrast` cohort.
- `flow_kt_unrolled`: an unrolled k-t reconstruction of velocity-encoded multicoil k-space
  (per-encoding SENSE gradient steps plus a shared (2+1)D regulariser over all encodings),
  returning per-encoding complex images from which velocity is decoded by the physics.
- A k-t variable-density sampler (`kt_vd_gaussian`) with an exact per-frame budget and a
  different pattern per velocity encoding and cardiac frame, and a strict `flow` collate.
- **Debug snapshots trace the whole data path.** Each snapshot step is written as
  `snapshots/<run_id>/<train|val>/step_N/` with a `manifest.json` listing every stage in order:
  one dataset sample re-fetched through each loader stage (including the FastMRI/universal
  builder's load, crop and coil steps), the prepared batch, the exact model input and output,
  and data-consistency and projection modules as `post` stages. A strategy whose snapshot step
  records no model call fails the coverage test.
- One reporting dashboard module for runs and campaigns. A campaign report draws every
  registered figure for each finished run and for the comparison, and records why a figure was
  skipped in `report_manifest.json`. Demo dashboard render scripts.
- Placeholder models made real: `contrast_agnostic_encoder` with a contrastive strategy that
  consumes co-registered views (`data.m4raw_triplet.contrastive_views`), `frozen_backbone_with_head`
  loading the stage-1 encoder, field-FiLM `cross_field_fm`, `multi_param_mapping` fitted through
  the TSE render, and vendor-conditioned translation with vendor ids from the manifest.
- Federated training: FedAvg/FedBN rounds with per-site DP and per-site validation, read from
  `training.federated_config`.
- Sim2Rank `--metrics` (`SIM2RANK_METRICS`) resolves metric names against the live registry,
  plugin metrics included; an unregistered name raises.

### Fixed
- Four-point velocity decoding re-wraps the encoded phase difference, so phases near ±π no
  longer decode to up to twice the venc. `phase_contrast_velocity` compares wrapped phase
  differences, and a per-direction venc is applied along the direction axis.
- `med_fid` and the radiomic `frd` no longer raise on SciPy 1.18, which removed
  `sqrtm(..., disp=False)`. They had been silently all-NaN in Sim2Rank runs. MONAI's
  `always_return_as_numpy` warning flood from the surface metrics is filtered at one owner.
- `offres_blur_noncartesian` builds its NUFFT operators on the image's device, so it no
  longer fails on a GPU input.
- Meta-evaluation: signed metrics, aggregator ties, powered certification and subject-level
  N are corrected.
- `volume_consistency` measures or raises without a segmentation backend. It no longer
  reports an intensity-quantile proxy. `FNOGenerator` runs its spectral blocks in the image
  domain.
- The k-space cold-diffusion generator reads `use_complex_conv` and one-channel widths as
  declared and rejects `num_repetitions`. A `FourierBridgeNetwork` checkpoint saved before
  this change still resumes.
- kspace_filling loss-v2 cohort: ZeRO-2 resume of old bridge checkpoints, the gridded
  non-Cartesian `q_sample` on real input, and the V100 OOM arms.
- About 120 in-progress cohort fixes (waves W0–W1, 3a and 3b-A) that wire declared knobs,
  add matched controls and repair stale baselines across the experiment corpus.
- The v6.1 wrapper models build the backbone their arm declares. They previously ignored the
  flattened `model_kwargs` and built a default backbone. Eight stub aliases that never bound
  are deleted.
- BALD acquisition scores real MC-dropout disagreement over k-space lines and applies it to the
  input; the eight passes were previously identical.
- Sim2Rank per-axis Spearman correlations mid-rank ties (`rankdata(method="average")`), which
  lowers previously inflated correlations on tied inputs.
- Report comparisons pair arms by subject and slice instead of by batch position. A campaign
  report covers the runs on disk rather than a stale campaign state.
- Report and Sim2Rank figure styling is scoped to each figure; arm, Sim2Rank category and
  corruption-axis palettes are colour-blind safe. Duplicate figure pairs are merged and the
  YAMLs naming them migrated.
- Debug-snapshot inputs are log-decompressed per batch from the loader's evidence.

### Removed
- The SPECTRA RISC-V chip backend and its `cosim` arms. It had no production
  caller, and its executor raised unless a test injected the runtime.

### Security
- Vulnerable locked dependencies bumped.

## [1.3.3] - 2026-10-28

### Added
- **One device mesh for every collective:** `parallel.mesh {tensor, context, spatial, pipeline}`
  (each default 1). Only `ddp` and `fsdp` may split an axis, and the world size must divide
  exactly by the mesh product.
- **Tensor parallelism** for the transformer blocks under `ddp` (`parallel.mesh.tensor > 1`):
  every `TokenAttention` and the MLPs of `DiTBlock` / `UViTBlock` are split Megatron-style. Each
  split block is checked against an unsplit copy before training. A model with nothing to split,
  a head or hidden count that does not divide, and `fsdp` with a tensor mesh are refused.
- **Spatial parallelism for training** (`parallel.mesh.spatial: N`, `ddp` only): a 3D model trains
  with each volume split along depth across the spatial group, after an equivalence check on a
  synthetic volume. Its combinations with context, tensor or pipeline parallelism,
  `sync_batch_norm` and `optimization.compile` are refused.
- The hardware-warp calibration honours `split.type: loso_subject` over its pose set, and the
  fitted warp is the arm's model (`hardware_warp_operator`).

### Fixed
- `validation.enabled: false` is read: no validation loader is attached, so no validation event
  or best checkpoint follows and the validation reachability gate does not fire.
- Test collection no longer re-reads each test class's source once per collected item; the full
  suite collects in about a minute instead of 37-55 minutes.
- The release test lane: a `loguru` import (not a dependency) is gone, the mutation job runs
  under mutmut 2 against the physics tests, and the lock re-resolves (environments capped below
  Python 3.15, where gudhi and ray[tune] ship no wheels).

### Security
- The lock moves to urllib3 2.8.0, pillow 13.0.0 and filelock 4.2.4.

## [1.3.2] - 2026-10-28

### Added
- **FSDP2.** Sharded data parallelism now uses `fully_shard` on a `DeviceMesh`, and fp16
  runs under FSDP2 with a sharded gradient scaler. Complex-valued gradients are unscaled
  correctly.
- **Spatial (depth-split) parallelism for 3D conv models.** A `[B, C, D, H, W]` volume is
  split along depth across a spatial group, and neighbouring ranks exchange halo planes. Use
  it when one volume's activations do not fit on a GPU.
- **Activation offload under every strategy:** `optimization.gradient.activation_offload: none | cpu`
  (default `none`; an unknown value is refused).
- **`spectramr campaign profile <campaign.yaml>`** profiles every enabled arm of a campaign as
  one SLURM array and files each profile under `<campaign>/<arm>/profile/<run_id>/`.
- A multi-GPU, multi-node smoke harness for the parallel paths.
- Validation logs its memory use, and keeps fewer per-batch tensors alive.

### Changed
- **FSDP1 is removed.** Its config keys (for example `parallel.fsdp.use_orig_params`) are
  refused at load with the reason. Configs that declare them must drop them.
- **`optimization.gradient.enable_checkpointing` raises at build** on a model without
  `set_grad_checkpointing`. Previously it fell back to wrapping single layers and turned a
  wrapping failure into a warning.
- DeepSpeed GAN runs admit several engines only when the config enables it, and freeze the
  critic in one place.

### Fixed
- fp32 DeepSpeed raises on non-finite gradients at the optimizer boundary instead of
  stepping NaNs into every weight.
- `offload_optimizer` under DeepSpeed builds `DeepSpeedCPUAdam`.
- `UNet3DGenerator` has a full-resolution stem, and derives its per-level skips from
  `features`.
- The non-Cartesian data-consistency step scale is deterministic and shards under FSDP2.
- 36 swept metrics that declared no ROI policy now declare one.

## [1.3.1] - 2026-10-28

### Removed
- **The self-hosted `thor` runner.** `release.yml` and `test-release.yml` run every job
  on `ubuntu-latest`; their `runner` dispatch input and the `RELEASE_RUNNER` repository
  variable are gone. The public repository's desired settings declare no self-hosted
  runner, so any registered one reports as drift, and
  `tests/unit/ci/test_no_self_hosted_runner.py` fails on any job that targets one.

## [1.3.0] - 2026-10-28

### Added
- `spectramr.infrastructure.checkpointing`: the checkpoint layout (`step_N`/`best` in any of
  `safetensors`, `pt`, `pth`), a versioned `RunState` payload, codecs, one selector,
  `keep_last_n` retention and the `weights()` loader. Not yet wired into training.
- **`dev` ships builds.** `.github/workflows/dev-publish.yml` publishes
  `X.Y.B.dev<run number>` to PyPI when a `dev-build-*` tag is pushed on the public
  repository's `dev` head, so a change is installable with `pip install --pre
  spectramr` without waiting for the next release. It is tag-triggered because a
  branch push is autonomous CI (`test_push_triggers_are_tag_only` admits a `push:`
  only when tag-scoped), while `schedule:` and `workflow_dispatch` register from
  the default branch, where this file will not be until a release export puts it
  there -- a dispatch returned 404. The `pypi` job is gated on the
  **commit**: it uploads only when the build is of public `dev`'s current head, so
  a tag anywhere else rehearses the build and uploads nothing. The counter is
  `github.run_number` because it is the only monotonic one available and PyPI
  never re-issues a filename; the lane refuses to run from a tree carrying a
  release version, since a `0.1.3.dev<n>` wheel would sort before an 0.1.3 that
  has already shipped. The file ships to both repositories -- the export
  allowlist selects `.github/` wholesale and the overlay is replace-only -- so
  every job carries `if: github.repository == 'adnaneGdihi/spectraMR'`. The lane
  is not yet switched on: no PyPI trusted publisher names this file, so PyPI
  still receives only tagged releases.
- **The branch model is written down.** `docs/versioning.rst` states what `main`,
  `dev` and `nightly` each are and what moves them, and records that nothing
  currently moves `nightly`: on 2026-09-06 it sat 10 commits behind `main`,
  carrying a documentation set `main` had already corrected.
- **A `docs` branch, documenting the other three.** Read the Docs builds the
  public repository and maps one version to one ref, so with `latest` reading
  `main` the published site could only ever describe the release: a docs
  correction was unreadable until the next release carried it, and restoring
  `main` to a release tree takes those corrections back off the site. `latest`
  now reads `docs`, which is *moved* to a snapshot whose documentation has been
  reviewed. It is a whole snapshot rather than a `docs/` directory, because
  without an importable `spectramr` Sphinx drops 77 of the 105 rendered
  `spectramr.*` signatures and seven of the nine autodoc pages' API sections
  and still exits 0 (`conf.py` suppresses `autodoc.import_object`, so
  `fail_on_warning` has nothing to fail on). What separates it from `dev` is the
  mover: `dev` advances on every export, `docs` only on a reviewed one. It lives
  in the published repository only -- the research repository already carries refs
  under `refs/heads/docs/` (40 of them on 2026-09-06), and git cannot hold a ref at
  `docs` and refs beneath `docs/` at the same time.

- **Non-Cartesian k-space.** Golden-angle radial acquisition, gridding by
  attention, a phase-exact per-annulus gain with one owner for the radial
  partition, and per-annulus latent tokens for the outer band.
- **Multi-coil operators.** A coil-subspace residual loss, a multi-coil
  equivariant-imaging operator and an ESPIRiT sensitivity transform.
- **A run survives the end of its cluster time allocation.** The allocation's end is derived
  once; training stops a margin ahead of it, saves, requeues and resumes with the
  random-number stream it left off on, rather than restarting the augmentation
  sequence.
- **Compilation and sharding.** Regional `torch.compile` with an explicit opt-out
  for complex-valued modules, placement chosen per parallel strategy, and bf16
  gated on the device's native compute capability rather than on a version
  string. The n2n and two Mamba cohorts shard on DeepSpeed ZeRO-2.
- **Cold diffusion can end its reverse loop at t=0**, as a terminal step, and
  error is attributed to the k-space band that wrote it.
- **Launch.** Process-group arms launch under `torchrun`, `-O` overrides reach
  every task of an experiment array, and the array wrapper accepts sbatch flags,
  a launch verb and node exclusion. One diagnostics make target runs every pass,
  with cohort and tree selection.

- **Degradations in 2-D, multislice and 3-D.** Every registry axis declares an implementation
  per `AcquisitionMode` (`slice_2d`, `multislice_2d`, `volume_3d`) and runs on `(B, C, H, W)`
  or `(B, C, D, H, W)` with an `AcquisitionGeometry`; a mode the physics excludes raises
  `UnsupportedAcquisitionMode`, an unmet `requires` raises `MissingInput`. The catalogue adds
  axes D33-D70 (motion, metal and chemical shift, flow, hardware, receive chain, transmit,
  sequence, multislice, reconstruction and field-dependent contrast), appended to the registry
  order so existing sweep indices do not move.
- `physics.digital_twin.acquisition`: the scanner the twin's registry stage simulates (preset,
  mode, voxel size, slice and line order, readout bandwidth, sequence). It builds one
  `ScannerProfile` at `physics.field_strength`; a geometry knob in a mode that reads none
  raises at load.
- `sim2rank --mode 3d --acquisition {multislice_2d,volume_3d}` sweeps every registry axis on a
  volume, with `--scanner-profile` and `--volume-size H W D`; it records the axes the mode
  cannot run and how each metric was aggregated over the volume. The meta-evaluation stays
  2-D and raises on `3d`.

### Changed
- Degradations: `ScannerProfile` conditions the registry through `apply_degradation(...,
  profile=)` and each spec's `condition`; `axis_kwargs` is gone. With a profile, a 3 T
  sweep on `b0_geometric_distortion` (dwell from the readout bandwidth), `chemical_shift`
  (physical fat shift and the profile's fat fraction) and `concomitant_phase` (the
  profile's B0) differs from a profile-less one; only `b0` reproduces the default ramp at 3 T.
- Checkpoints: every save, resume, best restore and weight load goes through
  `spectramr.infrastructure.checkpointing`. Files are `checkpoints/step_NNNNNNNN.<format>`
  and `checkpoints/best.<format>`, where `checkpoint.format` (`safetensors` default, `pt`,
  `pth`) is now honoured. The final checkpoint records the last iteration that
  ran and is written before the best weights are restored; restore-best restores
  weights and EMA only. `checkpoint.load_optimizer_state` is honoured.
- Campaign `checkpoint_from` resolves the parent's best (else latest) checkpoint when
  the child starts.
- DeepSpeed: the RunState file carries gathered weights at every ZeRO stage; ZeRO tag
  directories are `checkpoints/deepspeed/<model>/step_NNNNNNNN` and `.../best`.
- **Coil sensitivity maps are normalised after they are resized**, not before.
  Bilinear interpolation between unit-modulus complex values returns the chord,
  so maps normalised on the calibration grid and then upsampled fell to a mean
  squared norm of 0.58 between grid nodes; they now hold 1.0 inside the support.
  The SENSE projection and every coil-weighted loss and metric move with them, so
  results from before this change are not comparable with results after it.
- **Hard data consistency replaces only the acquired k-space bins**, and
  `null_space_content` is enabled across the k-space-filling experiments, so the
  unsampled bins receive a gradient that the post-consistency losses cannot
  supply. Metrics from before this change are not comparable either.
- **Loss weights have one declaration surface.** The domain-grouped loss lists
  build the loss modules and the weight table is derived from them; a `lambda_*`
  scalar that names the same loss at a different weight raises.
- **GAN critics score the prepared target in the domain they were built for**, and
  the composite-GAN weight is read from the configuration instead of a hardcoded
  10.0.
- **`IModel` is an `nn.Module`**, gradient reversal has one implementation, and
  model capabilities are read from one table.

- **Degradation sweeps are not comparable across this release.** The EMI axis (D32) joins the
  registry, k-space grids are centred, noise and random draws are per sample (a batch neighbour
  no longer changes a sample), and each sweep axis draws its seed through `derive_axis_seed`.
  `b0_drift` now displaces content by `-df / BW_px` (and `-df N ESP` in EPI), the sign of every
  other off-resonance axis. `b1_transmit` and `dielectric_b1` reference their seeded B1+ map
  to the transmit calibration (mean flip angle over the object is nominal), so the standing
  wave no longer darkens low-field images globally. `tse_t2_blur` with an echo train longer
  than the phase-encode lines acquires it single-shot.
- `DigitalTwinDegradation(pe_axis=)` is required: the TorchIO axis carrying phase-encode is
  declared, never inferred.
- Import paths: the registry queries (`list_degradations`, `slice_capable_degradations`,
  `requirement_free_degradations`, `affected_components`, `is_phase_only`, ...) moved from
  `degradations.registry` to `degradations.registry_queries`, and the scanner presets
  (`FASTMRI_3T`, `M4RAW_03T`, `PRESETS`, `resolve_profile`) from `scanner_profile` to
  `scanner_presets`. The package `spectramr.infrastructure.physics.degradations` still
  exports the queries.
- `physics.digital_twin.acquisition.voxel_mm` is accepted in `slice_2d`, where the
  mm-declared 2-D kernels read it.

### Removed
- `spectramr.infrastructure.physics.digital_twin_extensions`: its contents live in
  `spectramr.infrastructure.physics.degradations`; import from there.
- `ScannerProfile.from_acquisition_params`, which had no production caller and set B0 from
  a header beside the `physics.field_strength` owner.
- `CheckpointDirector`, `CheckpointService`, `ICheckpointManager`, the checkpoint
  delegate, the `best.pt` alias, the best-EMA sidecar, the DeepSpeed consolidated best
  file and the checkpoint key ladder (`CHECKPOINT_STATE_KEYS`/`resolve_state_dict`).
- Config keys: `checkpoint.pretrained_path`, `checkpoint.resume_training`,
  `checkpoint.resume_from` (now `training.distillation.teacher_checkpoint`),
  `parallel.deepspeed.save_consolidated_best`, and six existence-only prior checkpoint
  fields.
- `CheckpointDirector.cleanup_old_checkpoints`, which no code path called, and
  `CheckpointService`'s retention sweep, which globbed a format no training-path
  checkpoint uses and was unscoped to the run. `checkpointing.retention` is now the
  one owner of retention.
- **The exception-selected checkpoint fallback**. When the periodic
  `CheckpointDirector` save raised, the loop wrote a generator-only
  `checkpoint_step_N.safetensors` into `checkpoint.checkpoint_dir` through
  `CheckpointService` and trained on. That file had no discriminator, schedulers or
  EMA, could land in another directory than every sibling checkpoint, and, at a
  higher step than the last director file, was what `--resume auto` selected. A
  failed periodic or final save now raises and the run fails with the cause;
  `<training.output_dir>/checkpoints` is the only destination.
- **`checkpoint.keep_best_n`**. Nothing read it: the best checkpoint is the
  single file `best.<format>`, replaced on each improvement. A declaration is
  now refused at load by name (`config/schemas/removals.py`), and it is drained from
  every loadable `1.0` config in `experiments/`, the 1.0 template and the in-repo
  reference configs. A saved `resolved_config.json` from an earlier run still
  rebuilds: the snapshot reload drops removed keys with a warning.
- **`checkpoint.checkpoint_dir` and its `save_dir` alias**. No checkpoint
  was written there, and resume and `run_summary.json` look in
  `<training.output_dir>/checkpoints`. The key's one effect was that
  the pre-1.0 checkpoint service created it at startup, so every arm on the
  `./checkpoints` default left an empty `checkpoints/` under the launch directory. The
  checkpoint store creates nothing at construction, and a config declaring either spelling is
  refused with the reason, and drained from every loadable `1.0` config in
  `experiments/`. Checkpoint locations of existing runs are unchanged.
  `cli/manifest_dispatch` and HPO trials no longer override the key.

### Fixed
- `DigitalTwinDegradation` (`physics.digital_twin.apply_as_transform`): the transform builder
  hard-coded `pe_axis="W"`. It now reads the dataset's `data.acquisition.phase_encode_axis`
  (`-2` -> `W`, `-1` -> `H`), and stamps `pe_axis_source` in the transform's applied record;
  without a `data.acquisition` block it keeps `W`, stamped `undeclared`. **Outputs change** for
  any twin-transform arm on M4Raw T1/T2/FLAIR or fastMRI brain (`phase_encode_axis: -1`): the
  PE/RO-asymmetric twin operators (spin-warp B0 shift, motion ghosts, Nyquist ghost, partial
  Fourier, `tse_t2_blur`, `fov_foldover`) now act on the declared axes. No arm in `experiments/`
  sets `apply_as_transform: true` today. A `volume_3d` scanner profile at this boundary now
  raises: the raw k-space it reads is multislice.
- `simulate_ulf_from_hf`: `SimulateULFFromHF` displaced its B0 and Maxwell shifts along the
  phase-encode axis (EPI physics), but spin-warp/TSE off-resonance displaces along readout. A new
  `sequence: Literal["spin_warp", "epi"]` knob (default `"spin_warp"`) selects the axis: with
  `pe_axis="H"` the shifts now move along W; `sequence: epi` restores the previous phase-encode
  behaviour. The warp is now identity-exact (`align_corners=True`, (x, y, z) grid). A missing source
  image or a non-4-D tensor now raises instead of logging a warning and skipping, and an unknown
  `pe_axis` raises. **Outputs change** for
  every arm that uses `SimulateULFFromHF` with a phase-encode shift.
- `realistic_degradations`: `B0GeometricDistortion` and `ElasticDeformation3D` stacked their
  `grid_sample` grid as (z, y, x) although 5-D `grid_sample` reads (x, y, z), which transposed
  non-cubic volumes even at zero field, and used `linspace(-1, 1)` with `align_corners=False`
  (a half-voxel resample). Grids are now (x, y, z) with `align_corners=True`, so a zero field is the
  exact identity. `B0GeometricDistortion(readout_dim=)` is replaced by a required `shift_dim` in
  `{3, 4}` (H or W); `RandomB0Distortion` passes `4`, the axis it effectively shifted before.
  **Outputs change** for every config with `augmentation.enable_b0_distortion: true`.
- **`predict`/`infer` rebuild runs whose snapshot names a removed key.** Settings are
  rebuilt from the `_declared` block of a run's `resolved_config.json`, and the
  schema refused any key retired after the run was written. Since
  `early_stopping.check_interval` was removed, that refused every run trained
  from the 16 n2n/self_supervised arms that declared it. The rebuild now drops keys
  listed in `removals.py`, with one warning naming each. Nothing read them, so the
  rebuilt run is the one that trained. Authored YAMLs are still refused.
- **The final checkpoint carries the strategy-owned state and the live AMP
  scaler**. Its pre-1.0 save path was the only one that omitted the strategy,
  so the file `--resume auto` selects when a finished run is extended held no
  strategy state and the scaler of an object that never saw a gradient. Every save
  (periodic, best, loss-schedule and final) now goes through `checkpointing.capture`,
  so their contents cannot drift apart again.
- **`checkpoint.keep_last_n` is applied on the training path.** Every periodic
  checkpoint used to stay on disk. After each step save the run keeps the
  `keep_last_n` highest-step `step_NNNNNNNN.<format>` files in its `checkpoints/`
  and deletes the older ones. The best file, other names, and steps above the
  triggering save are never touched. Under DeepSpeed each
  pruned file's ZeRO tag directory is deleted with it, so a resume always finds a
  matched pair; the `best` tag and the tag DeepSpeed's `latest` file names are kept.
- **The dev series could not be built at all.** `build_dist.py` compared
  `CHANGELOG.md`'s newest dated heading against the wheel's version as strings,
  but `bump_version.py nightly` deliberately writes a dev build no heading -- so
  on the 0.1.3 series the changelog read `0.1.2`, the wheel read `0.1.3.dev1`,
  and the build failed on a tree that was correct. `docs/versioning.rst`
  meanwhile described `nightly` as the branch that "exists to be installed and
  tried". The changelog is now judged by shape: a release must carry its own
  dated heading, a dev build must carry an open `[Unreleased]` section and must
  not name a version already released.
- **Two comparators owned "do the version sources agree".** `bump_version.py
  show` compared `len(set(values)) != 1`, which cannot express a dev build, and
  so reported `DISAGREEMENT` on every tree its own `nightly` mode had just
  written. Both now call `build_dist.version_disagreements`, which takes the
  reference version and the raw changelog text (non-negotiable 17).

- **Training produced NaN weights at the first optimizer step** on arms using the
  k-space magnitude clamp: the square root was taken before a lower bound was
  applied to the squared modulus.
- **Coil maps were dropped at the Fourier bridge**, so every arm declaring the
  coil-subspace residual crashed at the first iteration; and validation raised on
  `null_space_content` because the t=0 probe did not pass its mask on.
- **Three prior-method baselines did not run their authors' methods**, EMA
  blended zero tensors on 75 arms with a validation swap that could not restore
  the weights, and five backbone arms could not build a model.
- **The SSL k-space adjoint rendered k-space as an image**, so the n2n cohort
  did not train.
- The k-space mask no longer writes in place, a severed autograd graph in one
  strategy is reconnected, and `contrast_idx` is aligned to the flattened batch.

### Security
- **Six open vulnerability alerts on the published repository, closed by three
  lockfile bumps.** `urllib3` 2.5.0 -> 2.7.0 (four *high* advisories: cross-origin
  forwarding of sensitive headers through a proxy, and three decompression-bomb
  paths patched in 2.6.0 / 2.6.3 / 2.7.0), `idna` 3.13 -> 3.15 (specification
  deviation) and `pydantic-settings` 2.14.1 -> 2.14.2 (`NestedSecretsSettingsSource`
  follows symlinks). Dependabot raised all three against `adnaneGdihi/spectraMR`
  (#11, #12, #13); they are applied here because an export snapshot **replaces** the
  published tree, so a bump that lands only there is reverted by the next publish.
  `pydantic-settings>=2.14` in `pyproject.toml` already admits 2.14.2, and
  the other two are transitive, so no declared constraint changes.

### Migration
- Convert pre-1.0 runs once with `convert_checkpoints_v1.py <run_dir>` (maintainer tree, `scripts/migrations/`; not in the public export)
  before `--resume` or `predict` on them.
- Convert a run only while no job can write to it: finish or `scancel` its chain first.
  A conversion killed at any point finishes when the same command is rerun; one that
  another writer touched refuses, changes nothing, and prints an inventory.

## [0.1.2] - 2026-09-05

### Fixed
- **The Read the Docs build, which had failed on every version since 0.1.0.** Every
  build died in `pre_install` at ~22 s -- `latest`, `stable` and the Dependabot PR
  builds alike -- so the sphinx phase had never once executed there. `build.jobs`
  runs before Read the Docs upgrades pip, so the CPU-torch line executed under the
  `pip==23.1` that virtualenv seeds; that pip compares a wheel's metadata `Name:`
  against the index's project name without PEP 503 normalisation, discarded its own
  valid `typing_extensions` wheel, fell back to the sdist, and could not resolve the
  sdist's `flit_core` build dependency because `--index-url` replaces PyPI rather
  than adding to it. `pip install --upgrade pip` now runs first in `pre_install`.
- **The published documentation announced the wrong version.** `docs/conf.py` set
  `release` from a literal `"0.1.0"` -- a fifth version declaration that
  `build_dist.py` does not reconcile against the other four -- so every rendered page
  still said `0.1.0` after `v0.1.1` was cut. `conf.py` now parses `__version__` out of
  `src/spectramr/__init__.py`, the single writer, as text rather than by importing the
  package, and raises rather than falling back to a placeholder.
- **`MetricsRegistry` could answer with a wrong value instead of an error.** `clear()`,
  `snapshot()` and `restore()` were three independent enumerations of the mutable
  registration tables, and one of them was incomplete: the test-isolation helper
  restored three of the six tables `clear()` wipes, so `_needs` stayed empty for the
  rest of the process and every later `needs()` returned `()` -- which the caller
  cannot tell apart from "declares nothing". Under `pytest-xdist` that made the
  failure set depend on which test files shared a worker. All three helpers now
  iterate one declared tuple, and a test in `test_registry.py` fails if a table is
  added without listing it.

### Changed
- The export no longer ships 20 test files that could only fail here, because they
  exercise internal scripts and experiment cohorts this repository does not carry.
  `tests/utils/repo_scripts.py` gains `require_repo_file` and `skip_if_public_export`,
  so a test needing a file the export omits skips with a reason instead of erroring.
  The published tree goes from 4790 files to 4771.
- `make fuzz` and `make mutate` use the `$(VENV)` prefix the rest of the Makefile
  already uses, rather than spelling `. .venv/bin/activate` twice per target.
- Dependencies: `monai` 1.5.2 -> 1.6.0, `pillow` 12.2.0 -> 12.3.0, `setuptools`
  81.0.0 -> 83.0.0.


## [0.1.1] - 2026-09-04

### Added
- `scripts/release/zenodo_deposit.py` can deposit a **new version** of the published
  Zenodo record (`actions/newversion`) instead of only minting a new record, and
  discards the files Zenodo inherits from the previous version before uploading.
- README: a "Bring your own code" guide covering the three plugin-discovery layers
  (entry points, `SPECTRAMR_PLUGINS`, `plugins.paths`) and the collision rules.
- `.readthedocs.yaml` pre-installs the CPU torch wheel, so a docs build does not
  resolve the 5.1 GB CUDA stack it never uses.
- The **version policy** is written down and mechanised: `docs/versioning.rst` states the
  MAJOR.MINOR.BUILD scheme and the branch-to-version mapping (`main` carries stable
  releases, `nightly` the latest build, `dev` integration), and
  `scripts/release/bump_version.py` is the sole **writer** of the four independent
  version statements that `build_dist.py` compares -- a writer with its own idea of
  where the version lives is the second owner non-negotiable 17 forbids.
- The published repository's settings are a **declared, diffable model**
  (`public_repo_settings.yaml` in the research tree's release lane, which the export
  deliberately withholds) with `public_settings_diff.py` to compare it against the live
  repository and `public_settings_apply.py` to converge it, rather than console state
  nobody can review.
- The published repository runs a **two-lane CI**: a blocking `pr-required` lane and an
  advisory lane, shipped through the export overlay, plus a `manual-full-suite` workflow
  for the tiers too long to gate a PR on.
- The release lane -- build, test suite, GitHub release -- runs on the self-hosted
  `thor` runner.

### Changed
- The Zenodo concept-DOI check is now a gate that raises **before** `actions/publish`
  rather than a note printed after it; the weaker copy in `report_badge` is gone.
- README badges: the licence badge moves to the dynamic form now that the repository
  is public, and ~90 lines of commented-out badge archaeology were removed.
- Every GitHub Actions reference is **SHA-pinned**, and zizmor's advisory rules are
  absolute rather than best-effort.
- `gudhi` and `scalene` are marked off `linux/aarch64`, so `pip install -e ".[dev]"`
  resolves on ARM64. The two are excluded for *different* reasons: gudhi publishes
  neither an aarch64 wheel nor an sdist, so there is nothing to install; scalene ships
  an sdist but no linux-aarch64 wheel, so it would compile four native objects as a
  side effect of installing the test suite. macOS arm64 keeps its scalene wheel.
- `CubicalPHWassersteinLoss`'s `ImportError` now names **which** package is missing
  rather than the union of both, and on `linux/aarch64` says that the `[topology]`
  extra cannot supply gudhi there -- pointing at an extra that cannot help sends the
  reader round a loop that ends back at the same error.

### Removed
- README: the "What pip actually resolves" section. The load-bearing part -- cu126 is
  the last wheel lane shipping `sm_70`, so a V100 needs it -- is now under
  Installation as "Pinning the CUDA build".

### Fixed
- The public export ships `tests/unit/release/conftest.py`. A dropped `conftest.py` is a
  different failure shape from a dropped test subject: pytest resolves the bare name
  against the **root** `conftest.py`, fails to find the fixture, and aborts collection
  for the whole directory -- so the published tree lost far more than the one file, and
  only in the export. `test_export_public_tree.py` now gates that shape.

## [0.1.0] - 2026-09-04

<!-- Cut from `[Unreleased]` in preparation for the `v0.1.0` tag, which is the
     action that actually publishes. The heading is not cosmetic: it is one of the
     four version declarations `scripts/release/build_dist.py` reconciles, and
     `changelog_version()` deliberately SKIPS `[Unreleased]`, so while this section
     carried that heading the reconciler reported `CHANGELOG.md: unreadable` and
     `release.yml` would have failed at the build step -- before reaching PyPI --
     for every tag pushed. Verified by calling the reconciler directly rather than
     by reading it.

     The date must equal the day the tag is pushed. If that slips, change it here
     first; the tag is what makes the claim public, and until it is pushed this
     heading claims nothing that a reader can see. The earlier version of this file
     dated a released 0.1.0 at 2026-08-01 while no tag, no GitHub release and no
     PyPI distribution existed, which is the failure this note exists to prevent. -->

### Added
- Initial public release of spectraMR.
- Multi-paradigm training framework: 206 `training_mode` keys resolving to 153
  training-strategy classes.
- 586 registered models, reachable from a cold import after
  `populate_model_registry()`.
- 217 registered losses and 213 registered metrics, across image, k-space,
  complex, physics, adversarial, latent, distillation and virtual-fiducial
  domains.

<!-- Every count above is a REGISTRATION count, produced by calling
     populate_model_registry() and reading len(MODEL_REGISTRY) -- not a
     decorator-site grep. The two
     are different questions and nothing in CI compares them: a grep counts every
     textual occurrence, including the ones in comments, docstrings and tests, while
     the registry is what a config can actually reach. They also drift, in both
     directions -- the metric count above was 211 here and measured 213, and the
     model count of 590 above is an earlier reading than the rest. Re-run the snippet
     before changing a number here; do not carry one forward, and do not let a
     verified number vouch for its neighbour. -->
- Three-tier audit ladder (Tier 0 schema, Tier 1 static cross-validation,
  Tier 2 synthetic forward probe).
- MRI physics single source of truth under `src/spectramr/infrastructure/physics/`.
- Sphinx documentation and a Read the Docs build configuration
  (`.readthedocs.yaml`). The hosted site is not live as of v0.1.0.
- Apache-2.0 licence + clinical-use disclaimer.
- PyPI Trusted Publishing pipeline (`release.yml`) producing wheel + sdist on tag
  push. `spectramr` 0.1.0 is published, carrying both artefacts
  (`spectramr-0.1.0-py3-none-any.whl` and `spectramr-0.1.0.tar.gz`).
- GitHub Actions CI on pull requests: a blocking `pr-required` lane (changed-line
  lint, repository guards, architecture fitness functions, unit-test collection,
  physics tests, dependency and secret scanning) aggregated behind a single
  `required` check; an advisory `pr-advisory` lane (full lint, mypy, pre-commit,
  docs build, dependency review, zizmor); and CodeQL. The blocking lane runs the
  physics and architecture suites and **collects** the unit suite — it does not
  execute the full unit suite, which is too long for per-PR CI.
- Issue templates (bug / feature / paradigm-proposal) and PR template with DCO
  sign-off checklist.

<!-- Both links resolve as of 2026-09-04: `v0.1.0` is pushed and the GitHub Release
     is published. Verified by status, and the probe was checked against a tag that
     does not exist first -- `releases/tag/v9.9.9` and `compare/v9.9.9...HEAD` both
     return 404, so the 200s here mean something. The `[0.1.0]` heading date above
     and `date-released` in CITATION.cff are two further declarations of the same
     day, and nothing reconciles the three; change them together. -->
[Unreleased]: https://github.com/adnaneGdihi/spectramr/compare/v1.5.0...HEAD
[1.5.0]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.5.0
[1.4.1]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.4.1
[1.4.0]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.4.0
[1.3.3]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.3.3
[1.3.2]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.3.2
[1.3.1]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.3.1
[1.3.0]: https://github.com/adnaneGdihi/spectramr/releases/tag/v1.3.0
[0.1.2]: https://github.com/adnaneGdihi/spectramr/releases/tag/v0.1.2
[0.1.1]: https://github.com/adnaneGdihi/spectramr/releases/tag/v0.1.1
[0.1.0]: https://github.com/adnaneGdihi/spectramr/releases/tag/v0.1.0
