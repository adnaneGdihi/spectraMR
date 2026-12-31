"""The public options of the library's twin that no configuration sets, each with its reason.

An entry is ``module.name`` (a function or class that no code uses), ``module.name.option``,
``module.name.*`` (every option of one) or ``module.*`` (a module of internals). A new option of the
library that is not set and not here fails ``test_twin_options_reach_the_config``: give it a field in
``data.scanner_twin``, or a line here.
"""

from __future__ import annotations

INTERNAL = "an inner step of the library: it takes what scan, play or the render functions prepared"
RESULT = "what a library function returns, not what it is given"
SEPARATE_NOISE = "the noise of an item is added by the data set, from the item's own seed"
NUMERICS = "an accuracy of the simulation, not a property of a scan or a patient"

#: Reason to entries.
UNREACHED: dict[str, tuple[str, ...]] = {
    INTERNAL: (
        "aorta_anatomy.wider", "aorta_anatomy.cleared_chest", "aorta_disease.with_spindle", "aorta_disease.paint_wall",
        "aortic_streams.through_valve", "aortic_streams.helix.*", "pulse_wave.*", "vessel_anatomy.add_aortic_branches",
        "aorta_anatomy.add_pulmonary_arteries", "reception.sum_of_plays",
        "vessel_flap.*",
        "elastic_wave.phase_seen", "image_grid.centred_image", "lung_regions.lung_mask",
        "lung_regions.scaled_by_regions", "many_fields.play_factors", "metabolites.tissue_metabolites",
        "tissue_heating.heated", "tissue_stiffness.modulus.frequency",
        "body_joints.*", "wall_reservoir.*",
        "beat_ways.*", "eddy_order.*", "flow_pose.*", "flow_sum.*", "flow_trace.*", "gated_volume.*",
        "net_volume.*", "prescan.shim.*", "scanner_at_rest.*", "sequence_read.played_as", "sequence_read.read_periods",
        "sequence_read.read_roles", "tissue_dephasing.Lesion", "tissue_maps.t2_prime_of",
        "tissue_maps.whole_thickness",
        "vessel_anatomy.willis_net.*",
        "vessel_net.*", "vessel_wall.distension", "vessel_wall.Wall", "vessel_wall.with_walls",
        "volume_flow.Instant", "volume_flow.instants.*", "volume_flow.VolumeFlow",
        "blood_flow.add_flow", "blood_flow.blood_flow_factors", "blood_flow.blood_only",
        "blood_flow.flowing", "blood_flow.inflow_ratio", "cine_order.*", "contrast_signal.*",
        "flow_edge.*", "flow_moments.*", "functional_basis.*", "functional_components.*",
        "functional_layout.*", "functional_networks.along_ribbon", "functional_networks.draw_networks",
        "functional_networks.draw_veins", "functional_networks.nodes_of",
        "functional_noise.NoiseDraw", "functional_noise.draw_noise.*", "functional_noise.noise_maps",
        "functional_nuisance.draw_nuisance",
        "functional_paradigm.hrf_kernel", "functional_paradigm.hrf_shape",
        "functional_paradigm.region_courses", "functional_paradigm.region_responses",
        "functional_paradigm.task_response", "functional_play.shared_basis",
        "functional_regions.draw_regions", "functional_regions.placed_regions",
        "functional_regions.truth_maps", "functional_tissue.chosen_t2_prime",
        "functional_tissue.published_record",
        "fat_pulse.pulse_weight", "fat_pulse.with_fat_pulse", "scanner_errors.as_played",
        "functional_motion.draw_poses.tr_s", "functional_networks.Node", "growth_step.*", "heart_function.wall_radii",
        "heart_rhythm.HeartState", "heart_rhythm.end_systoles",
        "heart_rhythm.expected_stroke", "heart_rhythm.heart_state", "heart_rhythm.real_times",
        "heart_rhythm.true_waves", "heterogeneous_growth.correlated_noise",
        "heterogeneous_growth.coefficient_fields", "heterogeneous_growth.draw_satellites",
        "heterogeneous_growth.first_visible.start", "heterogeneous_growth.grow_heterogeneous.events",
        "heterogeneous_growth.grow_heterogeneous.rates", "heterogeneous_growth.tissue_density.inverse",
        "lesion_insert.lesion_ratios", "lesion_insert.paint.*", "lesion_insert.soften",
        "measured_identify.determinable", "measured_labels.class_values", "measured_maps.table_value",
        "measured_search.solve_times", "patient_motion.in_systole",
        "patient_susceptibility.susceptibility_field.*",
        "patient_susceptibility.intravoxel_spread.through_hz", "patient_twin.disease_masks",
        "patient_twin.render_phases", "pool_spread.*", "pulseq.AdcEvent",
        "repetition_errors.*", "running_errors.*", "running_order.*", "running_slice.*",
        "saturation_check.*",
        "saturation_scan.prepared.*", "scanner_closed.scan_flows",
        "scanner_closed_slice.*", "scanner_errors.held_at", "scanner_errors.profile_scales",
        "scanner_errors.field_at", "scanner_errors.moved_fields", "scanner_factor.*",
        "scanner_fields.Loop", "scanner_fields.loop_field", "scanner_fields.wavenumber",
        "metal_implant.implant_shift", "scanner_flow.*", "scanner_lines.*", "scanner_running.*", "scanner_sequence.*",
        "scanner_states.*", "scanner_steady.*", "scanner_tissue.*", "scanner_tissue_direct.*",
        "scanner_tissue_check.*", "scanner_tissue_fit.*", "scanner_tissue_sum.*",
        "scanner_volume.play_flows", "scanner_volume.play_slice", "scanner_volume.slab_layout",
        "sequence_blocks.*",
        "scanner_echo_lines.*", "readout_clock.*", "image_grid.*", "many_fields.*", "scanner_line_terms.line_terms.*", "slice_layout.*",
        "sequence_library.parsed_sequence.ideal_spoiling", "sequence_events.*", "sequence_options.*", "sequence_parts.*",
        "sequence_pathway.pathway", "sequence_pathway.solved_area", "sequence_planar.*", "sequence_registry.family.*",
        "sequence_sampling.*", "sequence_slices.groups_of", "sequence_slices.partition_moments",
        "sequence_slices.slice_of_readout", "sequence_slices.slice_places_mm", "sequence_slices.slice_sequence",
        "sequence_noncartesian.half_spoke", "sequence_noncartesian.spiral_waves",
        "sequence_noncartesian.square.family",
        "sequence_trajectories.*", "tissue_flow.asl_difference", "tissue_micro.plasma_concentration",
        "tissue_micro.relaxivity", "tissue_micro.tissue_concentration", "tissue_ops.*",
        "tissue_pools.TissuePools", "tissue_pools.check_pools", "tumour_growth.GrowthFields.*",
        "tumour_growth.grow_tumour.events",
        "tumour_growth.grow_tumour.rates", "velocity_field.*", "vessel_path.Tube",
        "vessel_path.cerebral_paths.semi_axes_mm",
        "vessel_path.near_path", "vessel_path.profile_gain", "vessel_path.along",
        "vessel_volume.paint_vessels", "vessel_volume.slice_flow", "volume_flow.stack_identity",
        "demographics.brain_share", "demographics.fluid_share", "fat_spectrum.line_parts",
        "functional_balloon.extraction", "tissue_susceptibility.susceptibility_map", "connected_body.Station",
        "fibre_layout.*",
        "functional_balloon.steady_state", "functional_record.*", "haemorrhage.bled_course",
        "haemorrhage.haemorrhage_course", "ms_course.*",
        "patient_susceptibility.susceptibility_of", "spectroscopy_engine.*", "stroke_course.*",
        "disease_interaction.named_rank", "disease_interaction.multiplied", "disease_interaction.combined.*",
        "disease_interaction.check_interaction",
        "t1rho.lock_weight", "tissue_maps.decay_exponent", "tissue_maps.refuse_tensor",
        "reception.coil_matrix", "reception.white.*", "reception.with_reception.name",
        "tissue_micro.smooth_direction", "tumour_course.tumour_course", "tumour_growth.diffusivity",
        "tumour_growth.longest_step", "tumour_start.held_density", "vessel_swirl.with_swirl", "vessel_volume.as_blood", "vessel_waves.*",
        "functional_drains.drained", "spin_blood.blood_parts", "spin_compartments.watson_angles",
        "spin_physics.BoundPool", "spin_physics.CellPools", "spin_play.*", "spin_scene.*",
        "course_together.*", "stroke_territory.*",
        "vial_phantom.disc_labels", "sequence_limits.sequence_report",
    ),
    RESULT: (
        "aorta_disease.DiseasedAorta",
        "cine.Cine", "digitiser.Digitised", "functional_series.FunctionalSeries", "measured_fit.FittedObject",
        "measured_object.MeasuredObject", "phase_contrast.PhaseContrast", "pulseq.PulseqSequence.*",
        "saturation_scan.SaturationScan", "scanner_twin.Played", "scanner_twin.Scan.*",
        "sequence_encoding.Encoding",
        "first_pass.FirstPass", "perfusion_kinetics.AslSeries", "functional_balloon.BalloonState", "functional_echoes.MultiEchoSeries",
        "ablation.Thermometry", "deuterium.Label", "elastic_wave.Elastography", "elastic_wave.Wave",
        "fluorine.FluorineScan", "hyperpolarised_carbon.CarbonSeries", "lung_ventilation.VentilationSeries",
        "lung_xenon.XenonScan", "measured_head.MeasuredHead", "metabolites.Metabolite", "phosphorus.Line", "sodium.Sodium",
        "eeg_fmri.Eeg", "spectroscopy.Spectra", "tissue_heating.Heating", "tissue_stiffness.Modulus",
        "tissue_fibres.FibreTruth", "tissue_fibres.fibre_truth", "metal_implant.Implanted",
        "compare_geometry.Disc", "compare_geometry.Distortion",
    ),
    "a setting of the library's analysis of a quantity scan, whose result is the baseline and no target": (
        "ablation.temperature_change.order", "ablation.temperature_change.unheated",
        "deuterium.fit_deuterium.tissue", "elastic_wave.stiffness_map.average",
        "elastic_wave.stiffness_map.smooth", "hyperpolarised_carbon.fit_kpl.threshold",
        "lung_xenon.dixon_te_ms.earliest_ms", "lung_xenon.gas_exchange.threshold",
    ),
    "a number of a region, or columns for a solver of spectra: no metric or baseline here reads them": (
        "fluorine.count_cells", "lung_ventilation.fractional_ventilation", "spectroscopy.basis.*",
    ),
    "the library's cleaning of an EEG and what it predicts: no strategy, metric or baseline reads one": (
        "eeg_fmri.alpha_course", "eeg_fmri.expected_bold", "eeg_fmri.remove_gradient",
        "eeg_fmri.remove_pulse",
    ),
    "a quantity scan is of one slice, through the centre of the lungs and of the heat": (
        "lung_ventilation.ventilation_series.slice_index", "tissue_heating.heat.z_mm",
    ),
    "item: session scans several TR and TE of a rodent, and the mapping strategies learn T1 and T2 of them": (
        "rodent.RelaxationScan", "rodent.fit_relaxation", "rodent.measure_relaxation",
    ),
    "scanners.*.snr0 of an anatomy states the gain of a rodent's coil, in every scan": ("rodent.rodent_scanner",),
    "every patient is drawn on two cells a voxel": ("rodent.render_rodent.oversample",),
    "scanner_twin.protocols.*.averages lowers the noise of every scan": (
        "fluorine.acquire_fluorine.averages",
    ),
    "the source of a value; one that a configuration states is given": (
        "hyperpolarised_carbon.Rates.doi", "hyperpolarised_carbon.Rates.status",
        "tissue_heating.Thermal.doi", "tissue_heating.Thermal.status",
    ),
    "quantity.scan.readout.kind names the nucleus": (
        "deuterium.DeuteriumPulse.nucleus", "phosphorus.PulseAcquire.nucleus",
    ),
    "a published table or the class of its rows: a configuration names published, not a number": (
        "functional_values.Entry", "functional_values.Value.doi", "functional_values.published_table",
        "functional_values.temporal_snr", "blood_products.Magnetic", "blood_products.magnetic_table",
        "published_values.Published", "late_lesions.Late",
        "fat_spectrum.FatLine", "fat_spectrum.fat_lines.lines",
    ),
    "the sizes of a head that returns are those of the group that nuisance.motion.kind names": (
        "functional_motion.HeadMotion.*",
    ),
    "an ASSUMPTION of the library about the pattern and the spectrum of the physiological noise": (
        "functional_noise.PhysiologicalNoise.low_frequency", "functional_noise.PhysiologicalNoise.patterns",
    ),
    "write_sequence builds it. In the coordinates of the scanner, which every item is in, its offset along the "
    "readout cancels (6e-7 of the image); scanners.*.head_offset_mm moves the patient": (
        "sequence_geometry.Geometry",
    ),
    "protocols.*.family and protocols.*.sequence give it to write_sequence by its name": (
        "sequence_cartesian.gradient_echo.partitions", "sequence_noncartesian.spiral.edge_undersampling",
    ),
    "an item is one image, whose samples are put on the grid with played_kspace": (
        "sequence_encoding.played_images",
    ),
    "a helper that proposes the times of a protocol; an item states the time that its sequence plays": (
        "sequence_cardiac.molli_inversion_times", "sequence_multi_echo.dixon_echo_times",
    ),
    SEPARATE_NOISE: (
        "patient_motion.play_moving.noise_seed", "patient_motion.scan_moving_volume.noise_seed",
        "phase_contrast.acquire_phase_contrast.noise_seed",
        "flow_import.acquire_imported.noise_seed",
        "phase_contrast_volume.acquire_volume_phase_contrast.noise_seed",
        "saturation_scan.acquire_cest.noise_seed", "saturation_scan.acquire_mt.noise_seed",
        "scanner_closed.scan_volume.noise_seed", "scanner_volume.play_volume.noise_seed",
    ),
    NUMERICS: (
        "hyperpolarised_carbon.acquire_carbon.steps", "tissue_heating.heat.step_s",
        "cine.acquire_cine.batch", "cine.acquire_cine.threads",
        "patient_susceptibility.patient_b0.cell_mm", "patient_susceptibility.volume_b0.cell_mm",
        "patient_susceptibility.patient_b0_spread.cell_mm", "scanner_closed.noisy.threads",
        "scanner_errors.ScannerErrors.eddy_merge_per_m", "scanner_errors.ScannerErrors.slice_bins",
        "scanner_errors.ScannerErrors.slice_extent", "scanner_twin.object_coils.threads",
        "scanner_twin.scan.threads", "compare_geometry.find_discs.max_misfit",
        "compare_geometry.find_discs.window_mm", "vial_phantom.vial_phantom.oversample",
    ),
    "a scanner is shimmed once: the code gives the patient at rest": (
        "patient_susceptibility.patient_b0.shim_phase", "patient_susceptibility.volume_b0.shim_phase",
    ),
    "the published filling of healthy adults: physiology.filling names it, not its rates": (
        "heart_filling.Filling.atrial", "heart_filling.Filling.early", "heart_filling.Filling.left",
    ),
    "drawn per scan from physiology: rr_ms, rhythm and the triggers": (
        "heart_rhythm.Heartbeat.beats_ms", "heart_rhythm.Heartbeat.before", "heart_rhythm.Heartbeat.kicks",
        "heart_rhythm.Heartbeat.shots_per_beat",
        "heart_rhythm.Heartbeat.strengths", "heart_rhythm.Heartbeat.triggers_s",
    ),
    "scanner_twin.head reads the five tissues the library finds, not classes of the caller's own": (
        "measured_head.object_from_shares.names",
    ),
    "scanner_twin.fat_spectrum splits the fat of every patient alike": (
        "measured_head.object_from_shares.fat",
    ),
    "the net of an abdomen keeps the library's flow to the legs; only whole_aorta_net sets another": (
        "vessel_anatomy.aortic_net.legs",
    ),
    "its lower part lies more than 160 mm below the reference slice, where no slab of a thorax reaches": (
        "aorta_anatomy.whole_aorta_net",
    ),
    "great_vessels calls the two steps of each apart: the net or its disease, and the paint or the flow": (
        "aorta_anatomy.add_thoracic_aorta", "aorta_disease.aorta_flow",
    ),
    "the library's diseased_aorta makes the jet of a valve from great_vessels.disease": (
        "aortic_streams.ValveJet",
    ),
    "helix turns the blood of the arch: its landmarks are its places": (
        "aortic_streams.ArchHelix.from_mm", "aortic_streams.ArchHelix.to_mm",
    ),
    "the library has one profile of the inflow, plug": ("cine.acquire_cine.inflow_profile",),
    "add_carotid_bifurcations draws the net of each side; at load its mean is asked for": (
        "vessel_anatomy.carotid_net.internal", "vessel_anatomy.carotid_net.jets",
        "vessel_anatomy.carotid_net.sex",
        "vessel_anatomy.carotid_net.turn_deg",
    ),
    "the artery of the anatomy is gone already: the healthy net was painted in its place": (
        "vessel_disease.paint_diseased_net.replaces",
    ),
    "SacVortex names the turn; these place it in the sac": (
        "vessel_vortex.sac_frame", "vessel_vortex.turned.*",
    ),
    "phase_contrast.flow_field: what place_flow returns": ("flow_import.ImportedFlow",),
    "drawn or built by a function of the library that the configuration does reach": (
        "chamber_flow.*", "cine_errors.*", "cine_inflow.Inflow", "cine_pulses.*",
        "patient_motion.Breathing.period_s",
        "pool_values_organs.organ_rows", "tissue_pools.pool_table",
        "vessel_flow.Vessel", "vessel_flow.waveform",
    ),
    "public magnitude images come without a receive map, a noise level, a .seq file or prior maps": (
        "measured_fit.fit_contrasts.assume", "measured_fit.fit_contrasts.foreground",
        "measured_labels.object_from_labels.noise_std", "measured_labels.object_from_labels.shading",
        "measured_noise.add_missing_noise", "measured_noise.missing_noise", "measured_noise.present_noise",
        "measured_object.object_from_image.noise_std", "measured_object.object_from_image.original",
        "measured_object.object_from_image.shading",
    ),
    "a frozen image has one contrast, so a scan of another sequence is refused, and a voxel without "
    "signal takes the table's density": (
        "measured_labels.object_from_labels.unresolved",
        "measured_object.object_from_image.other_sequences",
    ),
    "course.treatment_values sets it; the code asks for the class by the treatment's name": (
        "patient_treatments.Chemotherapy", "patient_treatments.Radiotherapy", "patient_treatments.Surgery",
    ),
    "the pools of a solute that the table lacks are not values of a scan; saturation.values sets the "
    "bound pool": ("pool_values.Solute",),
    "every patient of these classes is drawn with its disease, so no course has to start one": (
        "white_matter_course.WhiteMatterCourse.start_ml",
    ),
    "the code adds susceptibility_b0 to the off-resonance of the scan, which a corrected target loses": (
        "tissue_susceptibility.carry_susceptibility",
    ),
    "spin_physics.pools: fibres names the layout, and the seed of the patient draws it": (
        "fibre_layout.anatomical_layout", "fibre_layout.synthetic_layout",
    ),
    "asked for the place of the CSF alone; csf_velocity and csf_slab, which move it, take these": (
        "csf_flow.csf_waves.breath", "csf_flow.csf_waves.frames", "csf_flow.csf_waves.heartbeat",
        "csf_flow.csf_waves.profile", "csf_flow.csf_waves.rr_ms",
    ),
    "a scan reads the apparent diffusion of the fibres at its own b tensor, tissue_fibres.fibre_adc; the "
    "pools are the same signal at one scan per pool": (
        "tissue_fibres.fibre_pools",
    ),
    "this package computes it itself": (
        "functional_paradigm.random_events", "phase_contrast.reconstruct_velocity", "pulseq.read_pulseq.ideal_spoiling",
    ),
}  # fmt: skip
