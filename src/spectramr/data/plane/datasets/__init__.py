"""The plane's dataset classes: each owner's name and constructor over a Rust index and item core
(``spectramr_io.DatasetIndex``). The director builds these through ``chain_classes.PLANE``,
keyed by class name.
"""

from spectramr.data.plane.datasets._scanner_twin_drawn import ScannerTwinDrawnDataset
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets.bart import BartKspaceDataset
from spectramr.data.plane.datasets.bids_paired import BidsPairedDataset
from spectramr.data.plane.datasets.burgers import BurgersDataset
from spectramr.data.plane.datasets.cine import CineMRIDataset
from spectramr.data.plane.datasets.contrast_aware import ContrastAwarePairedDataset
from spectramr.data.plane.datasets.darcy import DarcyDataset
from spectramr.data.plane.datasets.field_ref import FieldRefDataset
from spectramr.data.plane.datasets.flow_synthetic import FlowSyntheticDataset
from spectramr.data.plane.datasets.fmri_bold_series import FMRIBoldSeriesDataset
from spectramr.data.plane.datasets.ismrmrd import IsmrmrdKspaceDataset
from spectramr.data.plane.datasets.m4raw import M4RawRepetitionDataset
from spectramr.data.plane.datasets.m4raw_repetition_triplet import M4RawRepetitionTripletDataset
from spectramr.data.plane.datasets.m4raw_triplet import M4RawTripletDataset
from spectramr.data.plane.datasets.noncartesian import NonCartesianSamplesDataset
from spectramr.data.plane.datasets.oracle_bssfp import OracleBssfpDataset
from spectramr.data.plane.datasets.png_paired import PngPairedDataset
from spectramr.data.plane.datasets.preprocessed import PreprocessedMRIDataset
from spectramr.data.plane.datasets.quantitative import QuantitativeMapDataset
from spectramr.data.plane.datasets.scanner_twin import (
    ScannerTwinFixedDataset,
    ScannerTwinTrainDataset,
)
from spectramr.data.plane.datasets.sfc_keys import SFCConformalFMRIKeysWrapper
from spectramr.data.plane.datasets.slice_npy import SliceDataset
from spectramr.data.plane.datasets.slice_volume import SliceVolumeDataset
from spectramr.data.plane.datasets.solver_items import SolverItemsDataset
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.plane.datasets.unpaired import UnpairedDomainDataset
from spectramr.data.plane.datasets.vendor_tagged import VendorTaggedDataset

__all__ = [
    "BartKspaceDataset",
    "BidsPairedDataset",
    "BurgersDataset",
    "CineMRIDataset",
    "ContrastAwarePairedDataset",
    "DarcyDataset",
    "FMRIBoldSeriesDataset",
    "FieldRefDataset",
    "FlowSyntheticDataset",
    "IsmrmrdKspaceDataset",
    "M4RawRepetitionDataset",
    "M4RawRepetitionTripletDataset",
    "M4RawTripletDataset",
    "NonCartesianSamplesDataset",
    "OracleBssfpDataset",
    "PngPairedDataset",
    "PreprocessedMRIDataset",
    "QuantitativeMapDataset",
    "SFCConformalFMRIKeysWrapper",
    "ScannerTwinDrawnDataset",
    "ScannerTwinFixedDataset",
    "ScannerTwinTrainDataset",
    "SliceDataset",
    "SliceVolumeDataset",
    "SolverItemsDataset",
    "TwinScanner",
    "UniversalMRIDataset",
    "UnpairedDomainDataset",
    "VendorTaggedDataset",
]
