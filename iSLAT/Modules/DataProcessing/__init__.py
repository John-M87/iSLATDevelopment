"""
DataProcessing - Spectral data processing, fitting, and analysis.

Data is passed directly through method parameters, but most methods also accept an optional reference to the main iSLAT instance for accessing shared data and configuration when needed. 
This allows for flexible usage of the processing services both within the main application flow and in more standalone contexts (e.g., batch processing scripts).
"""

from .BatchFittingService import BatchFittingService
from .chi2spectrum import Chi2Spectrum
from .DeblendingService import DeblendingService
from .FittingEngine import FittingEngine
from .LineAnalyzer import LineAnalyzer
from .LineFilterExpression import (
    Condition,
    ConditionError,
    ConditionGroup,
    FilterExpression,
    MaskContext,
)
from .LineIdentity import LineRef, match_line
from .LineListMaker import LineListMaker
from .LineRangeSearch import (
    LineSearchError,
    LineSearchResult,
    search_line_lists,
)
from .LineSaveService import LineSaveService
from .PartitionFunctionExtender import (
    EXTENSION_MODES,
    ExtendedPartition,
    ExtensionMode,
    extend_partition_function,
    register_extension_mode,
)
from .SampleStack import SampleSpectrum, SampleStackBuilder
from .Slabfit import SlabFit, SlabModel

__all__ = [
    "Chi2Spectrum",
    "SlabModel",
    "SlabFit",
    "FittingEngine",
    "LineAnalyzer",
    "BatchFittingService",
    "DeblendingService",
    "LineSaveService",
    "LineListMaker",
    "Condition",
    "ConditionError",
    "ConditionGroup",
    "FilterExpression",
    "MaskContext",
    "EXTENSION_MODES",
    "ExtendedPartition",
    "ExtensionMode",
    "extend_partition_function",
    "register_extension_mode",
    "LineSearchError",
    "LineSearchResult",
    "search_line_lists",
    "SampleSpectrum",
    "SampleStackBuilder",
    "LineRef",
    "match_line",
]