# HITRAN data

At first launch, iSLAT downloads from [HITRAN](https://hitran.org/) the data for a default list of molecules: H2,
H2O, CO, CO2, CH4, HCN, NH3, OH, C2H2, C2H4, C2H6, C4H2, HC3N and some of their isotopologues. These data files are
stored in the folder `iSLAT/DATAFILES/HITRANdata` and are available to load and use in iSLAT. Any additional molecule
or isotopologue can be downloaded from HITRAN with the **HITRAN Query** function in iSLAT (see
[GUI functions](gui.md#manage-molecules-menu)).

The current HITRAN data release is described in
[Gordon et al. 2026](https://www.sciencedirect.com/science/article/pii/S0022407326000014?via%3Dihub). As of iSLAT
version 4.05, we have included two line lists provided in
[Arabhavi et al. 2024](https://ui.adsabs.harvard.edu/abs/2024Sci...384.1086A/abstract) and the
[HITEMP](https://scixplorer.org/abs/2010JQSRT.111.2139R/abstract) line lists for CO and H2O; if you use these, please
cite the respective references.
