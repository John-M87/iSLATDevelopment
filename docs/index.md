```{image} ../iSLAT/DATAFILES/CONFIG/Logos/Logo1.png
:alt: iSLAT logo
:width: 320px
:align: center
:class: islat-logo
```

# Introduction

**iSLAT** (the **i**nteractive **S**pectral-**L**ine **A**nalysis **T**ool) is a python package that provides an
interactive interface for the visualization, exploration, and analysis of molecular spectra. Synthetic spectra are
made using a simple slab model written by Simon Bruderer and originally described in
[Banzatti et al. 2012](https://ui.adsabs.harvard.edu/abs/2012ApJ...745...90B/abstract); the code uses molecular data
from [HITRAN](https://hitran.org/) ([Gordon et al. 2022](https://www.sciencedirect.com/science/article/pii/S0022407321004416),
[Gordon et al. 2026](https://www.sciencedirect.com/science/article/pii/S0022407326000014?via%3Dihub)).

iSLAT has been developed for and tested on spectra at infrared wavelengths as observed at different resolving powers
(R = 700-90,000) with: JWST-MIRI, Spitzer-IRS, VLT-CRIRES, IRTF-ISHELL. Examples of these spectra are included for
users to practice with the tool functionalities across a range of resolving powers (see [Examples](examples/index)).
iSLAT has been built as a flexible tool that should work with one-dimensional molecular spectra observed with other
instruments too, provided that some requirements are met.

The first public version of iSLAT (version 4) is presented and described in
[Jellison et al. 2024](https://ui.adsabs.harvard.edu/abs/2024arXiv240204060J/abstract) and is still accessible in the
branch `version4-retired`. This is the new version of iSLAT (version 5), which includes significant improvements and
updates as described in this documentation.

```{toctree}
:maxdepth: 2

installation
getting-started
gui
data-files
model
hitran
examples/index
acknowledgements
citing
api/index
```
