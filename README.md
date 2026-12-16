<p align="center">
  <img src="imgs/mosaic_logo.png" alt="MOSAIC logo" width="220">
</p>

# MOSAIC

MOSAIC is a Python framework for single-vesicle imaging analysis. It provides
interactive tools and workflows for:

- Colocalization analysis
- Time-series analysis
- Single-particle tracking and trajectory feature analysis

## Requirements

- Conda
- Python 3.10
- TIFF-format microscopy images

## Installation

Create and activate the Conda environment from the repository root:

```bash
conda env create -f mosaic_environment.yml
conda activate mosaic
```

The environment includes the dependencies used by the package and its
interactive notebooks.

## Notebooks

With the environment active, launch JupyterLab from the repository root:

```bash
jupyter lab
```

The notebooks provide examples and supporting material:

- [Colocalization example](01%20Example%20Mosaic%20Colocalization.ipynb)
- [Time-series example](02%20Example%20Mosaic%20Time%20Series.ipynb)
- [Tracking example](03%20Example%20Mosaic%20Tracking.ipynb)
- [Extended feature analysis](04%20Extended%20feature%20analysis.ipynb)
- [Tests and figures](05%20Test%20and%20figures.ipynb)
- [Documentation notebook](06%20Docs.ipynb)

For an introduction to the analysis modes and setup, see the
[installation guide](00%20Intro%20and%20Installation%20guide.md).

## License

MOSAIC is distributed under the [MIT License](LICENSE).
