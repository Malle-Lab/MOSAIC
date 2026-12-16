#
<div class="header">
  <img src='./imgs/mosaic_logo.png' style='display: inline; width: 45px; min-width: 45px;'/>
  <h1 style="display: inline;">MOSAIC software </h1>
</div>

MOlecular Single-vesicle Analysis and Integrated Characterization - an interactive library of image analysis tools aimed at single-vesicle analysis. 
MOSAIC addresses the preview and calibration of parameters for semi-automated image analysis.

To address different approaches to single-vesicle characterization we introduce our MOSAIC library as a Python module covering three main modes of image aqcuisitions and corresponding image analysis approach. We present these as:


1)   <img src='./imgs/mosaic_modes_tile.png' style='display: inline; width: 30px; min-width: 30px;'/> MOSAIC Colocalization
2)   <img src='./imgs/mosaic_modes_time.png' style='display: inline; width: 30px; min-width: 30px;'/> MOSAIC Timeseries
3)   <img src='./imgs/mosaic_modes_track.png' style='display: inline; width: 30px; min-width: 30px;'/> Tracking and diffusion



 ## Pre-requisites
The MOSAIC software assumes that the microscopy images are in TIFF-file format. For other bioimage file formats other available readers can be used, such as [BioIO: Image Reading, Metadata Conversion, and Image Writing for Microscopy Images in Pure Python](https://github.com/bioio-devs/bioio).


Copy or run the code block below to open a preview of the image data. For data aqcuired on the Oxford Nanoimager (ONI), a module containing functions for image formatting has been added for ease of use.
 


# Installation of MOSAIC

To use the MOSAIC framework for single-vesicle imaging analysis, follow the installation instructions below.

## Download the GitHub package and run the interactive notebooks directly

1. Download the package from GitHub.
2. Open the `mosaic` folder in your preferred editor, such as VS Code, Spyder, or a similar environment.
3. Make sure that Conda is installed and create the required environment by running:

```bash
conda env create -f mosaic_environment.yml
```

This will create the Conda environment and install the required dependencies.

4. Activate the newly created environment and use the interactive notebooks to explore your single-vesicle data.

**[Screenshots of Spyder installation]**

**[Screenshots of VS Code installation]**

## Command-line installation

1. Open your Anaconda Prompt.
2. Navigate to the folder containing the MOSAIC scripts.
3. Create the Conda environment using:

```bash
conda env create -f mosaic_environment.yml
```

This will create the environment and install the required dependencies.

## Installing the `.tar.gz` package into your Conda environment

The repository contains a `dist/` folder with the MOSAIC package as a `.tar.gz` source distribution.

### Download the package using Git

```bash
git clone https://github...
```

Navigate to the directory containing the `.tar.gz` source distribution:

```bash
cd mosaic
```

Activate the Conda environment:

```bash
conda activate module_env
```

Install the package:

```bash
pip install module_name.tar.gz
```

You can now import MOSAIC and use its functions as a regular Python package.


## Implementation rationale

The main aim of MOSAIC is to provide a combined approach to performing single-particle analysis for the established protocols used for a wide variety of single-particle studies previously published.  While those studies are using in-house developed software, MOSAIC combines them into a single platform aiming at balancing the accessibility of the underlying functions through interactive applications. Simultaneously, the selected notebook format of MOSAIC maintains transparency about the pipeline, giving researchers easy access to modify and contribute to a single-particle analysis platform functioning in the current Python versions (3.11 and above).

For the localization of passivated particles where size and intensity differ, the module relies on the blob_log function for detection of the local intensity maxima (skimage 0.26.0). Because there are several hyper parameters here, we have decided to use a commonly applicable set of detection parameters for the number of LoG-spaces and the sigmas for the different LoG-spaces. This leaves the final filtering parameter to be the “threshold” which according to the SciKit-image documentation is the intensity of the spot in the given LoG-space, which however is difficult to interpret. Empirically, we have found that the threshold approaching 0 allows for relatively more spots to be detected, largely fitting the exponential distribution of fluorescence image intensities with the majority of pixels being darker. This exponential relationship in the pixel intensity, and therefore detection of local maxima is inverted, by using a simple negative exponential function to convert a more intuitive “sensitivity” in comparison to the LoG-space intensity threshold.

### Mode 2 functionality rationale
In mode 2, the same detection method is used for spot identification and intensity extraction. However, studying particles over time will result in drift, which is why the module incorporates use of the trackpy-module for coarse grain particle identification and linking to obtain a mean displacement value for the entire field-of-view (FOV) which is then in turn offset by applying a buffer around the recorded image stack.

### Mode 3 implementation rationale
For tracking of moving particles such as in live-cell imaging, MOSAIC provides a starting point for hyper parameters passed to trackpy. Notable here is the threshold, that we define as an intensity exceeding the mean intensity by a given factor, which is referred to as “mean multiplier”. This is value is then passed as the threshold value to trackpy, making the thresholding directly reliant on the intensities and signal-to-noise ratio of the video rather than a fixed intensity value. While this is merely a wrapper, MOSAIC includes an interactive preview of pre-selected hyperparameters updating upon change as well as automatic plotting of tracks as an overlay to the image.

### Processing parameters implementation rationale
Ensuring reproducibility in data processing requires accurate tracking of configuration parameters. MOSAIC introduces a dedicated parameter object that automatically captures and serializes its state during execution. Upon completing a dataset treatment run, the parameter object is exported to a JSON file co-located directly with the output files (such as the CSV exports). By keeping configuration records alongside the results, researchers can reliably reproduce experiments and verify parameter settings.
