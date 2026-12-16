import glob
import glob
import json
import os
import threading
import warnings
import multiprocessing
from multiprocessing import Process

import matplotlib
import threading
import warnings
import multiprocessing
from multiprocessing import Process

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
import numpy as np
import pandas as pd
import seaborn as sns
import skimage
import tifffile
import skimage
import tifffile
import trackpy as tp

from scipy import ndimage

from scipy import ndimage
from tqdm import tqdm
from dataclasses import dataclass
from . import oni

@dataclass
class ProcessingParameters:
    """Channel and ROI settings for batch colocalization."""
        
    # setting default values for the parameters
    detection_channels: tuple[int, ...] = (0,)
    intensity_channels: tuple[int, ...] = (1,)
    detection_sensitivity: float = 4.0
    inner_size: int = 21
    outer_size: int = 45
    gap_size: int = 5
    detection_buffer: int = 15
    
    
    # For time-series:
    image_mode: str = None
    flatten_frames: int = 10
    drift_correction: bool = False
    drift_correction_buffer: int = 50
    

    
    # For drift correction and tracking:
    alternating: bool = False
    mean_multiplier: float = 0.5
    separation: int = 11
    object_diameter: int = 11
    search_range: int = 10
    memory: int = 5
    duration_min: int = 5
    appear_min: int = 10
    microns_per_pixel: float = 0.117
    
    
    # For tracking analysis:
    frame_interval: float = 0.1
    nprocesses: int | str = 'auto'
    background_factor: float = 0.8
    
    # plotting
    track_line_width: float = 2.0
    manual_contrast: tuple[float, float] | None = None
    sample_particles: list[int] | None = None  # List of particle indices to sample for plotting

    def __post_init__(self):
        if not self.detection_channels:
            raise ValueError(
                "detection_channels must contain at least one channel index."
            )

        if self.microns_per_pixel <= 0:
            raise ValueError("microns_per_pixel must be positive.")

        if self.frame_interval <= 0:
            raise ValueError("frame_interval must be positive.")

        if self.inner_size <= 0:
            raise ValueError("inner_size must be positive.")

        if self.outer_size <= self.inner_size + self.gap_size:
            raise ValueError(
                "outer_size must be larger than inner_size + gap_size."
            )


@dataclass
class TrackingAnalysisParameters:
    """Parameters for tracking analysis."""
    feature_cutoff: int = 14
    msd_fraction: float = 0.5
    max_alpha_fit_points: int = 15
    tracking_time: float = 0.1
    msd_max_lag: int = 10
    msd_min_points: int = 5
    msd_fit_range: tuple[int, int] = (1, 5)
    diffusion_coefficient_threshold: float = 0.01
    diffusion_coefficient_units: str = 'um^2/s'
    alpha_threshold: float = 0.5
    alpha_units: str = 'dimensionless'
    save_msd_plots: bool = True
    save_feature_plots: bool = True

    

class ThreadRunner(threading.Thread):
    """ This class represents a single instance of a running thread"""
    def __init__(self, name):
        threading.Thread.__init__(self)
        self.name = name
    def run(self):
        print(self.name,'\n')


class ProcessRunner:
    """ This class represents a single instance of a running process """
    def runp(self, pid, numThreads):
        mythreads = []
        for tid in range(numThreads):
            name = "Proc-"+str(pid)+"-Thread-"+str(tid)
            th = ThreadRunner(name)
            mythreads.append(th) 
        for i in mythreads:
            i.start()
        for i in mythreads:
            i.join()


class ParallelExtractor:    
    def runInParallel(self, numProcesses, numThreads):
        myprocs = []
        prunner = ProcessRunner()
        for pid in range(numProcesses):
            pr = Process(target=prunner.runp, args=(pid, numThreads)) 
            myprocs.append(pr) 
            
        for i in myprocs:
            i.start()

        for i in myprocs:
            i.join()
            



n_threads = multiprocessing.cpu_count() or 1
# export to OpenMP / BLAS env vars so MKL/OpenBLAS/NumExpr use the same thread count
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = str(n_threads)


SVI_COLORS = ["#333333", "#AB008B", "#539027", "#012F7B", "#9D790F", "#4F2B8E", "#45656E",
              "#899193", "#E995EB", "#BADE86", "#00A0D7", "#FFC114", "#A48AD3","#82BDC9"]



def run_colocalization(input_folder, output_folder=None, parameters=None):
    if parameters is None:
        parameters = ProcessingParameters()

    # Load and reshape data
    experiment_name = os.path.basename(input_folder)
    
    # If it is split with backslashes, then we can get the experiment name and repeat name from the path
    if "\\" in input_folder:
        experiment_name = input_folder.split("\\")[-2]
        repeat_name = input_folder.split("\\")[-1]
    if "/" in input_folder:
        experiment_name = input_folder.split("/")[-2]
        repeat_name = input_folder.split("/")[-1]

    
    print(f"Processing experiment: {experiment_name}")
    
    try:
        image_stack = oni.read_colocalization(input_folder) # Returns 5D array (P, T, C, Y, X)
        print(f"Loaded image stack with shape: {image_stack.shape}")
        #(4, 1, 2, 3, 684, 428)
    except Exception as e:
        print(f"Error occurred while reading colocalization: {e}")
        return

    # Make the sum of detection channels to get a 3D array for spot identification
    if image_stack.ndim == 4:
        # P, C, Y, X
        detection_channel = np.sum(image_stack[:, parameters.detection_channels], axis=1, dtype=np.uint16)
        if detection_channel.ndim != 3:
            raise ValueError(f"Detection channel has unexpected number of dimensions: {detection_channel.ndim}. Expected 3D array.")
    
    elif image_stack.ndim == 5:
        # P, T, C, Y, X
        # If there is a time-dimension here, it is a mistake
                
        t_concat = []
        for t in range(image_stack.shape[1]):
            t_concat.append(image_stack[:, t, :, :, :])
        image_stack = np.concatenate(t_concat, axis=0)  # Concatenate along the position dimension
        print(f"Concatenated time dimension, new shape: {image_stack.shape}")
        
        # Then, make the sum of the detection channels:
        detection_channel = np.sum(image_stack[:, parameters.detection_channels], axis=1, dtype=np.uint16)
        if detection_channel.ndim != 3:
            raise ValueError(f"Detection channel has unexpected number of dimensions: {detection_channel.ndim}. Expected 3D array.")

    print(f"Detection channel shape: {detection_channel.shape}")

    locs = localize_batch(detection_channel,
                          detection_sensitivity=parameters.detection_sensitivity,
                          buffer=parameters.detection_buffer)
        
    
    print(f"Detected {len(locs)} localizations in the detection channel.")
    # Extract the intensities
    roi_mask, bg_mask = mask_matrix(inner_diameter=parameters.inner_size,
                                outer_diameter=parameters.outer_size,
                                gap_size=parameters.gap_size)
    
    for channel in parameters.intensity_channels:
        locs = append_intensities(image_stack[:, channel], locs, f"ch{channel}", roi_mask, bg_mask)
        
    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
        output_file = os.path.join(output_folder, f"{experiment_name}_{repeat_name}_localizations.csv")
        locs.to_csv(output_file, index=False)
        print(f"Saved localizations to {output_file}")
        
    else:
        output_file = f"{experiment_name}_{repeat_name}_localizations.csv"
        locs.to_csv(output_file, index=False)
        print(f"Saved localizations to {output_file}")
    
    # Also add the parameters to a json file in the output folder
    if output_folder is not None:
        params_file = os.path.join(output_folder, f"{experiment_name}_{repeat_name}_parameters.json")
        with open(params_file, 'w') as f:
            json.dump(parameters.__dict__, f, indent=4)
        print(f"Saved parameters to {params_file}")
    
    else:
        params_file = f"{experiment_name}_{repeat_name}_parameters.json"
        with open(params_file, 'w') as f:
            json.dump(parameters.__dict__, f, indent=4)
        print(f"Saved parameters to {params_file}")



##### FUNCTIONS FOR LOCALIZATION, TRACKING, AND INTENSITY EXTRACTION ###
def blob_threshold(t):
    """Takes a number from 0 to 1 and transforms it into a threshold for blob-log"""
    t = np.clip(t, 0, 10)  # Making sure the value is valid
    t_exp = np.exp2(-t)
    return t_exp



def localize_frame(detection_channel, detection_sensitivity=4.0, buffer=15):
    # Blob_log detection
    blob_t = blob_threshold(detection_sensitivity)

    
    # DO NOT rescale for individual frames, as this will change the relative intensities and thus the blob detection. Instead, rescale the entire stack before localization.
    #weighted_image = skimage.exposure.rescale_intensity(detection_channel, out_range=(0, 256)).astype(np.uint8)

    # kernel filter detection channel to blur out noise
    weighted_image = ndimage.gaussian_filter(detection_channel, sigma=(1, 1), order=0)

    locs = skimage.feature.blob_log(weighted_image,
                                        min_sigma=0.5,
                                        max_sigma=3,
                                        num_sigma=10,# Number of iterations betwee min_sigma and max_sigma
                                        threshold=blob_t,
                                        overlap=0.0,
                                        log_scale=False)
    
    
    if len(locs) == 0:
        warnings.warn("No blobs detected in this frame. Try increasing the detection sensitivity.")
        locs_dict = {"y": np.asarray([np.nan]),
                    "x": np.asarray([np.nan]),
                    "sigma": np.asarray([np.nan]),
                    }
        locs_df = pd.DataFrame(locs_dict)
        
    elif len(np.asarray(locs[:,0])) > 1500:
        n = len(np.asarray(locs[:,0]))
        print(f"Number of blobs detected: {n}")
        warnings.warn("More than 1500 blobs detected in this frame. Try decreasing the detection sensitivity.")
        locs_dict = {"y": np.asarray([np.nan]),
                    "x": np.asarray([np.nan]),
                    "sigma": np.asarray([np.nan]),
                    }
        locs_df = pd.DataFrame(locs_dict)
        
    else:
        locs_dict = {"y": np.asarray(locs[:,0]),
                    "x": np.asarray(locs[:,1]),
                    "sigma": np.asarray(locs[:,2]),
                    }
        locs_df = pd.DataFrame(locs_dict)
        
        # Filter locs that are too close to the edge of the image, as the intensity extraction will fail for these
        locs_df = locs_df[(locs_df['x'] > buffer) & (locs_df['x'] < detection_channel.shape[1] - buffer) &
                           (locs_df['y'] > buffer) & (locs_df['y'] < detection_channel.shape[0] - buffer)]
        
    return locs_df


def localize_batch(detection_channel, detection_sensitivity=4.0, buffer=15):
    """
    Repeats the localization for a stack of images (3D)
    and adds frame nr and particle nr
    """
    # Check that the dtype of the detection channel is uint16, as required by the blob_log function
    if detection_channel.dtype != np.uint16:
        warnings.warn("The detection channel is not of type uint16. This may lead to incorrect localization results. Please rescale the image stack to uint16 before localization.")   
    
    print(f"Localizing on image with shape {detection_channel.shape}")
    
    all_locs = []
    
    # In the case of a single frame
    if detection_channel.ndim == 2:
        locs_df = localize_frame(detection_channel, detection_sensitivity, buffer)
        locs_df["particle"] = np.arange(len(locs_df))
        locs_df["frame"] = 0
        all_locs.append(locs_df)
        
        all_locs_df = pd.concat(all_locs, ignore_index=True)
        return all_locs_df
    
    elif detection_channel.ndim == 3: # For 3d array
        n_frames = detection_channel.shape[0]
        # ADd tqdm progress bar
        for i in tqdm(range(n_frames)):
            locs_df = localize_frame(detection_channel[i], detection_sensitivity, buffer)
            locs_df["particle"] = np.arange(len(locs_df))
            locs_df["frame"] = i
            all_locs.append(locs_df)
        all_locs_df = pd.concat(all_locs, ignore_index=True)
        return all_locs_df
    return all_locs



def mask_matrix(inner_diameter, outer_diameter, gap_size=1):
    """
    Calculates a circular ROI mask
    And a ring mask for the background.

    Parameters:
        inner_diameter: Diameter of the inner ROI
        outer_diameter: Diameter of ROI + background + space
        gap_space: number of pixels for the gap

    Returns:
        roi_mask, bg_mask: Center circle and background ring masks as boolean arrays
    """
    # Handle if the diameter is even (trackpy cant):
    if outer_diameter%2 != 0:
        outer_diameter += 1
        
    inner_size = (inner_diameter//2)**2
    outer_size = (outer_diameter//2)**2
    gap_boundary = ((inner_diameter//2)+gap_size)**2
    array = np.ones((outer_diameter+1, outer_diameter+1))

    a, b = outer_diameter//2, outer_diameter//2
    nx, ny = array.shape
    y, x = np.ogrid[-a:nx-a, -b:ny-b]
    
    inner_mask = x*x + y*y <= inner_size 
    gap_mask = x*x + y*y <= gap_boundary
    outer_mask = x*x + y*y <= outer_size
    outer_mask = np.bitwise_xor(outer_mask, gap_mask)

    if np.sum(outer_mask) == 0:
        warnings.warn("The background is equal to or smaller than the area of the ROI")
    return inner_mask, outer_mask




def contour_maps(image, locs, inner_size, outer_size, gap_size):
    # helper function to plot rois on top of an image
    # and determine the size of ROI and BG
    roi_mask, bg_mask = mask_matrix(inner_size, outer_size, gap_size)
    contour_map_roi = np.zeros(image.shape)
    contour_map_bg = np.zeros(image.shape)
    
    for y, x in zip(locs.y, locs.x):
        x, y = round(x), round(y)
        slice_center_x, slice_center_y = roi_mask.shape
        slice_center_x, slice_center_y = slice_center_x//2, slice_center_y//2
        slice_min_x, slice_min_y = x-slice_center_x, y-slice_center_y
        slice_max_x, slice_max_y = x+slice_center_x+1, y+slice_center_y+1
        
        try:
            contour_map_roi[slice_min_y:slice_max_y, slice_min_x:slice_max_x] = \
            contour_map_roi[slice_min_y:slice_max_y, slice_min_x:slice_max_x] + roi_mask
            contour_map_bg[slice_min_y:slice_max_y, slice_min_x:slice_max_x] = \
            contour_map_bg[slice_min_y:slice_max_y, slice_min_x:slice_max_x] + bg_mask
        except:
            continue
    return contour_map_roi, contour_map_bg
    

def single_contour_map(image, df_row, inner_size, outer_size, gap_size):
    # helper function to plot rois on top of an image
    # and determine the size of ROI and BG
    roi_mask, bg_mask = mask_matrix(inner_size, outer_size, gap_size)

    x, y = round(df_row.x), round(df_row.y)
    slice_center_x, slice_center_y = roi_mask.shape
    slice_center_x, slice_center_y = slice_center_x//2, slice_center_y//2
    slice_min_x, slice_min_y = x-slice_center_x, y-slice_center_y
    slice_max_x, slice_max_y = x+slice_center_x+1, y+slice_center_y+1
    
    try:
        image_slice = image[slice_min_y:slice_max_y, slice_min_x:slice_max_x]

    except:
        image_slice = image[slice_min_y:slice_max_y, slice_min_x:slice_max_x]
        exception = "Localization point too close to the edge of the image for the given ROI size"
        warnings.warn(exception)

    return image_slice, roi_mask, bg_mask
    
    
def append_intensities(image_stack, locs, ch_name, roi_mask, bg_mask):
    """
    This function takes a movie/image_stack
    and a df of locs 
    and will add the intensities for each frame for each x,y loc
    Works both for timeseries and colocalization data
    """
    
    if roi_mask.shape != bg_mask.shape:
        print("BG mask and ROI mask dimensions do not match")
    
    if 'frame' in locs.index.names:
        locs = locs.reset_index(level='frame', drop=True)
        
    locs = locs.sort_values(['frame'], ascending=True, kind="stable").copy()
    
    # temporary lists that will be added to the locs dataframe at the end
    intensities = []
    bg_medians = []
    intensities_corrected = []

    for index, row in locs.iterrows():
        b, a = row['x'], row['y'] #b,a
        frame = int(row['frame'])
        img = image_stack[frame]

        try:   # Then  apply the masks
            x, y = round(b), round(a)
            slice_center_x, slice_center_y = roi_mask.shape
            slice_center_x, slice_center_y = slice_center_x//2, slice_center_y//2
            slice_min_x, slice_min_y = x-slice_center_x, y-slice_center_y
            slice_max_x, slice_max_y = x+slice_center_x+1, y+slice_center_y+1
            
            img_slice = img[slice_min_y:slice_max_y, slice_min_x:slice_max_x]
            extracted_roi = img_slice*roi_mask
            extracted_bg = img_slice*bg_mask # This returns a matrix with zero-values in it!

            intensity = np.sum(extracted_roi)#/np.sum(roi_mask_tmp)
            
            bg_median = np.median(extracted_bg[extracted_bg > 0]) # So we take the median of the non-zero values instead
            intensity_corrected = (np.sum(extracted_roi) / np.sum(roi_mask)) - bg_median

        except:
            intensity = np.nan
            bg_median = np.nan
            intensity_corrected = np.nan
            
        intensities.append(intensity)
        bg_medians.append(bg_median)
        intensities_corrected.append(intensity_corrected)

    locs[f"{ch_name}_int"] = intensities
    locs[f"{ch_name}_bg_median"] = bg_medians
    locs[f"{ch_name}_int_corrected"] = intensities_corrected
    
    # Dropnan to remove the datapoints where the intensity extraction
    # was stopped duue to particle at edge
    locs = locs.dropna()
    # Rename the particle numbers after filtering for nan
    locs['particle'] = locs.groupby('particle').ngroup()
    return locs 


### TIME-SERIES FUNCTIONS ###
## Drift correction
def track_drift(video, mean_multiplier, separation=11, search_range=10, memory=5, duration_min=None, appear_min=None):
    # Coarse grain drift trajectories using TrackPy
    mean = np.mean(video[0])
    full = tp.batch(video, 11, minmass=mean*mean_multiplier, separation=separation, noise_size=3)
    # check for subpixel accuracy
    tp.subpx_bias(full)
    drift_df = tp.link_df(full, search_range, memory=memory)
    drift_df['t_appear'] = drift_df.groupby('particle')['frame'].transform("min")
    drift_df['duration'] = drift_df.groupby('particle')['frame'].transform(lambda x: x.max() - x.min() + 1)
    
    if duration_min is not None:
        drift_df = drift_df[drift_df.duration > duration_min]
        
    if appear_min is not None:
        drift_df = drift_df[drift_df.t_appear < appear_min]
    
    drift_df['particle'] = drift_df['particle'].astype(int)
    return drift_df


def fill_missing_positions(drift_df, n_frames):

    drift_df = drift_df.sort_values(['particle'], ascending=True)
    drift_df = drift_df.sort_values(['frame'], ascending=True, kind='stable')
    result_list = []

    for name, particle_df in tqdm(drift_df.groupby('particle'), desc="Filling missing positions"):
        # print("size before", particle_df.shape)
        # If frame number 0 to n_frames-1 is not in the particle_df, we need to fill in the missing positions
        missing_frames = [i for i in range(n_frames) if i not in particle_df['frame'].values]
        extension_df = pd.DataFrame({"particle": [name for i in missing_frames],
                                    "frame": missing_frames,
                                    })
        #particle_df = particle_df.merge(extension_df, on=['particle', 'frame'], how='outer')
        particle_df = pd.merge(particle_df, extension_df, on=['particle', 'frame'], how='outer')
        particle_df = particle_df.sort_values('frame')
        # print("size after", particle_df.shape)
        particle_df = particle_df.bfill() # Fill missing values with the last known position of the particle
        particle_df = particle_df.ffill() # Fill missing values with the next known position of the particle (in case the first frames are missing)
        # Insert the particle_df back into the drift_df
        result_list.append(particle_df)
    return pd.concat(result_list, ignore_index=True)



def calculate_displacement(df, microns_per_pixel=None, nm_per_pixel=None):        
    result_list = []
    for name, particle_df in df.groupby('particle'):
        particle_df = particle_df.sort_values('frame')
        particle_df['x_step'] = particle_df['x'].diff().fillna(0)
        particle_df['y_step'] = particle_df['y'].diff().fillna(0)
        
        # If scale is set, then convert pixels to microns.
        if microns_per_pixel is not None:
            particle_df['steplength'] = np.sqrt(particle_df['x_step']**2 + particle_df['y_step']**2) * microns_per_pixel
            particle_df['x'] = particle_df['x'] * microns_per_pixel
            particle_df['y'] = particle_df['y'] * microns_per_pixel
            
        elif nm_per_pixel is not None:
            particle_df['steplength'] = np.sqrt(particle_df['x_step']**2 + particle_df['y_step']**2) * nm_per_pixel
            particle_df['x'] = particle_df['x'] * nm_per_pixel
            particle_df['y'] = particle_df['y'] * nm_per_pixel
        
        else:
            particle_df['steplength'] = np.sqrt(particle_df['x_step']**2 + particle_df['y_step']**2)
        
        result_list.append(particle_df)
        
    df = pd.concat(result_list, ignore_index=True)
    return df


def mean_displacement(df):
    mean_drift = df.groupby('frame')[['x_step', 'y_step']].mean()
    # The index should be a column
    mean_drift = mean_drift.reset_index()
    return mean_drift


def offset_drift(video, drift_df, buffer=50):
    displacement_df = mean_displacement(drift_df)
    x_list = np.cumsum(displacement_df['x_step'].values)
    y_list = np.cumsum(displacement_df['y_step'].values)

    n, h, w = video.shape
    tmp = np.zeros((n, h+2*buffer, w+2*buffer))
    n_frames = len(video)
    
    for i in tqdm(range(n_frames)):
        # If there is no information, just fill in the original image in the center of the new image
        if i < displacement_df['frame'].min():
            x_offset = buffer
            y_offset = buffer
           
        else: 
            # Round the number before int conversion
            #print(f"Offsets before rounding: x={y_list[i]}, y={x_list[i]}")
            x_offset = buffer-int(np.round(y_list[i]))
            y_offset = buffer-int(np.round(x_list[i]))

        # Fill in the buffer area
        border = tmp[i]==0
        image = tmp[i]!=0
        mean = np.mean(tmp[i][image], dtype=float)
        std = np.std(tmp[i][image], dtype=float)
        
        c = np.count_nonzero(border)
        fill = np.random.normal(mean, std, int(c))
        tmp[i][border] = fill
        tmp[i] = skimage.filters.gaussian(tmp[i], sigma=1, preserve_range=True)
        # Make sure the data type is int16 again:
        tmp[i] = tmp[i].astype(np.float32)
        # Fill in the image on top of the gauss blurred buffer
        tmp[i][x_offset:h+x_offset, y_offset:w+y_offset] = video[i]
        
    return np.asarray(tmp, dtype=np.float32)



def localize_timeseries(video, parameters):
    
    if video.ndim == 4:
        detection_video = np.sum(video[:, parameters.detection_channels], axis=1, dtype=np.uint16)
    elif video.ndim == 3:
        detection_video = video
    else:
        raise ValueError(f"Expected a 3D or 4D time-series video, got shape {video.shape}")

    detection_frame = np.max(detection_video[:parameters.flatten_frames], axis=0)
    
    if parameters.drift_correction and parameters.drift_correction_buffer > parameters.detection_buffer:
        parameters.detection_buffer = parameters.drift_correction_buffer + parameters.detection_buffer
    
    locs_df = localize_frame(detection_frame, parameters.detection_sensitivity, parameters.detection_buffer)
    locs_df["particle"] = np.arange(len(locs_df))
    locs_df["frame"] = 0
            
    # Extend the dataframe to the number of frames in the video
    repeat_locs  = []
    for i in range(len(video)):
        locs_df = locs_df.copy()
        locs_df['frame'] = i
        repeat_locs.append(locs_df)
    return pd.concat(repeat_locs, ignore_index=True)


def plot_timeseries(video, locs, parameters, output_folder):
    pdf = matplotlib.backends.backend_pdf.PdfPages(f'{output_folder}/intensity_traces.pdf')
    corrected_channels = [col for col in locs.columns if col.startswith('ch') and col.endswith('_corrected')]
    intensity_channels = [col for col in locs.columns if col.startswith('ch') and col.endswith('_int')]
    
     # Get the maximum projection of the video
    image = video[:parameters.flatten_frames, parameters.detection_channels].max(axis=0)[0]
    if parameters.manual_contrast is not None:
        _vmin, _vmax = parameters.manual_contrast
    else:
        _vmin, _vmax = np.percentile(image, [5, 99])
    
    for name, df in locs.groupby('particle'):
        # Sort the dataframe by frame to ensure the time series is in order
        df = df.sort_values(by='frame')
        # Make a figure with 3 subfigures
        fig = plt.figure(layout='constrained', figsize=(10, 4))
        subfigs = fig.subfigures(1, 2, wspace=0.07)
        subfig_left = subfigs[0]
        subfig_right = subfigs[1]
        
        trace_ax = subfig_left.subplots(2, 1)
        for channel in intensity_channels:
            trace_ax[0].plot(df['frame'], df[channel], label=channel)
        trace_ax[0].set_xlabel('Frame')
        trace_ax[0].set_ylabel('Intensity')
        trace_ax[0].legend()
        
        for channel in corrected_channels:
            trace_ax[1].plot(df['frame'], df[channel], label=channel)
        trace_ax[1].set_xlabel('Frame')
        trace_ax[1].set_ylabel('Corrected Intensity')
        trace_ax[1].legend()
        
        right_axes = subfig_right.subplots(1, 1)        
        sample=0 #because it already grouped by particle
        df_row = df.iloc[sample]
        image_slice, contour_map_roi, contour_map_bg = single_contour_map(image, 
                                                                            df_row=df_row, 
                                                                            inner_size=parameters.inner_size, 
                                                                            outer_size=parameters.outer_size, 
                                                                            gap_size=parameters.gap_size)
        
        right_axes.imshow(image_slice, cmap='gray', vmin=_vmin, vmax=_vmax)
        right_axes.axis('off')
        right_axes.set_title(f'Sample particle: {name}, position: ({df_row.x:.1f}, {df_row.y:.1f})')
        right_axes.contour(contour_map_bg, levels=[0.5], colors="#A686F0", linewidths=3, corner_mask=True, zorder=10)
        right_axes.contour(contour_map_roi, levels=[0.5], colors="#CE13AF", linewidths=3, corner_mask=True)

        fig.suptitle(f'Particle {name}', fontsize='xx-large')
        pdf.savefig(fig)
        fig.clf()  # Clear the figure to free memory
        plt.close()
    pdf.close()
   



def read_localizations(results_path):
    
    # If file, just load file:
    if os.path.isfile(results_path):
        print(f"Loading localizations from file: {results_path}")
        return pd.read_csv(results_path)
    
    results_path = os.fspath(results_path)
    localizations = glob.glob(os.path.join(results_path, "**", "localizations.csv"), recursive=True)
    print(f"Found {len(localizations)} time-series localization files in {results_path}.")

    if not localizations:
        return pd.DataFrame()

    dataframes = []
    for loc_file in sorted(localizations):
        dataframe = pd.read_csv(loc_file)
        dataframe["experiment"] = os.path.basename(os.path.dirname(loc_file))
        dataframes.append(dataframe)

    all_localizations = pd.concat(dataframes, ignore_index=True)
            
    try:
        plot_intensities(all_localizations)
    except Exception as e:
        print(f"Error occurred while plotting intensities: {e}")
        return all_localizations
    return all_localizations


def read_timeseries_localizations(results_path):
    results_path = os.fspath(results_path)
    localizations = glob.glob(os.path.join(results_path, "**", "localizations.csv"), recursive=True)
    print(f"Found {len(localizations)} time-series localization files in {results_path}.")

    if not localizations:
        return pd.DataFrame()

    dataframes = []
    for loc_file in sorted(localizations):
        dataframe = pd.read_csv(loc_file)
        dataframe["experiment"] = os.path.basename(os.path.dirname(loc_file))
        dataframes.append(dataframe)

    all_localizations = pd.concat(dataframes, ignore_index=True)
    plot_timeseries_localizations(all_localizations, results_path)
    return all_localizations



def plot_timeseries_localizations(localizations, output_folder=None):
    if localizations.empty:
        print("No time-series localizations available for plotting.")
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    
    intensity_columns = [column for column in localizations.columns if column.endswith("_int_corrected")]
    
    if not intensity_columns:
        return None

    for column in intensity_columns:
        sns.lineplot(x="frame", y=column,
                    data=localizations,
                    ax=ax)
    
    fig.suptitle("Time Series: Mean Intensity Over Time")
    fig.tight_layout()
    
    if output_folder is not None:
        fig.savefig(os.path.join(output_folder, "timeseries_intensity_kde.pdf"), dpi=200)
    plt.show()
    return None


def save_timeseries_roi_preview(video, localizations, parameters, output_folder, frame=0):
    """Save the existing contour-map ROI preview for a corrected video."""
    os.makedirs(output_folder, exist_ok=True)
    from . import app

    output_file = os.path.join(output_folder, "timeseries_rois_contour_map.pdf")
    
    applet = app.plot_parameters(image_stack=video,
                                 parameters=parameters,
                                 save_path=output_file,
                                 )
    return applet



def plot_intensities(path):
    if type(path) is str:
        # read the csv and concatenate them
        localizations = glob.glob(os.path.join(path, "*localizations.csv"))
        print(f"Found {len(localizations)} localization files in {path}.")
        

        for i, loc_file in enumerate(localizations):
            df = pd.read_csv(loc_file)
            experiment_name = os.path.basename(loc_file)
            experiment_name = experiment_name.split("_")[2:5]
            experiment_name = "_".join(experiment_name)  # Extract the experiment name from the filename
            df['experiment'] = experiment_name
            if i == 0:
                all_localizations = df
            else:
                all_localizations = pd.concat([all_localizations, df], ignore_index=True)
            
    elif type(path) is pd.DataFrame:
        all_localizations = path
    
    else:
        raise ValueError("Input must be a string (path) or a pandas DataFrame.")
        
    for exp, localizations in all_localizations.groupby('experiment'):
        # Analyze for outliers:
        # Read out which channels had intensities extracted
        intensity_channels = [col for col in localizations.columns if col.endswith('int_corrected')]
        print(f"Experiment: {exp}, Intensity Channels: {intensity_channels}")
        
        fig, ax = plt.subplots(1, len(intensity_channels), figsize=(len(intensity_channels)*5, 4))
        
        for channel in intensity_channels:
            sns.histplot(data=localizations, x=channel, kde=True, stat="density", bins=100, ax=ax[intensity_channels.index(channel)])
            ax[intensity_channels.index(channel)].set_title(f"{exp} - {channel}")
            ax[intensity_channels.index(channel)].set_xlim(0)
        
        if type(path) is str:
            fig = plt.gcf()
            fig.savefig(os.path.join(path, f"{exp}_intensity_distributions.pdf"))
    return None



def run_timeseries(input_folder, output_folder=None, parameters=None):
    if parameters is None:
        parameters = ProcessingParameters()
        
    try:
        image_stack = oni.read_timeseries(input_folder, alternating=parameters.alternating) # Returns 5D array (P, T, C, Y, X)
        print(f"Loaded image stack with shape: {image_stack.shape}")
    
    except Exception as e:
        print(f"Error occurred while reading timeseries: {e}")
        return
    
    # Determine the shape of the image stack and extract the video(s)
    c = None
    p = None
    if image_stack.ndim == 3: # T, Y, X
        video = image_stack
        t, y, x = video.shape
    elif image_stack.ndim == 4: # T, C, Y, X
        video = image_stack
        t, c, y, x = video.shape
    elif image_stack.ndim == 5: # P, T, C, Y, X
        p, t, c, y, x = image_stack.shape

    # The output folder should be the same as the input folder, unless specified otherwise
    # Edge case where input folder is a file:
    if os.path.isfile(input_folder):
        input_path = os.path.abspath(os.path.dirname(input_folder))
        
    elif os.path.isdir(input_folder):
        input_path = os.path.abspath(input_folder)
    else:
        raise ValueError(f"Input path {input_folder} is neither a file nor a directory.")
    
    print("Input path:", input_path)

    if output_folder is None:
        output_folder = os.path.join(input_path, "MOSAIC_output") # This needs to be one level deeper
        print("Output folder:", output_folder)
    else:
        output_folder = os.path.abspath(os.fspath(output_folder))
    
    if os.path.exists(output_folder):
        print(f"Output folder {output_folder} already exists. Contents may be overwritten.")
    os.makedirs(output_folder, exist_ok=True)

    experiment_name = os.path.basename(input_path)
    print(f"Processing experiment: {experiment_name}")        
    if p is not None:
        for i in range(p):
            print(f"Processing video {i+1}/{p}")
            # Check that the output folder exists:
            os.makedirs(os.path.join(output_folder, f"n{i}"), exist_ok=True)
            video_i = image_stack[i]
            locs = timeseries_processing(
                parameters,
                video_i,
                os.path.join(output_folder, f"n{i}"),
            )
        return None
    else:
        locs = timeseries_processing(parameters, video, output_folder)
    return locs


def timeseries_processing(parameters, video, output_folder=None):
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    # Check that the output folder exists
    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)

    # SEt up first values of shape
    c = None
    p = None
    if video.ndim == 3: # T, Y, X
        t, y, x = video.shape
    elif video.ndim == 4: # T, C, Y, X
        t, c, y, x = video.shape
    
        # Start by considering if drift correction is needed
    if parameters.drift_correction:
        print("Drift correction enabled. Tracking drift...")
        # Make the drift_video
        # which is the sum of the detection channels, to be used for drift tracking
        if video.ndim == 4:
            # t, C, Y, X
            drift_video = np.sum(video[:, parameters.detection_channels], axis=1, dtype=np.uint16)
        else:
            drift_video = video  # If already 3D, use as is
        #
        drift_df = track_drift(drift_video,
                                mean_multiplier=parameters.mean_multiplier,
                                separation=parameters.separation,
                                search_range=parameters.search_range,
                                memory=parameters.memory,
                                duration_min=parameters.duration_min,
                                appear_min=parameters.appear_min,
                            )

        drift_df = fill_missing_positions(drift_df, n_frames=video.shape[0])
        drift_df = calculate_displacement(drift_df, microns_per_pixel=parameters.microns_per_pixel)
        
        # Make the drift corrected video(s)
        if c is not None:
            corrected_video =  []
            
            for channel in range(c):
                offset_video = offset_drift(video[:, channel], drift_df, buffer=parameters.drift_correction_buffer)
                corrected_video.append(offset_video)
                
            corrected_video = np.stack(corrected_video, axis=1).astype(np.int16)
            print(corrected_video.shape)
            video = corrected_video
            if output_folder is not None:
                tifffile.imwrite(
                    os.path.join(output_folder, "drift_corrected_video.ome.tif"),
                    video.astype(np.uint16),
                    ome=True,
                    metadata={"axes": "TCYX"},
                )

        else:
            offset_video = offset_drift(video, drift_df, buffer=parameters.drift_correction_buffer)
            video = offset_video
            if output_folder is not None:
                tifffile.imwrite(
                    os.path.join(output_folder, "drift_corrected_video.ome.tif"),
                    video.astype(np.uint16),
                    ome=True,
                    metadata={"axes": "TYX"},
                )
            
        # save the drift_df to a csv file in the output folder
        if output_folder is not None:
            os.makedirs(output_folder, exist_ok=True)
            drift_file = os.path.join(output_folder, "drift_trajectories.csv")
            drift_df.to_csv(drift_file, index=False)

    # The video is still the main one
    # Time-series should also use blob log for detection like coloc
    
    print("Localizing particles in time-series...")
    locs = localize_timeseries(video, parameters)
    
    print("appending intensities...")
    # Append the intensities from the parameters.intensity_channels
    if parameters.intensity_channels:
        roi_mask, bg_mask = mask_matrix(
            inner_diameter=parameters.inner_size,
            outer_diameter=parameters.outer_size,
            gap_size=parameters.gap_size,
        )
        for channel in parameters.intensity_channels:
            locs = append_intensities(video[:, channel], locs, f"ch{channel}", roi_mask, bg_mask)
    
    
    if output_folder is not None:
        save_timeseries_roi_preview(video, locs, parameters, output_folder)
   
    print("Generating traceplots...")
    # Code in the making
    plot_timeseries(video, locs, parameters, output_folder)
    locs.to_csv(os.path.join(output_folder, "localizations.csv"), index=False)
    print(f"Saved localizations to {os.path.join(output_folder, 'localizations.csv')}")
    return None


### MODE 3 TRACKING ###
def step_tracker(df, parameters):
    """Convert coordinates to µm and calculate gap-aware displacements.
    
    Parameters
    ----------
        df : pandas.DataFrame
        DataFrame containing 'particle', 'frame', 'x', and 'y' columns.
        parameters : argparse.Namespace
        Namespace containing the parameters for the tracking.
    """
    
    microns_per_pixel = getattr(parameters, "microns_per_pixel", 1.0)
    frame_interval = getattr(
        parameters,
        "frame_interval",
        getattr(parameters, "tracking_time", 0.1),
    )
    if microns_per_pixel is None:
        microns_per_pixel = 1.0
    if frame_interval is None:
        frame_interval = 0.1
    
    # Check for the shape of the input DFs
    required_columns = {"particle", "frame", "x", "y"}
    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if microns_per_pixel <= 0:
        raise ValueError("microns_per_pixel must be positive.")
    if frame_interval <= 0:
        raise ValueError("frame_interval must be positive.")

    result = df.copy().sort_values(
        ["particle", "frame"]
    ).reset_index(drop=True)

    # Make a copy of the x,y in pixel-space
    result["x_px"] = result["x"].copy()
    result["y_px"] = result["y"].copy()
    
    # Scale the values into micron space
    result["x"] = result["x"].astype(float) * microns_per_pixel
    result["y"] = result["y"].astype(float) * microns_per_pixel

    # Calculate gap-aware displacements
    grouped = result.groupby("particle", sort=False)
    result["frame_gap"] = grouped["frame"].diff()
    result["step_dt"] = result["frame_gap"] * frame_interval
    result["x_step"] = grouped["x"].diff()
    result["y_step"] = grouped["y"].diff()
    result["steplength"] = np.hypot(
        result["x_step"],
        result["y_step"],
    )

    return result




### This is the main tracking function, needs polishing
def track_video(video, parameters):
    video = np.asarray(video)

    if video.ndim != 3:
        raise ValueError(
            f"Expected video with shape (frames, height, width), "
            f"got {video.shape}"
        )

    if video.shape[0] == 0:
        return None, None

    # The original code used frame 400 to estimate image brightness.
    # Fall back to the final frame for shorter videos.
    reference_frame = min(400, video.shape[0] - 1)

    mean_intensity = float(np.mean(video[reference_frame]))
    min_mass = mean_intensity * parameters.mean_multiplier

    # Detect particles in every frame.
    detected = tp.batch(video, parameters.object_diameter, minmass=min_mass,
                        separation=parameters.separation,
                        processes="auto"
                        )

    if detected.empty:
        warnings.warn("No particles detected. Check the mean_multiplier and separation parameters.")
        return None, None

    # Link detections into trajectories.
    trajectories = tp.link_df(detected, search_range=parameters.search_range, memory=parameters.memory)

    if trajectories.empty:
        warnings.warn("No trajectories found. Check the search_range and memory parameters.")
        return None, None
    
    # Remove trajectories shorter than the requested duration.
    trajectories = tp.filter_stubs(trajectories, threshold=parameters.duration_min)
    if trajectories.empty:
        return None, None

    # Sort before optional drift correction and displacement calculation.
    trajectories = trajectories.rename_axis(None).sort_values(["particle", "frame"]).reset_index(drop=True)
    if parameters.drift_correction:
        drift = tp.compute_drift(trajectories)
        trajectories = tp.subtract_drift(trajectories.copy(), drift)

    return trajectories


def run_tracking(path, parameters, output_location=None):
    """Track particles in a TIFF and optionally save trajectories."""

    
    with tqdm(total=7, desc="Tracking", unit="stage") as progress:
        progress.set_postfix_str("Reading TIFF")
        image_stack = oni.read_tracking(path, alternating=parameters.alternating)
        if image_stack is None:
            raise ValueError(f"Could not read tracking image stack from {path}.")
        progress.update(1)

        progress.set_postfix_str("Preparing image channels")
        image_stack = np.asarray(image_stack)
        if image_stack.ndim == 3:
            image_stack = image_stack[:, np.newaxis, :, :]
        if image_stack.ndim != 4:
            raise ValueError(
                "Expected tracking data with shape "
                "(frames, channels, height, width), "
                f"got {image_stack.shape}"
            )

        channel_count = image_stack.shape[1]
        
        print(f"Image stack shape: {image_stack.shape} (frames, channels, height, width)")
        detection_video = np.sum(image_stack[:, list(parameters.detection_channels)], axis=1, dtype=np.uint16)
        print(f"Detection video shape: {detection_video.shape} (frames, height, width)")
        progress.update(1)

        progress.set_postfix_str("Detecting and linking particles")
        trajectories = track_video(detection_video, parameters)
        if trajectories is None or trajectories.empty:
            progress.update(1)
            warnings.warn("No usable trajectories were found.")
            return None
        progress.update(1)
        
        print(f"Detected {trajectories['particle'].nunique()} unique particles across {trajectories['frame'].nunique()} frames.")

        progress.set_postfix_str("Extracting intensities")
        roi_mask, bg_mask = mask_matrix(parameters.inner_size, parameters.outer_size, parameters.gap_size)

        for channel in tqdm(parameters.intensity_channels, desc="Intensity channels", unit="channel", leave=False):
            channel_tracks = trajectories.copy()
            trajectories = append_intensities(
                image_stack[:, channel],
                channel_tracks,
                f"ch_{channel}",
                roi_mask,
                bg_mask,
            )
        progress.update(1)

        progress.set_postfix_str("Saving trajectory results")
        trajectories = trajectories.sort_values(["particle", "frame"]).reset_index(drop=True)

        if output_location is None:
            output_location = os.path.join(os.path.dirname(os.path.abspath(path)), "MOSAIC_output",)
            
        os.makedirs(output_location, exist_ok=True)
        output_file = os.path.join(output_location, "trajectories.csv")
        trajectories.to_csv(output_file, index=False)
        with open(os.path.join(output_location, "parameters.json"), "w") as file:
            json.dump(parameters.__dict__, file, indent=4)
        progress.update(1)
        progress.set_postfix_str("Saving trajectory overlay")
        
        # plot function
        overlay_figure = plot_track_overlay(detection_video[0], trajectories, parameters)
        overlay_file = os.path.join(output_location, "trajectories_overlay.pdf")
        overlay_figure.savefig(overlay_file, format="pdf")
        
        progress.update(1)

        progress.set_postfix_str("Saving tracking parameter plot")
        from . import app

        tracking_parameters_file = os.path.join(
            output_location,
            "tracking_parameters.pdf",
        )
        app.plot_tracking_parameters(
            image_stack=image_stack,
            parameters=parameters,
            save_path=tracking_parameters_file,
        )
        progress.update(1)

    return trajectories


def make_track_collection(trajectories, parameters):
    """Build a colored line collection from particle trajectories.

    The trajectory coordinates are stored in pixels for plotting. Each
    trajectory is colored according to its duration in frames.
    """
    # If no x_px or y_px columns exist, create them from x and y
    if "x_px" not in trajectories.columns:
        trajectories["x_px"] = trajectories["x"].copy()
    
    if "y_px" not in trajectories.columns:
        trajectories["y_px"] = trajectories["y"].copy()

    segments = []
    durations = []
    for particle, trajectory in trajectories.groupby("particle", sort=False):
        trajectory = trajectory.sort_values("frame")
        if len(trajectory) < 2:
            continue
        segments.append(trajectory[["x_px", "y_px"]].to_numpy())
        if "duration" in trajectory:
            durations.append(float(trajectory["duration"].iloc[0]))
        else:
            durations.append(float(trajectory["frame"].nunique()))

    collection = LineCollection(
        segments,
        alpha=0.85,
        cmap="viridis",
    )

    if durations:
        duration_values = np.asarray(durations, dtype=float)
        collection.set_array(duration_values)
        color_min = duration_values.min()
        color_max = duration_values.max()
        collection.set_clim(
            color_min,
            color_max if color_min != color_max else color_min + 1,
        )

    return collection


def plot_track_overlay(image, trajectories, parameters):
    """Plot particle trajectories over ``image`` and return the figure."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("image must be a two-dimensional array.")

    manual_contrast = getattr(parameters, "manual_contrast", None)
    if manual_contrast is None:
        vmin, vmax = np.percentile(image, [5, 99])
    else:
        if len(manual_contrast) != 2:
            raise ValueError(
                "parameters.manual_contrast must contain (vmin, vmax)."
            )
        vmin, vmax = manual_contrast

    figure, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image, cmap="gray", origin="upper", vmin=vmin, vmax=vmax)
    line_collection = make_track_collection(trajectories, parameters)
    ax.add_collection(line_collection)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.set_title("Particle tracks")
    colorbar = figure.colorbar(line_collection, ax=ax, pad=0.02)
    colorbar.set_label("Track duration (frames)")
    figure.tight_layout()
    return figure



def FA_diffusion_coefficient(r, delta_t=0.1):
    """Estimate the 2D diffusion coefficient from step lengths.

    Parameters
    ----------
    r : array-like
        Frame-to-frame particle displacements in micrometers.
    delta_t : float or array-like, optional
        Time associated with each displacement in seconds (temporal resolution). A scalar assumes
        equal spacing; an array allows gaps in a Trackpy trajectory to be
        handled correctly.

    Returns
    -------
    float
        Maximum-likelihood estimate of D in µm²/s, or NaN if unavailable.
    """
    r = np.asarray(r, dtype=float)
    dt = np.asarray(delta_t, dtype=float)

    if dt.ndim == 0:
        dt = np.full(r.shape, float(dt), dtype=float)
    else:
        dt = np.broadcast_to(dt, r.shape).astype(float, copy=False)

    valid = np.isfinite(r) & np.isfinite(dt) & (r >= 0) & (dt > 0)
    r = r[valid]
    dt = dt[valid]

    if r.size < 2:
        return np.nan

    # For independent 2D Brownian radial displacements with potentially
    # different time intervals dt_i, the MLE has this closed form:
    #     D_hat = mean(r_i**2 / dt_i) / 4
    diffusion = float(np.mean((r**2) / dt) / 4.0)
    if not np.isfinite(diffusion) or diffusion <= 0:
        return np.nan

    return diffusion


def square_distance(x0, x1, y0, y1):
    """Return the squared Euclidean distance between two 2D points."""
    return (x1 - x0) ** 2 + (y1 - y0) ** 2


def FA_fractal_dimension(x, y, max_square_distance):
    """Calculate the fractal dimension of a 2D particle trajectory."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("x and y must have the same length.")

    if x.size < 2:
        return np.nan

    if not np.isfinite(max_square_distance) or max_square_distance <= 0:
        return np.nan

    # Distance between consecutive trajectory positions.
    dx = np.diff(x)
    dy = np.diff(y)
    total_length = np.sum(np.hypot(dx, dy))

    if total_length <= 0 or not np.isfinite(total_length):
        return np.nan

    n_points = x.size
    max_distance = np.sqrt(max_square_distance)
    denominator = (np.log(n_points) + np.log(max_distance / total_length))

    if np.isclose(denominator, 0.0):
        return np.nan

    return np.log(n_points) / denominator


def FA_efficiency(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("x and y must have the same length.")

    if x.size < 2:
        return np.nan

    end_to_end_sq = ((x[-1] - x[0]) ** 2 + (y[-1] - y[0]) ** 2)
    dx = np.diff(x)
    dy = np.diff(y)

    total_step_sq = np.sum(dx**2 + dy**2)
    denominator = ((x.size - 1)* total_step_sq)

    if denominator <= 0:
        return np.nan

    return end_to_end_sq / denominator


def get_max_square_distance(x, y):
    """Return the maximum squared distance between trajectory points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("x and y must have the same length.")

    if x.size < 2:
        return 0.0

    # Remove points containing NaN or inf.
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if x.size < 2:
        return 0.0

    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    distance_sq = dx**2 + dy**2
    return float(np.max(distance_sq))


def saxton_trappedness(x, max_square_distance, D, t):
    """Calculate trappedness from Saxton Eq. 16.
    Parameters
    ----------
    x : array-like
    Trajectory coordinates. Only the number of positions is used.
    max_square_distance : float
    Maximum squared distance between any two trajectory points, in µm².
    D : float
    Diffusion coefficient in µm²/s.
    t : float
    Total trajectory observation time in seconds.
    Returns
    -------
    float
    Trappedness = 1 - Saxton confinement probability.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return np.nan
    
    if not np.isfinite(max_square_distance) or max_square_distance <= 0:
        return np.nan
    if not np.isfinite(D) or D <= 0:
        return np.nan
    if not np.isfinite(t) or t <= 0:
        return np.nan
    
    # Saxton radius: half the maximum distance
    R = np.sqrt(max_square_distance) / 2.0
    # Dimensionless Saxton parameter
    z = D * (t / R**2)
    # Saxton Eq. 16 is given for Dt/R² > 0.1
    if z <= 0.1:
        return np.nan
    # Saxton probability: Psi = 10^(0.2048 - 2.5117 Dt/R²)
    # Trappedness is defined here as 1 - Psi
    return 1.0 - 10**(0.2048 - 2.5117 * z)


def FA_calculate_msd(frames, x, y, fraction=0.5):
    """Calculate MSD using actual frame lags.

    Parameters
    ----------
    frames : array-like
        Actual frame numbers from the tracked trajectory.
    x, y : array-like
        Particle coordinates in micrometers.
    fraction : float
        Maximum fraction of the trajectory duration used for MSD.

    Returns
    -------
    lag_frames : np.ndarray
        Frame lags for which MSD was calculated.
    msd : np.ndarray
        Mean squared displacement in µm².
    """
    frames = np.asarray(frames, dtype=int)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if not (len(frames) == len(x) == len(y)):
        raise ValueError(
            "frames, x, and y must have the same length."
        )

    if len(frames) < 2:
        return np.array([]), np.array([])

    if not 0 < fraction <= 1:
        raise ValueError("fraction must be between 0 and 1.")

    # Make sure observations are chronological.
    order = np.argsort(frames)
    frames = frames[order]
    x = x[order]
    y = y[order]

    total_frame_span = frames[-1] - frames[0]

    if total_frame_span < 1:
        return np.array([]), np.array([])

    max_lag = max(1, int(np.floor(total_frame_span * fraction)))
    lag_frames = []
    msd_values = []

    for lag in range(1, max_lag + 1):

        # Find all pairs whose ACTUAL frame difference is exactly `lag`.
        target_frames = frames + lag
        indices = np.searchsorted(frames, target_frames)
        valid = indices < len(frames)
        source_indices = np.nonzero(valid)[0]
        target_indices = indices[valid]

        # searchsorted may point to the next available frame rather
        # than an exact match, so verify the frame number.
        exact_match = frames[target_indices] == target_frames[source_indices]
        source_indices = source_indices[exact_match]
        target_indices = target_indices[exact_match]

        if source_indices.size == 0:
            continue

        dx = x[target_indices] - x[source_indices]
        dy = y[target_indices] - y[source_indices]

        squared_displacement = dx**2 + dy**2

        lag_frames.append(lag)
        msd_values.append(np.mean(squared_displacement))

    return (np.asarray(lag_frames, dtype=int), np.asarray(msd_values, dtype=float))


def return_coordinates_zeroed(df):
    """Return trajectory coordinates relative to the starting position.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing 'x' and 'y' columns.

    Returns
    -------
    x_zeroed : np.ndarray
        X coordinates relative to the first position.
    y_zeroed : np.ndarray
        Y coordinates relative to the first position.
    distance_from_start : np.ndarray
        Euclidean distance from the starting position.
    """
    if df.empty:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    x_zeroed = x - x[0]
    y_zeroed = y - y[0]

    distance_from_start = np.hypot(x_zeroed, y_zeroed)

    return x_zeroed, y_zeroed, distance_from_start


def FA_fit_function(t, msd):
    """Fit MSD(t) = b * t**alpha in log-log space.

    Both alpha and b are estimated from the data. This avoids fixing the
    amplitude from the first MSD point, which can bias alpha.

    Returns
    -------
    list
        [alpha, b], or [NaN, NaN] when a fit cannot be performed.
    """
    t = np.asarray(t, dtype=float)
    msd = np.asarray(msd, dtype=float)

    if t.size != msd.size:
        raise ValueError("t and msd must have the same length.")

    valid = np.isfinite(t) & np.isfinite(msd) & (t > 0) & (msd > 0)
    t = t[valid]
    msd = msd[valid]

    if t.size < 2:
        return [np.nan, np.nan]

    log_t = np.log(t)
    log_msd = np.log(msd)

    try:
        alpha, log_b = np.polyfit(log_t, log_msd, 1)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return [np.nan, np.nan]

    b = np.exp(log_b)

    if not np.isfinite(alpha) or not np.isfinite(b) or b <= 0:
        return [np.nan, np.nan]

    return [float(alpha), float(b)]


def feature_analysis(trajectories, parameters, output_location=None):
    """Calculate trajectory features and plot their distributions.

    Parameters
    ----------
    trajectories : pandas.DataFrame
        Trajectories returned by :func:`run_tracking`.
    parameters : TrackingAnalysisParameters
        Feature-analysis settings.
    output_location : path-like, optional
        If provided, save ``MSD.csv``, ``features.csv`` and
        ``feature_histograms.pdf`` in this directory.

    Returns
    -------
    msd : pandas.DataFrame
        Long-form MSD values for each particle and lag.
    features : pandas.DataFrame
        One row of calculated features per qualifying particle.
    plot : matplotlib.figure.Figure
        Figure containing feature histograms.
    """
    trajectories = trajectories.copy()
    required_columns = {"particle", "frame", "x", "y"}
    missing_columns = required_columns.difference(trajectories.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    coordinates_are_microns = {"x_px", "y_px"} <= set(trajectories.columns)
    if not coordinates_are_microns:
        warnings.warn(
            "feature_analysis is converting x/y from pixels to micrometers.",
            UserWarning,
            stacklevel=2,
        )
        trajectories = step_tracker(trajectories, parameters)
    
    else:
        trajectories = trajectories.sort_values(["particle", "frame"]).reset_index(drop=True)
        grouped = trajectories.groupby("particle", sort=False)
        
        if not {"steplength", "step_dt"} <= set(trajectories.columns):
            trajectories["frame_gap"] = grouped["frame"].diff()
            trajectories["step_dt"] = (trajectories["frame_gap"] * parameters.tracking_time)
            trajectories["x_step"] = grouped["x"].diff()
            trajectories["y_step"] = grouped["y"].diff()
            trajectories["steplength"] = np.hypot(trajectories["x_step"], trajectories["y_step"])

    trajectories["particle"] = trajectories["particle"].astype(int)
    
    if "duration" not in trajectories.columns:
        trajectories["duration"] = trajectories.groupby("particle")["particle"].transform("size")

    feature_tracks = trajectories[trajectories["duration"] > parameters.feature_cutoff]
    if feature_tracks.empty:
        raise ValueError(
            "No trajectories exceed feature_cutoff "
            f"({parameters.feature_cutoff})."
        )

    intensity_columns = [
        column
        for column in trajectories.columns
        if column.endswith("_int_corrected")
    ]
    
    # Pre-processing of data has been done, now features are calculated
    feature_rows = []
    msd_rows = []

    for particle, particle_df in feature_tracks.groupby("particle", sort=False):
        particle_df = particle_df.sort_values("frame")
        frames = particle_df["frame"].to_numpy(dtype=int)
        x = particle_df["x"].to_numpy(dtype=float)
        y = particle_df["y"].to_numpy(dtype=float)
        max_square_distance = get_max_square_distance(x, y)

        lag_frames, msd = FA_calculate_msd(
            frames, x, y, fraction=parameters.msd_fraction
        )
        lag_times = lag_frames * parameters.tracking_time
        for lag_frame, lag_time, msd_value in zip(lag_frames, lag_times, msd):
            msd_rows.append(
                {
                    "particle": particle,
                    "lag_frame": int(lag_frame),
                    "time": float(lag_time),
                    "msd": float(msd_value),
                }
            )

        alpha = np.nan
        if msd.size >= 2:
            n_fit = min(parameters.max_alpha_fit_points, msd.size)
            alpha = FA_fit_function(lag_times[:n_fit], msd[:n_fit])[0]

        # extract data as numpy floats for calculations
        step_lengths = particle_df["steplength"].to_numpy(dtype=float)
        step_dt = particle_df["step_dt"].to_numpy(dtype=float)
        valid_steps = (
            np.isfinite(step_lengths)
            & np.isfinite(step_dt)
            & (step_dt > 0)
        )
        
        # Calculate the single-particle diffusion coefficient
        single_d = np.nan
        if np.count_nonzero(valid_steps) >= 2:
            single_d = FA_diffusion_coefficient(
                step_lengths[valid_steps], delta_t=step_dt[valid_steps]
            )

        trajectory_efficiency = FA_efficiency(x, y)
        fractal_dimension = FA_fractal_dimension(x, y, max_square_distance)
        
        trappedness = saxton_trappedness(
            x,
            max_square_distance,
            single_d,
            (frames[-1] - frames[0]) * parameters.tracking_time,
        )
        
    
        feature_rows.append(
            {
                "alpha": alpha,
                "SingleD": single_d,
                "track_duration_frames": int(particle_df["duration"].iloc[0]),
                "maxDisplacement_um": np.sqrt(max_square_distance),
                "efficiency": trajectory_efficiency,
                "trappedness": trappedness,
                "fractalDimension": fractal_dimension,
                "appear_frame": int(frames[0]),
                **{
                    f"mean_{column}": pd.to_numeric(particle_df[column], errors="coerce").mean()
                    for column in intensity_columns
                },
                "particle": particle,
                "cutOff": parameters.feature_cutoff,
            }
        )

    # After collecting the feature values for all particles,
    # connect them into dataframes
    msd_df = pd.DataFrame(msd_rows, columns=["particle", "lag_frame", "time", "msd"])
    
    
    feature_columns = [
        "alpha",
        "SingleD",
        "track_duration_frames",
        "maxDisplacement_um",
        "efficiency",
        "trappedness",
        "fractalDimension",
        "appear_frame",
        *[f"mean_{column}" for column in intensity_columns],
        "particle",
        "cutOff",
    ]
    features = pd.DataFrame(feature_rows, columns=feature_columns)
    
    # Automatically plot all the features provided
    figure = plot_track_features(features, parameters)

    if output_location is not None:
        os.makedirs(output_location, exist_ok=True)
        msd_df.to_csv(os.path.join(output_location, "MSD.csv"), index=False)
        features.to_csv(os.path.join(output_location, "features.csv"), index=False)
        figure.savefig(
            os.path.join(output_location, "feature_histograms.pdf"),
            bbox_inches="tight",
        )

    print(
        f"Finished feature analysis: "
        f"{trajectories['particle'].nunique()} tracks, "
        f"{len(features)} feature tracks"
    )
    return msd_df, features, figure


def plot_track_features(features_df, parameters=None):
    """Return a figure containing histograms of the calculated features."""
    intensity_columns = [column for column in features_df.columns if column.startswith("mean_")]
    available_columns = [
        "alpha",
        "SingleD",
        "track_duration_frames",
        "maxDisplacement_um",
        "efficiency",
        "trappedness",
        "fractalDimension",
        "appear_frame",
        *intensity_columns,
    ]
    
    available_columns = [column for column in available_columns if column in features_df]
    
    
    units = {
        "alpha": getattr(parameters, "alpha_units", "dimensionless"),
        "SingleD": getattr(parameters, "diffusion_coefficient_units", "um^2/s"),
        "track_duration_frames": "frames",
        "maxDisplacement_um": "um",
        "trappedness": "dimensionless",
        "fractalDimension": "dimensionless",
        "appear_frame": "frame",
    }
    
    n_columns = max(1, len(available_columns))
    n_rows = int(np.ceil(n_columns / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows), squeeze=False)

    for axis, column in zip(axes.flat, available_columns):
        values = pd.to_numeric(features_df[column], errors="coerce").dropna()
        if not values.empty:
            axis.hist(values, bins=30, edgecolor="black")
        title = {
            "SingleD": "Single-track diffusion coefficient",
            "track_duration_frames": "Track duration",
            "maxDisplacement_um": "Maximum displacement",
            "trappedness": "Saxton trappedness",
            "fractalDimension": "Fractal dimension",
            "appear_frame": "Appearance frame",
        }.get(column, column)
        axis.set_title(title)
        axis.set_xlabel(f"{column} ({units[column]})" if column in units else column)
        axis.set_ylabel("Count")

    for axis in axes.flat[len(available_columns):]:
        axis.set_visible(False)

    fig.tight_layout()
    return fig



def read_tracking_results(path, parameters=None):
    """Read tracking results from a CSV file and return a DataFrame."""
    if not os.path.isfile(path):
        # TRy to search for csv
        files = glob.glob(os.path.join(path, "*trajectories.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {path}.")
        path = files[0]

    trajectories = pd.read_csv(path)

    required_columns = {"particle", "frame", "x", "y"}
    missing_columns = required_columns.difference(trajectories.columns)
    if missing_columns:
        raise ValueError(
            "Missing required columns in tracking results: "
            + ", ".join(sorted(missing_columns))
        )

    if parameters is not None:
        trajectories = step_tracker(trajectories, parameters)

    return trajectories