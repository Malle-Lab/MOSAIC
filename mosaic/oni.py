# In this file, the functions for handling ONI files specifically are implemented
# For other microscope systems, these functions can be adapted or new ones can be created

import collections
import glob
import json
import os
import re
import numpy as np
import tifffile
from skimage import io


def order_files(paths):
    """
    parameters:
        paths: list of str, paths to the tiff files
    returns:
        list of lists: [pos[time], pos[time], ...]
    """
    position_grouped = collections.defaultdict(list)
    # Regex patterns
    time = re.compile(r'_t(\d+)_')
    position = re.compile(r'posXY(\d+)_')
    # Get positions
    for filename in paths:
        pos = position.search(filename).group(1)
        position_grouped[pos].append(filename)

    # Sort according to time
    time_sorted = {pos: sorted(paths, key=lambda x: int(time.search(x).group(1))) for pos, paths in position_grouped.items()}
    result_list = [time_sorted[pos] for pos in sorted(position_grouped.keys(), key=int)]
    return result_list


def compile_metadata(path):
    tiff_files = glob.glob(os.path.join(path, '**', '*.tif'), recursive=True)
    position_time_ordered = order_files(tiff_files) # list of lists
    # Based on the list of files, 
    # we start by looking at the metadata and creating a big
    # collection of the metadata for each position and time point
    compiled_meta_data = dict()
    for pos in position_time_ordered:
        for file in pos:
            
            meta_data = json.loads(tifffile.tiffcomment(file))
            for key, value in meta_data.items():
                if key not in compiled_meta_data:
                    compiled_meta_data[key] = []
                
                # If the value is matching what is placed in the compiled metadata, 
                # we can skip it, otherwise we add it to the list of values for that key
                if value == compiled_meta_data[key][-1] if compiled_meta_data[key] else None:
                    continue
                else:
                    compiled_meta_data[key].append(value)    
    return compiled_meta_data


def read_colocalization(path):
    
    """
    This function is specific for reading ONI files 
    based on the ONI file name structure and image-formats
    ---
    parameters:
        path: str, path to the folder containing the tiff files, 
            can contain subfolders
    returns:
        image_stack: np.array, shape (p, t, c, y, x)
    """
    # helper function to load multiposition data
    # If the path does not go to a folder, ad "\\" to the end of the path
    if not os.path.isdir(path):
        path = os.path.join(path, "\\")   
    # glob for all tiff files in the folder and subfolders
    tiff_files = glob.glob(os.path.join(path, '**', '*.tif'), recursive=True)
    # order them by position and time using order_files
    position_time_ordered = order_files(tiff_files) # list of lists
    image_stack = []
    for pos in position_time_ordered:
        pos_stack = []
        for file in pos:
            img = tifffile.imread(file)
            # If the image has several frames, split before adding to stack to avoid the crop afterwards

            if len(img.shape) == 2: 
                # Single frame    
                # Check for wide format, if so, split into two channels
                width = img.shape[1]
                height = img.shape[0]

                if width > height:
                    left = img[:, :width//2]
                    right = img[:, width//2:]
                    img = np.array([left, right]) 
                    # Image is now shape c, y, x
            
                pos_stack.append(img)
                # Pos is a list of [(c, y, x),...]
            
            elif len(img.shape) == 3:

                frame, height, width = img.shape

                if frame > 10:
                    print("Warning: Image has more than 10 frames, this may be a time series, check the data")

                # Multi frame, we need to split the frames into channels
                # Check for wide format, if so, split into two channels
                if width > height:
                    channels = []
                    for ch in range(frame):
                        left = img[ch, :, :width//2]
                        right = img[ch, :, width//2:]
                        channels.append(left)
                        channels.append(right)
                    img = np.array(channels) # shape (frames*2, y, x//2)

                pos_stack.append(img)
        
            if img is None:
                raise RuntimeError(f"Failed to read image: {file}")

        pos_stack = np.array(pos_stack) # shape (t, c, y, x)
        image_stack.append(pos_stack)
        # Image stack is a list of [(t, c, y, x),...]
    image_stack = np.array(image_stack)
    return image_stack





def crop_ALEX_stack(image_stack):
    # Specific for ALEX from ONI,
    # for Alternating Laser Excitation (ALEX) data, we need to crop the images to separate the channels
    # (4, 1, 2, 684, 856) -> (4, 1, 4, 684, 428)
    # (1, 18, 2, 684, 856) -> (1, 18, 4, 684, 428)
    p, t, c, y, x = image_stack.shape   
    ch0 = image_stack[:, :, 0, :, :x//2]
    ch1 = image_stack[:, :, 0, :, x//2:]
    ch2 = image_stack[:, :, 1, :, :x//2]
    ch3 = image_stack[:, :, 1, :, x//2:]
    
    cropped_stack = np.stack([ch0, ch1, ch2, ch3], axis=2) # shape (p, t, 4, y, x//2)
    return cropped_stack # shape (p, t, c, y, x)


def crop_triple_stack(image_stack):
    # Input shape is 6 frames, 4 channels
    # Output is 1 frame, 6 channels, height, width
    p, t, c, y, x = image_stack.shape   
    ch0 = image_stack[:, :, :3, :, :x//2].mean(axis=2) # shape (p, t, y, x//2)
    ch1 = image_stack[:, :, :3, :, x//2:].mean(axis=2) # shape (p, t, y, x//2)
    ch2 = image_stack[:, :, 3:, :, :x//2].mean(axis=2) # shape (p, t, y, x//2)
    ch3 = image_stack[:, :, 3:, :, x//2:].mean(axis=2) # shape (p, t, y, x//2)
    
    cropped_stack = np.stack([ch0, ch1, ch2, ch3], axis=2) # shape (p, t, 4, y, x//2)
    return cropped_stack # shape (p, t, c, y, x)



def read_timeseries(path, alternating=False):
    """
    This function is specific for reading ONI files 
    based on the ONI file name structure and image-formats
    """
    
   # print(os.path.isfile(path))
    
    # Check if it is already a movie
    if os.path.isfile(path):
        print(f"Found file {path}, which is a time series, reading it directly")
        image_stack = tifffile.imread(path)
        
        if len(image_stack.shape) == 3:
            frame, height, width = image_stack.shape
            if frame < 10:
                print("Warning: Image has less than 10 frames, this may not be a time series, check the data")

        #         # Multi frame, we need to split the frames into channels
        #         # Check for wide format, if so, split into two channels
            if width > height:
                left = image_stack[:, :, :width//2]
                right = image_stack[:, :, width//2:]
                image_stack = np.array([left, right])
                image_stack = image_stack.swapaxes(0, 1) # shape (frames, channels, height, width)
            
            # If alex, then split each channel into even and uneven frames so there are 4 ch in total
            if alternating:
                ch0 = image_stack[:, 0, :, :]
                ch1 = image_stack[:, 1, :, :]
                ch0_even = ch0[::2, :, :]
                ch0_odd = ch0[1::2, :, :]
                ch1_even = ch1[::2, :, :]
                ch1_odd = ch1[1::2, :, :]
                image_stack = np.stack([ch0_even, ch0_odd, ch1_even, ch1_odd], axis=1) # shape (frames//2, 4, height, width)
            
        return image_stack

    # Then, if not a movie, make sure the path is a folder and glob for all tiff files in the folder
    if not os.path.isdir(path):
        path = f"{path}\\"
        
    # glob for all tiff files in the folder and subfolders
    tiff_files = [
        file
        for file in glob.glob(os.path.join(path, '**', '*.tif'), recursive=True)
        if not os.path.basename(file).startswith("drift_corrected_video")
    ]
        # order them by position and time using order_files
    # Try reading the files, if it fails, continue making a list of files
    
    print(f"Found {len(tiff_files)} tiff files in {path}")
    
    if len(tiff_files) == 1:
        # If there is only one file, we assume it is a time series and read it directly
        image_stack = tifffile.imread(tiff_files[0])
        
        if len(image_stack.shape) == 3:
            frame, height, width = image_stack.shape
            if frame < 10:
                print("Warning: Image has less than 10 frames, this may not be a time series, check the data")

        #         # Multi frame, we need to split the frames into channels
        #         # Check for wide format, if so, split into two channels
            if width > height:
                left = image_stack[:, :, :width//2]
                right = image_stack[:, :, width//2:]
                image_stack = np.array([left, right])
                image_stack = image_stack.swapaxes(0, 1) # shape (frames, channels, height, width)

        return image_stack
    
    # If there are multiple files,
    # timeseries tend to be movies of several positins
    # We need to group them by position and then by time
    image_stack = []
    
    # Determine if it is a time series or a collection of images by checking the file names
    for file in tiff_files:
        # chek if it ends with n(number).tif or n(number).tiff
        if re.search(r'n\d+\.tif$', file) or re.search(r'n\d+\.tiff$', file):
            print(f"Found file {file}, which is a time series, reading it directly")
            video = tifffile.imread(file)
            if len(video.shape) == 3:
                frame, height, width = video.shape
                if frame < 10:
                    print("Warning: Image has less than 10 frames, this may not be a time series, check the data")

        #         # Multi frame, we need to split the frames into channels
        #         # Check for wide format, if so, split into two channels
                if width > height:
                    left = video[:, :, :width//2]
                    right = video[:, :, width//2:]
                    video = np.array([left, right])
                    video = video.swapaxes(0, 1) # shape (frames, channels, height, width)
    
            if video is None:
                raise RuntimeError(f"Failed to read image: {file}")
            image_stack.append(video)
          
    # If the image stack is still empty, we assume it is a collection of images and we need to order them by position and time
    if len(image_stack) == 0 and len(pos_stack) == 0:
        position_time_ordered = order_files(tiff_files) # list of lists
        
        for pos in position_time_ordered:
            pos_stack = []
            for file in pos:
                img = tifffile.imread(file)
                # If the image has several frames, split before adding to stack to avoid the crop afterwards
                if len(img.shape) == 2: 
                    # Single frame    
                    # Check for wide format, if so, split into two channels
                    width = img.shape[1]
                    height = img.shape[0]

                    if width > height:
                        left = img[:, :width//2]
                        right = img[:, width//2:]
                        img = np.array([left, right]) 
                        # Image is now shape c, y, x
                
                    pos_stack.append(img)
                    # Pos is a list of [(c, y, x),...]
                
                elif len(img.shape) == 3:
                    frame, height, width = img.shape
                    if frame < 10:
                        print("Warning: Image less than 10 frames, this may not be a time series, check the data")

                    # Multi frame, we need to split the frames into channels
                    # Check for wide format, if so, split into two channels
                    if width > height:
                        channels = []
                        for ch in range(frame):
                            left = img[ch, :, :width//2]
                            right = img[ch, :, width//2:]
                            channels.append(left)
                            channels.append(right)
                        img = np.array(channels) # shape (frames*2, y, x//2)

                    pos_stack.append(img)
            
                if img is None:
                    raise RuntimeError(f"Failed to read image: {file}")

            pos_stack = np.array(pos_stack) # shape (t, c, y, x)
            image_stack.append(pos_stack)
    
    if alternating: # Hardcoded for ch0 and ch1 for now but will be genralized later
        print("Alternating mode is on, splitting channels into even and odd frames")
        ch0 = image_stack[:, 0, :, :]
        ch1 = image_stack[:, 1, :, :]
        ch0_even = ch0[::2, :, :]
        ch0_odd = ch0[1::2, :, :]
        ch1_even = ch1[::2, :, :]
        ch1_odd = ch1[1::2, :, :]
        image_stack = np.stack([ch0_even, ch0_odd, ch1_even, ch1_odd], axis=1) # shape (frames//2, 4, height, width)
                
    image_stack = np.array(image_stack)
    return image_stack
        

# From diffusion videos 

def crop_video(video):
    # split the video through the middle:
    left, right = np.split(video, 2, axis=2)
    return left, right


def video_loader_red(video_path):
    image_stack = tifffile.imread(video_path)
    if image_stack.shape[2] > image_stack.shape[1]:
        image_stack = image_stack[:, :, 428:856]
    return np.asarray(image_stack)


def video_loader_blue(video_path):
    image_stack = tifffile.imread(video_path)
    # If the video is wider than tall, we crop it to the left half
    if image_stack.shape[2] > image_stack.shape[1]:
        image_stack = image_stack[:, :, 0:428]
    return np.asarray(image_stack)


def read_tracking(path, alternating=False):
    """
    This function is specific for reading ONI files 
    based on the ONI file name structure and image-formats
    """
    
    # Consider if the path is a file:
    if os.path.isfile(path):
        image_stack = tifffile.imread(path)
        
        if len(image_stack.shape) == 3:
            frame, height, width = image_stack.shape
            if frame < 10:
                print("Warning: Image has less than 10 frames, this may not be a time series, check the data")

        #         # Multi frame, we need to split the frames into channels
        #         # Check for wide format, if so, split into two channels
            if width > height:
                left = image_stack[:, :, :width//2]
                right = image_stack[:, :, width//2:]
                image_stack = np.array([left, right])
                image_stack = image_stack.swapaxes(0, 1) # shape (frames, channels, height, width)
            
            # If alex, then split each channel into even and uneven frames so there are 4 ch in total
            if alternating:
                ch0 = image_stack[:, 0, :, :]
                ch1 = image_stack[:, 1, :, :]
                ch0_even = ch0[::2, :, :]
                ch0_odd = ch0[1::2, :, :]
                ch1_even = ch1[::2, :, :]
                ch1_odd = ch1[1::2, :, :]
                image_stack = np.stack([ch0_even, ch0_odd, ch1_even, ch1_odd], axis=1) # shape (frames//2, 4, height, width)
            
        return image_stack
