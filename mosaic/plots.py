import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import glob
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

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
        
      #  xmin, xmax = np.percentile(localizations[intensity_channels].values.flatten(), [0.5, 99.5])
        
        for channel in intensity_channels:
            sns.histplot(data=localizations, x=channel, kde=True, stat="density", bins=100, ax=ax[intensity_channels.index(channel)])
            ax[intensity_channels.index(channel)].set_title(f"{exp} - {channel}")
            ax[intensity_channels.index(channel)].set_xlim(0)
        
        if type(path) is str:
            fig = plt.gcf()
            fig.savefig(os.path.join(path, f"{exp}_intensity_distributions.pdf"))
    return None