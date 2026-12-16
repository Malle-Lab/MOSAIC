# This file contains the functions used in the interactive widgets for parameter tuning and batch processing of multiposition data.
from ipywidgets import interact, FloatSlider, IntSlider, SelectMultiple, VBox, HTML, Output, Layout
import ipywidgets as widgets
from IPython.display import display
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import warnings
import pandas as pd
import os
import glob
import trackpy as tp
from mosaic import utils


# def make_interactive(func):
#     slider = widgets.IntSlider(min=0, max=10, step=1)

#     out = widgets.interactive_output(func, {'x': slider})
#     ui = widgets.VBox([slider])

#     return ui, out


# Plotting the channels of the first frame of the first position to visually inspect them and select parameters

def preview_image(image_stack, frame=0, pmin=1, pmax=99):
    """Display each channel of a selected image-stack frame.

    Args:
        image_stack: 4D (time, channels, height, width) or 5D
            (positions, time, channels, height, width) image array.
        frame: Time-frame index to display.
        pmin: Lower percentile used for display contrast.
        pmax: Upper percentile used for display contrast.
    """
    # image_stack shape: (p, t, c, y, x)

    if image_stack.ndim != 5 and image_stack.ndim != 4:
        raise ValueError("Input image stack was expected to be a 4D or 5D array (positions, time, channels, height, width)")

    if image_stack.ndim == 4:
        # image_stack shape: (t, c, y, x)
        t, c, y, x = image_stack.shape
        if frame < 0 or frame >= t:
            raise ValueError(f"Frame index {frame} is out of bounds for the time dimension with size {t}.")
        
        first_frame = image_stack[frame]  # shape output: (c, y, x)


    if image_stack.ndim == 5:
        # image_stack shape: (p, t, c, y, x)
        p, t, c, y, x = image_stack.shape

        if frame < 0 or frame >= t:
            raise ValueError(f"Frame index {frame} is out of bounds for the time dimension with size {t}.")

        if p > 1:
            warnings.warn(f"Input image stack has {p} positions. Previewing the first position only.")

        first_frame = image_stack[0, frame]  # shape output: (c, y, x)

    
    n_channels = int(c)
    
    fig, axes = plt.subplots(1, n_channels, figsize=(n_channels*2, 4))
    
    for channel in range(n_channels):
        vmin = np.percentile(first_frame[channel], pmin)
        vmax = np.percentile(first_frame[channel], pmax)
        
        axes[channel].imshow(first_frame[channel], cmap='gray', vmin=vmin, vmax=vmax)
        axes[channel].set_title(f'Channel {channel}')
        axes[channel].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_frame(img, pmin=1, pmax=99):
    """Display channel images and intensity histograms.

    Args:
        img: 3D image array with shape (channels, height, width).
        pmin: Lower percentile used for display contrast.
        pmax: Upper percentile used for display contrast.
    """
    # img shape: (num_channels, height, width)
    if img.ndim != 3:
        raise ValueError("Input image was expected to be a 3D array (channels, height, width)")

    n_channels = int(img.shape[0])
    
    fig, axes = plt.subplots(2, n_channels, figsize=(12, 8))
    
    axes = np.array(axes).reshape(2, n_channels)
    for channel in range(n_channels):
        # Show the image for this channel (top row)
        vmin = np.percentile(img[channel], pmin)
        vmax = np.percentile(img[channel], pmax)
        
        axes[0, channel].imshow(img[channel], cmap='gray', vmin=vmin, vmax=vmax)
        axes[0, channel].set_title(f'Channel {channel}')
        axes[0, channel].axis('off')
        # Show a histogram below (bottom row) - use the actual pixel range for the histogram
        data = img[channel].ravel()
        axes[1, channel].hist(data, bins=80, range=(float(np.min(data)), float(np.max(data))), edgecolor=mpl.rcParams['axes.prop_cycle'].by_key()['color'][7])
        axes[1, channel].set_title(f'Channel {channel} Histogram')
    plt.tight_layout()
    plt.show()




# Functionality to interact with the plot
def interactive_plot_frame(img, initial_percentiles=(1, 99)):
    """Create an interactive contrast-adjustment widget.

    Args:
        img: 3D image array with shape (channels, height, width).
        initial_percentiles: Initial lower and upper display percentiles.

    Returns:
        An ipywidgets layout containing the percentile controls and plot.
    """
    # Make a slider that returns two numbers (min and max) and redraw when it changes
    from ipywidgets import FloatRangeSlider, Output, VBox, HTML, fixed
    title_widget = HTML('<em>Adjust percentiles to change contrast</em>')
    # Slider: initial value uses the tuple passed in
    range_slider = FloatRangeSlider(value=list(initial_percentiles), min=0, max=100, step=0.5,
                                      description='Percentiles', continuous_update=False, readout=True, readout_format='.1f')
    out = Output()

    # Callback to redraw the plot inside the output area
    def _update(change=None):
        out.clear_output(wait=True)
        with out:
            pmin, pmax = float(range_slider.value[0]), float(range_slider.value[1])
            plot_frame(img, pmin=pmin, pmax=pmax)

    # Attach the callback and draw once to initialize
    range_slider.observe(_update, names='value')
    _update()
    #display(VBox([title_widget, range_slider, out]))
    return VBox([title_widget, range_slider, out])


#### SET PARAMETERS FOR LOCALIZATION AND CONTOUR MAPS INTERACTIVELY


def plot_locs(img_stack, detection_channel, detection_sensitivity,
              inner_size, outer_size, gap_size):
    """Preview detected localizations and contour-map regions.

    Args:
        img_stack: Image stack containing the image to inspect.
        detection_channel: Channel index used for localization.
        detection_sensitivity: Localization sensitivity passed to the detector.
        inner_size: Inner contour-map diameter in pixels.
        outer_size: Outer contour-map diameter in pixels.
        gap_size: Gap between the inner and outer regions in pixels.
    """
    # Takes globally defined image_stack and detection_sensitivity from the slider
    fig = plt.figure(num="locs", figsize=(12, 6))
    sfigs = fig.subfigures(1, 2, wspace=0.05, width_ratios=[1, 2])
    left_ax = sfigs[0].subplots(1, 1)
    right_axes = sfigs[1].subplots(2, 2).flatten()
    _vmin, _vmax = np.percentile(detection_channel, [5, 99])

    detection_image = img_stack[0, 0, detection_channel]  # shape (y, x)

    left_ax.imshow(detection_image, cmap='gray', vmin=_vmin, vmax=_vmax)
    
    try: # The locs need to be contained as the errors occur here
        locs_df = utils.localize_batch(detection_image, detection_sensitivity=detection_sensitivity)
        if len(locs_df) > 800:
            warnings.warn(f"High number of localizations detected: {len(locs_df)}.")
            plt.close(fig)
            return None
        
        for sample in range(4):
            df_row = locs_df.iloc[sample]
            image_slice, contour_map_roi, contour_map_bg = utils.single_contour_map(detection_image, 
                                                                            df_row=df_row, 
                                                                            inner_size=inner_size, outer_size=outer_size, gap_size=gap_size)
            right_axes[sample].imshow(image_slice, cmap='gray', vmin=_vmin, vmax=_vmax)
            right_axes[sample].contour(contour_map_bg, levels=[0.5], colors='#00A0D7', linewidths=3, corner_mask=True, zorder=10)
            right_axes[sample].contour(contour_map_roi, levels=[0.5], colors="#FFC114", linewidths=3, corner_mask=True)
            right_axes[sample].set_title(f'Sample particle: {sample}')
    except Exception as e:
        pass
        
    left_ax.scatter(locs_df['x'], locs_df['y'], s=20, facecolors='none', edgecolors="#FFC114")
    left_ax.set_title(f'Detection Sensitivity {detection_sensitivity} \n Detected localizations: {len(locs_df)}')
    plt.tight_layout()
    plt.show("locs")


def plot_parameters(image_stack=None, parameters=None, save_path=None):
    """Plot a preview of localization processing parameters.

    Args:
        image_stack: 4D or 5D image array.
        parameters: ProcessingParameters instance.
        save_path: Optional path where the preview figure is saved.

    Returns:
        The save path when provided; otherwise None.
    """
    if parameters is None:
        raise ValueError("ProcessingParameters must be provided.")

    if image_stack.ndim == 4:
        image_stack = np.expand_dims(image_stack, axis=0)  # shape (1, t, c, y, x)
    
    if image_stack.ndim != 5:
        raise ValueError(f"Input image stack was expected to be a 5D array (positions, time, channels, height, width). Size of input array: {image_stack.shape} ")

    if not parameters.detection_channels:
        raise ValueError("ProcessingParameters.detection_channels must contain at least one channel index.")

    # If detection_channels is a list of channels, sum them to create a single detection image
    detection_image = np.sum(image_stack[0, 0, list(parameters.detection_channels)], axis=0, dtype=np.uint16)

    plt.close("processing-params-preview")
    fig = plt.figure(num="processing-params-preview", figsize=(12, 6))
    sfigs = fig.subfigures(1, 2, wspace=0.05, width_ratios=[1, 2])
    left_ax = sfigs[0].subplots(1, 1)
    right_axes = sfigs[1].subplots(2, 2).flatten()
    
    if parameters.manual_contrast is not None:
        _vmin, _vmax = parameters.manual_contrast
    else:
        _vmin, _vmax = np.percentile(detection_image, [5, 99])

    left_ax.imshow(detection_image, cmap='gray', vmin=_vmin, vmax=_vmax)
    left_ax.set_xlabel("X [pixels]")
    left_ax.set_ylabel("Y [pixels]")
    
    locs_df = None
    
    
    try:
        locs_df = utils.localize_batch(detection_image, detection_sensitivity=parameters.detection_sensitivity)
        if len(locs_df) > 800:
            warnings.warn(f"High number of localizations detected: {len(locs_df)}.")
            plt.close(fig)
            return None

        
        if parameters.sample_particles is not None: # Sample particles should be a list of indeces
            #sample_particles = min(parameters.sample_particles, len(locs_df))
            
            sample_particles = list(filter(lambda x: x < len(locs_df), parameters.sample_particles))
        
        else: # Return another iterator of the first 4 particles if sample_particles is None
            sample_particles = range(min(4, len(locs_df)))
        
        for sample_id, axis in zip(sample_particles, right_axes):
            df_row = locs_df.iloc[sample_id]
            if np.isnan(df_row['x']) or np.isnan(df_row['y']):
                continue
            image_slice, contour_map_roi, contour_map_bg = utils.single_contour_map(
                detection_image,
                df_row=df_row,
                inner_size=parameters.inner_size,
                outer_size=parameters.outer_size,
                gap_size=parameters.gap_size,
                )
            axis.imshow(image_slice, cmap='gray', vmin=_vmin, vmax=_vmax)
            axis.contour(contour_map_bg, levels=[0.5], colors='#00A0D7', linewidths=3, corner_mask=True, zorder=10)
            axis.contour(contour_map_roi, levels=[0.5], colors="#FFC114", linewidths=3, corner_mask=True)
            axis.set_title(f'Sample particle: {sample_id}')
    except Exception:
        pass

    if locs_df is not None and len(locs_df) > 0 and not np.isnan(locs_df.iloc[0]['x']):
        left_ax.scatter(locs_df['x'], locs_df['y'], s=20, facecolors='none', edgecolors="#FFC114")
        left_ax.set_title(f'Detection Sensitivity {parameters.detection_sensitivity} \n Detected localizations: {len(locs_df)}')
    else:
        left_ax.set_title(f'Detection Sensitivity {parameters.detection_sensitivity} \n Detected localizations: 0')

    fig.suptitle(
        f"detection_sensitivity={parameters.detection_sensitivity}, "
        f"detection_channels={parameters.detection_channels},"
        f"inner={parameters.inner_size}px, outer={parameters.outer_size}px, "
        f"gap={parameters.gap_size}px",
        y=1.02,
        )
    
    fig.tight_layout()
    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    return save_path




def set_parameters(image_stack=None, 
                   parameters=None,
                   ):
    
    """Create a small widget that edits a ProcessingParameters instance in place."""
    if parameters is None:
        parameters = utils.ProcessingParameters()
    
    if parameters.image_mode == "tracking":
        warnings.warn("ProcessingParameters.image_mode is set to 'tracking'. Use set_tracking_parameters() for tracking mode.")
        return

    if image_stack is not None:
        if image_stack.ndim not in (4, 5):
            raise ValueError(
                "image_stack must be a 4D or 5D array containing video frames."
            )

        if image_stack.ndim == 5:
            # image_stack shape: (p, t, c, y, x)
            frame_count = image_stack.shape[1]
            available_channels = image_stack.shape[2]
            #image_stack = image_stack[0, 0]  # shape output: (c, y, x)

        if image_stack.ndim == 4:
            # image_stack shape: (t, c, y, x)
            frame_count = image_stack.shape[0]
            available_channels = image_stack.shape[1]
            #image_stack = image_stack[0]  # shape output: (c, y, x)

    else:
        raise ValueError("image_stack must be provided to determine available channels.")


    if isinstance(available_channels, int):
        channel_options = list(range(available_channels))
    else:
        channel_options = [int(channel) for channel in available_channels]

    if not channel_options:
        raise ValueError("available_channels must contain at least one channel.")
    if frame_count < 1:
        raise ValueError("image_stack must contain at least one frame.")

    detection_default = tuple(channel for channel in parameters.detection_channels if channel in channel_options)
    intensity_default = tuple(channel for channel in parameters.intensity_channels if channel in channel_options)
    if not detection_default:
        detection_default = (channel_options[0],)

    title = HTML('<em>Adjust processing parameters by setting the values below:</em>')
    detection = SelectMultiple(options=channel_options, value=detection_default, description='Detection channel(s)', layout=Layout(width='50%', margin='0 0 0 0px'))
    intensity = SelectMultiple(options=channel_options, value=intensity_default, description='Signal intensity channel(s)', layout=Layout(width='50%', margin='0 0 0 0px'))
    detection.style.description_width = 'initial'
    intensity.style.description_width = 'initial'
    sens = FloatSlider(min=0, max=10, step=0.05, value=parameters.detection_sensitivity, description='Sensitivity', continuous_update=False)
    inner = IntSlider(min=0, max=50, value=parameters.inner_size, description='Inner Size', continuous_update=False)
    outer = IntSlider(min=10, max=100, value=parameters.outer_size, description='Outer Size', continuous_update=False)
    gap = IntSlider(min=0, max=20, value=parameters.gap_size, description='Gap Size', continuous_update=False)
    sens.style.description_width = 'initial'
    inner.style.description_width = 'initial'
    outer.style.description_width = 'initial'
    gap.style.description_width = 'initial'
    summary = HTML()
    preview_out = Output()

    def _sync(change=None):
        parameters.detection_channels = tuple(int(channel) for channel in detection.value)
        parameters.intensity_channels = tuple(int(channel) for channel in intensity.value)
        parameters.detection_sensitivity = float(sens.value)
        parameters.inner_size = int(inner.value)
        parameters.outer_size = int(outer.value)
        parameters.gap_size = int(gap.value)
        summary.value = (
            f"<b>Current config</b>: detection={parameters.detection_channels}, "
            f"signal={parameters.intensity_channels}, sensitivity={parameters.detection_sensitivity:.2f}, "
            f"roi=({parameters.inner_size}, {parameters.outer_size}, {parameters.gap_size})"
        )
        if image_stack is not None:
            preview_out.clear_output(wait=True)
            with preview_out:
                plot_parameters(
                    image_stack,
                    parameters,
                )

    for widget in (detection, intensity, sens, inner, outer, gap):
        widget.observe(_sync, names='value')

    _sync()
    return VBox([title, detection, intensity, sens, inner, outer, gap, summary, preview_out])



def plot_quadrants(path):
    """Interactive scatter with intensity filters, thresholds, quadrant counts, and outlier warning prints."""
    if type(path) is str:
        localizations = glob.glob(os.path.join(path, "*localizations.csv"))
        print(f"Found {len(localizations)} localization files in {path}.")

        for i, loc_file in enumerate(localizations):
            df = pd.read_csv(loc_file)
            experiment_name = os.path.basename(loc_file)
            experiment_name = experiment_name.split("_")[2:5]
            experiment_name = "_".join(experiment_name)
            df["experiment"] = experiment_name
            if i == 0:
                all_localizations = df
            else:
                all_localizations = pd.concat([all_localizations, df], ignore_index=True)

    elif type(path) is pd.DataFrame:
        all_localizations = path

    else:
        raise ValueError("Input must be a string (path) or a pandas DataFrame.")

    intensity_cols = [c for c in all_localizations.columns if c.endswith("int_corrected")]
    if len(intensity_cols) < 2:
        raise ValueError(
            "Need at least two intensity columns ending with 'int_corrected' to make the scatter plot."
        )

    x_col, y_col = intensity_cols[0], intensity_cols[1]
    plot_df = all_localizations[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()

    x_all = plot_df[x_col].to_numpy()
    y_all = plot_df[y_col].to_numpy()

    x_min, x_max = float(np.nanmin(x_all)), float(np.nanmax(x_all))
    y_min, y_max = float(np.nanmin(y_all)), float(np.nanmax(y_all))

    x_q1, x_q2, x_q3 = np.nanquantile(x_all, [0.25, 0.50, 0.75])
    y_q1, y_q2, y_q3 = np.nanquantile(y_all, [0.25, 0.50, 0.75])
    x_iqr = x_q3 - x_q1
    y_iqr = y_q3 - y_q1

    default_filter_x = float(np.clip(x_q2 + 3.0 * x_iqr, x_min, x_max))
    default_filter_y = float(np.clip(y_q2 + 3.0 * y_iqr, y_min, y_max))
    default_threshold_x = float(np.clip(x_q2 + 0.5 * x_iqr, x_min, x_max))
    default_threshold_y = float(np.clip(y_q2 + 0.5 * y_iqr, y_min, y_max))

    x_step = max((x_max - x_min) / 500.0, 0.1)
    y_step = max((y_max - y_min) / 500.0, 0.1)

    max_x = widgets.FloatSlider(
        value=default_filter_x,
        min=x_min,
        max=x_max,
        step=x_step,
        description="Filter X",
        readout_format=".2f",
        continuous_update=False,
        )
    max_y = widgets.FloatSlider(
        value=default_filter_y,
        min=y_min,
        max=y_max,
        step=y_step,
        description="Filter Y",
        readout_format=".2f",
        continuous_update=False,
        )
    t_x = widgets.FloatSlider(
        value=default_threshold_x,
        min=x_min,
        max=x_max,
        step=x_step,
        description="Threshold X",
        readout_format=".2f",
        continuous_update=False,
        )
    t_y = widgets.FloatSlider(
        value=default_threshold_y,
        min=y_min,
        max=y_max,
        step=y_step,
        description="Threshold Y",
        readout_format=".2f",
        continuous_update=False,
        )

    lbl_max_x = widgets.HTML()
    lbl_max_y = widgets.HTML()
    lbl_t_x = widgets.HTML()
    lbl_t_y = widgets.HTML()

    def val_to_q(values, value):
        return float(np.mean(values <= value))

    def _fmt(name, value, q):
        return f"<b>{name}</b>: intensity={value:.2f} -> q={q:.3f}"

    def _outlier_bounds_from_q2(values):
        q1, q2, q3 = np.nanquantile(values, [0.25, 0.50, 0.75])
        iqr = q3 - q1
        lower = q2 - 2.0 * iqr
        upper = q2 + 2.0 * iqr
        return lower, upper

    def update_plot(max_x_val, max_y_val, t_x_val, t_y_val):
        filtered = plot_df[(plot_df[x_col] <= max_x_val) & (plot_df[y_col] <= max_y_val)]
        if filtered.empty:
            lbl_max_x.value = _fmt("Filter X", max_x_val, val_to_q(x_all, max_x_val))
            lbl_max_y.value = _fmt("Filter Y", max_y_val, val_to_q(y_all, max_y_val))
            lbl_t_x.value = "<b>Threshold X</b>: no filtered points"
            lbl_t_y.value = "<b>Threshold Y</b>: no filtered points"
            print("No points remain after Filter X / Filter Y limits.")
            return

        x_f = filtered[x_col].to_numpy()
        y_f = filtered[y_col].to_numpy()

        lbl_max_x.value = _fmt("Filter X", max_x_val, val_to_q(x_all, max_x_val))
        lbl_max_y.value = _fmt("Filter Y", max_y_val, val_to_q(y_all, max_y_val))
        lbl_t_x.value = _fmt("Threshold X", t_x_val, val_to_q(x_f, t_x_val))
        lbl_t_y.value = _fmt("Threshold Y", t_y_val, val_to_q(y_f, t_y_val))

        q1 = (x_f >= t_x_val) & (y_f >= t_y_val)
        q2 = (x_f < t_x_val) & (y_f >= t_y_val)
        q3 = (x_f < t_x_val) & (y_f < t_y_val)
        q4 = (x_f >= t_x_val) & (y_f < t_y_val)

        n = len(filtered)
        counts = {
            "Q1 (x>=t_x, y>=t_y)": int(np.sum(q1)),
            "Q2 (x<t_x,  y>=t_y)": int(np.sum(q2)),
            "Q3 (x<t_x,  y<t_y)": int(np.sum(q3)),
            "Q4 (x>=t_x, y<t_y)": int(np.sum(q4)),
        }

        x_low, x_high = _outlier_bounds_from_q2(x_f)
        y_low, y_high = _outlier_bounds_from_q2(y_f)
        out_x = (x_f < x_low) | (x_f > x_high)
        out_y = (y_f < y_low) | (y_f > y_high)
        out_any = out_x | out_y
        n_out = int(np.sum(out_any))
        out_pct = 100.0 * n_out / n

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(x_all, y_all, s=6, alpha=0.18, color="0.65", label="Excluded by filter")

        quadrant_colors = {"Q1": "tab:blue", 
                           "Q2": "tab:orange",
                           "Q3": "tab:green",
                           "Q4": "tab:red",
                           }

        quadrant_masks = {"Q1": q1,
                          "Q2": q2,
                          "Q3": q3,
                          "Q4": q4,
                          }

        for quadrant, mask in quadrant_masks.items():
            ax.scatter(x_f[mask], y_f[mask],
                       s=8,
                       alpha=0.65,
                       color=quadrant_colors[quadrant],
                       label=quadrant,
                       )
        ax.axvline(t_x_val, color="tab:red", linestyle="--", linewidth=1.6, label="t_x")
        ax.axhline(t_y_val, color="tab:green", linestyle="--", linewidth=1.6, label="t_y")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title("Intensity Scatter with Aggregate Filtering + Quadrant Counts")
        ax.legend(loc="upper left", fontsize=8)

        text_lines = [
            f"N total: {len(plot_df)}",
            f"N retained: {n}",
            *[
                f"{k}: {v} ({(100.0 * v / n):.1f}%)"
                for k, v in counts.items()
            ],
        ]

        if n_out > 0:
            warning_line = (
                f"WARNING: {n_out} points ({out_pct:.1f}%) are > 2xIQR from Q2 "
                f"on {x_col} and/or {y_col}."
            )
            print(warning_line)

        text = "\n".join(text_lines)

        ax.text(0.02, 0.98, text, 
                transform=ax.transAxes,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9),
                fontsize=10,
                )

        plt.tight_layout()
        plt.show()

    controls = widgets.VBox(
        [
            widgets.HBox([max_x, lbl_max_x]),
            widgets.HBox([max_y, lbl_max_y]),
            widgets.HBox([t_x, lbl_t_x]),
            widgets.HBox([t_y, lbl_t_y]),
        ]
    )

    out = widgets.interactive_output(
        update_plot,
        {
            "max_x_val": max_x,
            "max_y_val": max_y,
            "t_x_val": t_x,
            "t_y_val": t_y,
        },
    )

    display(controls, out)
    return controls, out



def set_tracking_parameters(image_stack=None, parameters=None):
    """Create an interactive widget for configuring tracking parameters.

    The widget exposes controls for selecting detection and intensity channels,
    adjusting the mean-intensity multiplier used for particle detection,
    selecting the preview frame, and configuring the inner, outer, and gap
    sizes used for ROI and background measurements.

    Widget changes update the supplied ``parameters`` object in place. When an
    image stack is provided, the widget also refreshes a tracking preview using
    the currently selected frame and parameter values.

    Args:
        image_stack: Image data used to determine the available frames and
            channels and to generate the live preview. A 4D array must have
            shape ``(time, channels, height, width)``. A 5D array must have
            shape ``(positions, time, channels, height, width)``. For a 5D
            stack, the preview uses the first position.
        parameters: Processing parameters to edit. If ``None``, a new
            ``ProcessingParameters`` instance is created with
            ``image_mode="tracking"``. The object is modified in place as
            widget values change.
    
    Returns:
        An ``ipywidgets.VBox`` containing channel selectors, parameter
        sliders, a frame selector, a configuration summary, and the live
        tracking preview.

    Raises:
        ValueError: If ``image_stack`` is not provided or if no channels are
            available for selection.

    Notes:
        The frame slider spans all frames in the supplied image stack. The
        detection channel defaults to the first available channel when none
        of the channels currently stored in ``parameters`` are available.
    """
    if parameters is None:
        parameters = utils.ProcessingParameters(image_mode="tracking")

    if image_stack is not None:
        if image_stack.ndim == 5:
            # image_stack shape: (p, t, c, y, x)
            frame_count = image_stack.shape[1]
            available_channels = image_stack.shape[2]
            #image_stack = image_stack[0, 0]  # shape output: (c, y, x)

        if image_stack.ndim == 4:
            # image_stack shape: (t, c, y, x)
            frame_count = image_stack.shape[0]
            available_channels = image_stack.shape[1]
            #image_stack = image_stack[0]  # shape output: (c, y, x)

    else:
        raise ValueError("image_stack must be provided to determine available channels.")


    if isinstance(available_channels, int):
        channel_options = list(range(available_channels))
    else:
        channel_options = [int(channel) for channel in available_channels]

    if not channel_options:
        raise ValueError("available_channels must contain at least one channel.")

    detection_default = tuple(channel for channel in parameters.detection_channels if channel in channel_options)
    if not detection_default:
        detection_default = (channel_options[0],)
    intensity_default = tuple(
        channel for channel in parameters.intensity_channels
        if channel in channel_options
    )

    title = HTML('<em>Adjust tracking parameters by setting the values below:</em>')
    detection = SelectMultiple(options=channel_options, value=detection_default, description='Detection channel(s)', layout=Layout(width='50%', margin='0 0 0 0px'))
    intensity = SelectMultiple(options=channel_options, value=intensity_default, description='Signal intensity channel(s)', layout=Layout(width='50%', margin='0 0 0 0px'))
    detection.style.description_width = 'initial'
    intensity.style.description_width = 'initial'
    
    mean_multiplier = FloatSlider(
        min=0,
        max=10,
        step=0.05,
        value=parameters.mean_multiplier,
        description='Mean multiplier',
        continuous_update=False,
    )
    frame = IntSlider(
        min=0,
        max=frame_count - 1,
        step=1,
        value=0,
        description='Frame',
        continuous_update=False,
    )
    inner = IntSlider(min=0, max=50, value=parameters.inner_size, description='Inner Size', continuous_update=False)
    outer = IntSlider(min=10, max=100, value=parameters.outer_size, description='Outer Size', continuous_update=False)
    gap = IntSlider(min=0, max=20, value=parameters.gap_size, description='Gap Size', continuous_update=False)
    mean_multiplier.style.description_width = 'initial'
    frame.style.description_width = 'initial'
    inner.style.description_width = 'initial'
    outer.style.description_width = 'initial'
    gap.style.description_width = 'initial'
    summary = HTML()
    preview_out = Output()

    def _sync(change=None):
        parameters.detection_channels = tuple(int(channel) for channel in detection.value)
        parameters.intensity_channels = tuple(int(channel) for channel in intensity.value)
        parameters.mean_multiplier = float(mean_multiplier.value)
        parameters.inner_size = int(inner.value)
        parameters.outer_size = int(outer.value)
        parameters.gap_size = int(gap.value)
        summary.value = (
            f"<b>Current config</b>: detection={parameters.detection_channels}, "
            f"signal={parameters.intensity_channels}, "
            f"mean multiplier={parameters.mean_multiplier:.2f}, "
            f"roi=({parameters.inner_size}, {parameters.outer_size}, {parameters.gap_size})"
        )
        if image_stack is not None:
            preview_out.clear_output(wait=True)
            with preview_out:
                plot_tracking_parameters(
                    image_stack,
                    parameters,
                    frame=frame.value,
                )

    for widget in (detection, intensity, mean_multiplier, frame, inner, outer, gap):
        widget.observe(_sync, names='value')

    _sync()
    return VBox([title, detection, intensity, mean_multiplier, frame, inner, outer, gap, summary, preview_out])



def plot_tracking_parameters(image_stack=None, parameters=None,
                             save_path=None, frame=0):
    """Plot a tracking-parameter preview for a selected image frame.

    The selected detection channels are summed to create a detection image.
    The function displays that image together with up to four representative
    localized particles. Each representative particle includes the ROI and
    background contour regions used by the tracking workflow.

    Particle detection uses the tracking-related values stored in
    ``parameters``.

    Args:
        image_stack: Image data to preview. Must be a 4D or 5D NumPy array
            with channel and spatial dimensions. A 4D image stack is interpreted as
            ``(time, channels, height, width)`` and is internally converted to a
            single-position 5D stack. A 5D stack is interpreted as
             ``(positions, time, channels, height, width)`` and only its first position
            is previewed.
        parameters: ``ProcessingParameters`` instance configured for tracking.
            Its ``image_mode`` must be ``"tracking"`` and its detection
            channels must not be empty.
        save_path: Optional filesystem path where the generated figure is
            saved. Parent directories are created automatically when needed.
        frame: Zero-based time-frame index to preview.

    Returns:
        The value of ``save_path`` when the preview is saved. Returns ``None``
        if no save path is supplied or if more than 800 localizations are
        detected and the preview is closed early.

    Raises:
        ValueError: If ``parameters.image_mode`` is not ``"tracking"``, if
            ``image_stack`` is not a 4D or 5D array, if ``frame`` is outside
            the available time-frame range, or if no detection channels are
            configured.

    Notes:
        The figure contains a large detection-image panel on the left and a
        four-panel representative-localization preview on the right. The
        function displays the figure with Matplotlib before returning.
    """
    if parameters.image_mode != "tracking":
        raise ValueError("ProcessingParameters.image_mode must be set to 'tracking' for tracking parameter plotting.")

    if image_stack.ndim == 4:
        image_stack = np.expand_dims(image_stack, axis=0)  # shape (1, t, c, y, x)
    
    if image_stack.ndim != 5:
        raise ValueError(f"Input image stack was expected to be a 5D array (positions, time, channels, height, width). Size of input array: {image_stack.shape} ")

    if frame < 0 or frame >= image_stack.shape[1]:
        raise ValueError(
            f"frame must be between 0 and {image_stack.shape[1] - 1}."
        )

    if not parameters.detection_channels:
        raise ValueError("ProcessingParameters.detection_channels must contain at least one channel index.")

    # If detection_channels is a list of channels, sum them to create a single detection image
    detection_image = np.sum(
        image_stack[0, frame, list(parameters.detection_channels)],
        axis=0,
        dtype=np.uint16,
    )
    fig = plt.figure(num="processing-params-preview", figsize=(12, 6))
    sfigs = fig.subfigures(1, 2, wspace=0.05, width_ratios=[1, 2])
    left_ax = sfigs[0].subplots(1, 1)
    right_axes = sfigs[1].subplots(2, 2).flatten()
    
    if parameters.manual_contrast is not None:
        _vmin, _vmax = parameters.manual_contrast
    else:
        _vmin, _vmax = np.percentile(detection_image, [5, 99])

    left_ax.imshow(detection_image, cmap='gray', vmin=_vmin, vmax=_vmax)

    mean_intensity = float(np.mean(detection_image))
    min_mass = mean_intensity * parameters.mean_multiplier
    locs_df = tp.locate(
        detection_image,
        diameter=parameters.object_diameter,
        minmass=min_mass,
        separation=parameters.separation,
    )
    try:
        
        if len(locs_df) > 800:
            warnings.warn(f"High number of localizations detected: {len(locs_df)}.")
            plt.close(fig)
            return None



        if parameters.sample_particles is not None: # Sample particles should be a list of indeces
            #sample_particles = min(parameters.sample_particles, len(locs_df))
            
            sample_particles = list(filter(lambda x: x < len(locs_df), parameters.sample_particles))
        
        else: # Return another iterator of the first 4 particles if sample_particles is None
            sample_particles = range(min(4, len(locs_df)))
        
        for sample_id, axis in zip(sample_particles, right_axes):
            df_row = locs_df.iloc[sample_id]
            if np.isnan(df_row['x']) or np.isnan(df_row['y']):
                continue
            image_slice, contour_map_roi, contour_map_bg = utils.single_contour_map(
                detection_image,
                df_row=df_row,
                inner_size=parameters.inner_size,
                outer_size=parameters.outer_size,
                gap_size=parameters.gap_size,
                )
            axis.imshow(image_slice, cmap='gray', vmin=_vmin, vmax=_vmax)
            axis.contour(contour_map_bg, levels=[0.5], colors='#00A0D7', linewidths=3, corner_mask=True, zorder=10)
            axis.contour(contour_map_roi, levels=[0.5], colors="#FFC114", linewidths=3, corner_mask=True)
            axis.set_title(f'Sample particle: {sample_id}')

    except (IndexError, KeyError, ValueError):
        pass

    if locs_df is not None and len(locs_df) > 0 and not np.isnan(locs_df.iloc[0]['x']):
        
        left_ax.scatter(locs_df['x'], locs_df['y'], s=20, facecolors='none', edgecolors="#FFC114")
        left_ax.set_title(f'Mean multiplier {parameters.mean_multiplier:.2f} \n Detected localizations: {len(locs_df)}')
        
        try: # If sample_particles is provided, plot them as well on top of the others
            if parameters.sample_particles is not None: 
                # Slice the locs_df to only include the sample_particles that are present in the dataframe
                sample_particles = locs_df.iloc[list(filter(lambda x: x < len(locs_df), parameters.sample_particles))]
                left_ax.scatter(sample_particles['x'], sample_particles['y'], s=35, facecolors='none', edgecolors="#00A0D7", zorder=10)
        except Exception:
            pass
    else:
        left_ax.set_title(f'Mean multiplier {parameters.mean_multiplier:.2f} \n Detected localizations: 0')

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return save_path
