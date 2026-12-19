import base64
import io
import multiprocessing

import logomaker
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from matplotlib.collections import PatchCollection
from matplotlib.transforms import Bbox

mplstyle.use("fast")
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns

import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif


#######################
# LOGO PLOTTING INPUT #
#######################
class LogoPlottingInput:
    """An object for storing inputs and outputs for plotting the logo of a motif.

    The LogoPlottingInput object is intended to the input to logo plotting functions.
      The get_motif_df() function produces a pd.DataFrame that can be passed to
      logomaker.

    Attributes:
        motif: A np.ndarray of shape (L, 4) representing the motif that needs to be
          plotted.
        revcomp: A boolean indicating whether the motif needs to be reverse
          complemented.
        pos: An int representing the position of the motif (shifted post-reverse
          complement), with respect to the x-axis of the logo plot.
        xmin: An int representing the minimum value of the x-axis in the logo plot.
        xmax: An int representing the maximum value of the x-axis in the logo plot.
        trim: A bool or float/int indicating how the motif should be trimmed when
          plotting. If False, the motif will not be trimmed at all. If True, the motif
          will be trimmed at the flanks with a standard threshold of 1/L. If a number is
          provided, that number must be in [0, 1], and will define the trimming
          threshold. At a value of 0, only zero positions are trimmed and at a value of
          1, all positions would be trimmed. If trim is not False, then the motif is not
          repositioned or reindexed.
        name: A str representing the name of the motif. Not plotted.
        encode: A bool representing whether the plot should be encoded as a UTF-8
          string.
        fast_plot: A bool representing whether or not the plot should be generated
          quickly using custom plotting code. If True, use fast plotting code. If False,
          plot using logomaker.
        bgcolor: A str representing the background color of the logo.
        ax: A matplotlib.axes.Axes object representing the axes of the plot.
        utf8_plot: A str representing the UTF-8 encoded plot of the motif.
    """

    def __init__(
        self,
        motif: np.ndarray,
        revcomp: bool = False,
        pos: int = 0,
        trim: bool | float | int = False,
        length: int | None = None,
        name: str = "motif",
        bgcolor: str = "white",
        encode: bool = True,
        ax: matplotlib.axes.Axes | None = None,
    ) -> None:
        """LogoPlottingInput constructor.

        This constructor takes in a motif and additional formatting arguments.

        Args:
            motif: A np.ndarray that is assigned to self.motifs.
            revcomp: A bool that is assigned to self.revcomp.
            pos: An int that is assigned to self.pos.
            trim: A bool or float/int indicating how the motif should be trimmed when
              plotting. If False, the motif will not be trimmed at all. If True, the
              motif will be trimmed at the flanks with a standard threshold of 1/L. If a
              number is provided, that number must be in [0, 1], and will define the
              trimming threshold. At a value of 0, only zero positions are trimmed and
              at a value of 1, all positions would be trimmed. If trim is not False,
              then the motif is not repositioned or reindexed.
            name: A str that is assigned to self.name.
            bgcolor: A str that is assigned to self.bgcolor.
            encode: A bool that is assigned to self.encode.
            ax: A matplotlib.axes.Axes object that is assigned to self.ax.
        """
        # Motif
        utils_motif.validate_motif_basic(motif)
        if len(motif.shape) != 2:
            raise ValueError("Can only plot a 2D motif.")
        self.motif = motif
        self.revcomp = revcomp
        self.pos = pos
        self.xmin = 0
        self.xmax = motif.shape[0] - 1
        if not (
            isinstance(trim, bool)
            or (isinstance(trim, (int, float)) and (0 <= trim <= 1))
        ):
            raise ValueError("trim must be bool or a float between 0 and 1.")
        self.trim = trim
        if trim is not False and length is not None:
            raise ValueError("Cannot specify both trim and length.")
        if not (length is None or (isinstance(length, (int, np.integer)) and not isinstance(length, bool))):
            raise ValueError("length must be an int or None.")
        self.length = None if length is None else int(length)  # e.g. np.int64 -> int
        self.name = name
        # Plot options
        self.bgcolor = bgcolor
        self.encode = encode
        # Outputs
        self.ax = ax
        self.utf8_plot = ""

    def set_bounds(self, xmin: int, xmax: int) -> None:
        """Sets the bounds of the x-axis for the motif."""
        self.xmin = xmin
        self.xmax = xmax

    def get_motif_df(self) -> pd.DataFrame:
        """Returns a pd.DataFrame of the motif that can be passed to logomaker."""
        # Trim motif if needed
        if (self.trim is not False) and (self.length is not None):
            raise ValueError("Cannot specify both trim and length.")
        elif (self.trim is False) and (isinstance(self.length, int)):
            motif_to_plot = utils_motif.resize_motif(
                motif=self.motif,
                resize_to=self.length,
            )
        elif (self.trim is True) and (self.length is None):
            motif_to_plot = utils_motif.trim_motif(
                motif=self.motif,
                importance=(1 / self.motif.shape[0]),
            )
        elif (self.trim is not False) and (isinstance(self.trim, (int, float))) and (self.length is None):
            motif_to_plot = utils_motif.trim_motif(
                motif=self.motif,
                importance=self.trim,
            )
        else:
            motif_to_plot = self.motif

        # If trimming deletes motif, return None
        if motif_to_plot is None:
            return None
        # Reverse complement
        if self.revcomp:
            motif_df = utils_motif.motif_to_df(
                utils_motif.reverse_complement(motif_to_plot)
            )
        else:
            motif_df = utils_motif.motif_to_df(motif_to_plot)
        # If any trimming or resizing happening, don't reposition or reindex
        if not ((isinstance(self.trim, bool) and not self.trim)) or (self.length is not None):
            return motif_df
        # Then shift
        motif_df.index += self.pos
        # Then set bounds
        return motif_df.reindex(range(self.xmin, self.xmax + 1), fill_value=0)


###########################
# LOGO PLOTTING FUNCTIONS #
###########################
def plot_motif(
    motif: np.ndarray,
    trim: bool | float | int = False,
    length: int | None = None,
    encode: bool = False,
    show: bool = False,
    save_loc: str | None = None,
) -> str | None:
    """Plots a single motif.

    Plots a single motif. If show is True, the figure is shown. If save_loc is not None,
      the motif plot is saved to that location.

    Args:
        motif: A np.ndarray of shape (L, 4) representing the motif to be plotted.
        trim: A bool or float/int indicating how the motif should be trimmed when plotting.
        length: An int indicating the length of the motifs to be trimmed to, with the
          maximum importance. If None, no trimming is done.
        encode: A bool indicating whether to encode the figure as a UTF-8 string.
        show: Whether or not to show the heatmap with plt.show().
        save_loc: Where to save the motif plot to. If None, the motif plot is not saved.
    
    Returns:
        A UTF-8 encoded string of the figure if encode is True, else None.
    """
    # Check inputs
    utils_motif.validate_motif_basic(motif)
    if not (len(motif.shape) == 2 and motif.shape[1] == 4):
        raise TypeError("motif must be a 2D array with shape (L, 4).")
    # Plot
    fig, ax = plt.subplots(figsize=(6, 2))
    motif_logo = LogoPlottingInput(
        motif=motif,
        trim=trim,
        length=length,
        encode=False,
        ax=ax,
    )
    _plot_motif_logo(motif_logo)
    # Output
    if save_loc is not None:
        fig.savefig(save_loc, bbox_inches="tight")
    if show:
        plt.show()
    if encode:
        return encode_figure_as_utf8(fig)  # Closes fig
    plt.close(fig)


def plot_motifs(
    motifs: np.ndarray,
    trim: bool | float | int = False,
    length: int | None = None,
    encode: bool = False,
    save_locs: list[str] | None = None,
) -> list[str] | None:
    """Plots multiple motifs.

    Plots multiple motifs by calling plot_motif() on each motif in motifs. If show is
      True, the figure is shown. If save_locs is not None, the motif plots are saved to
      the corresponding locations in save_locs.

    Args:
        motifs: A stack of motifs to be plotted. (N, L, 4)
        trim: A bool or float/int indicating how the motifs should be trimmed when
          plotting.
        length: An int indicating the length of the motifs to be trimmed to, with the
          maximum importance. If None, no trimming is done.
        encode: A bool indicating whether to encode the figure as a UTF-8 string.
        save_locs: A list of where to save the motif plots to. If None, the motif plots
          are not saved. If not None, must be the same length as motifs.

    Returns:
        A list of UTF-8 encoded strings of the figures if encode is True, else None.
    """
    utils_motif.validate_motif_stack_standard(motifs)
    if save_locs is not None and len(save_locs) != len(motifs):
        raise ValueError("The number of save locations must match the number of motifs.")
    
    # Prepare plotting
    logo_plotting_inputs = [
        LogoPlottingInput(
            motif=m, 
            trim=trim,
            length=length,
            encode=encode,
        ) for m in motifs
    ]
    # Plot (saving needs each figure, so plot those serially on figures kept here)
    if save_locs is not None:
        for motif_logo, save_loc in zip(logo_plotting_inputs, save_locs):
            fig, motif_logo.ax = plt.subplots(figsize=(6, 2))
            motif_logo.encode = False
            _plot_motif_logo(motif_logo)
            fig.savefig(save_loc, bbox_inches="tight")
            if encode:
                motif_logo.utf8_plot = encode_figure_as_utf8(fig)  # Closes fig
            plt.close(fig)
    else:
        logo_plotting_inputs = plot_many_motif_logos(logo_plotting_inputs)
    # Output
    if encode:
        return [motif_logo.utf8_plot for motif_logo in logo_plotting_inputs]


def plot_motif_stack(
    motif_stack: np.ndarray,
    alignment_rc: np.ndarray | None = None,
    alignment_h: np.ndarray | None = None,
    trim: bool | float | int = False,
    length: int | None = None,
    encode: bool = False,
    show: bool = False,
    save_loc: str | None = None,
    parallel: bool = True,
) -> str | None:
    """Plots a stack of motifs.

    Plots a stack of motifs by calling plot_many_motif_logos(). If alignment information
      is provided, the motifs are aligned accordingly. All motifs are plotted on the
      same figure. If show is True, the figure is shown.

    Args:
        motif_stack: A stack of motifs to be plotted. (N, L, 4)
        alignment_rc: A (N, ) forward/reverse complement alignment vector. If None, no
          alignment is performed.
        alignment_h: A (N, ) horizontal alignment vector. If None, no alignment is
          performed.
        trim: A bool or float/int indicating how the motifs should be trimmed when plotting.
        length: An int indicating the length of the motifs to be trimmed to, with the
          maximum importance. If None, no trimming is done.
        encode: A bool indicating whether to encode the figure as a UTF-8 string.
        show: Whether or not to show the heatmap with plt.show().
        save_loc: Where to save the motif plot to. If None, the motif plot is not saved.
        parallel: A bool indicating whether or not to parallelize the plotting of the motifs. 
    
    Returns:
        A UTF-8 encoded string of the figure if encode is True, else None.
    """
    # Check inputs
    if (motif_stack is None) or (len(motif_stack) == 0) or (np.all(motif_stack == 0)):
        return None
    if motif_stack.ndim == 2:
        motif_stack = motif_stack[np.newaxis, :]
    utils_motif.validate_motif_stack_standard(motif_stack)
    N, L, K = motif_stack.shape
    if alignment_rc is not None and not (
        isinstance(alignment_rc, np.ndarray) and alignment_rc.shape == (N,)
    ):
        raise TypeError(
            f"alignment_rc must be a vector that matches the length of the motif stack; \
            Current motif stack shape: {motif_stack.shape}, alignment_rc shape: {alignment_rc.shape}"
    )
    if alignment_h is not None and not (
        isinstance(alignment_h, np.ndarray) and alignment_h.shape == (N,)
    ):
        raise TypeError(
            f"alignment_h must be a vector that matches the length of the motif stack; \
            Current motif stack shape: {motif_stack.shape}, alignment_h shape: {alignment_h.shape}"
        )
    if (trim is not False) and (length is not None):
        raise ValueError("Cannot specify both trim and length.")
    # Adjust trim: Per stack, Per motif
    if (trim is not False) or (length is not None):
        trim_motif = False
        trim_stack = trim
        length_motif = None
        length_stack = length
    else:
        trim_motif = trim
        trim_stack = False
        length_motif = length
        length_stack = None
    # Defaults for alignment_rc and alignment_h
    if alignment_rc is None:
        alignment_rc = np.zeros(N).astype(bool)
    if alignment_h is None:
        alignment_h = np.zeros(N)
    # Create figure
    fig, axs = plt.subplots(N, figsize=(6, 2 * N))
    axs = np.atleast_1d(axs)
    # Prepare inputs
    motif_info_list = []
    for i, ax in enumerate(axs):
        motif_info_list.append(
            LogoPlottingInput(
                motif_stack[i],
                revcomp=alignment_rc[i],
                pos=alignment_h[i],
                trim=trim_motif,
                length=length_motif,
                encode=False,
                ax=ax,
            )
        )
    x_min = int(np.min(alignment_h))
    x_max = int(np.max(alignment_h)) + motif_stack.shape[1] - 1  # Inclusive bound
    for motif_info in motif_info_list:
        motif_info.set_bounds(x_min, x_max)
    # Adjust trim: Per stack
    if (trim_stack is not False or length_stack is not None):
        motifs_dfs = [motif_info.get_motif_df() for motif_info in motif_info_list]
        motifs_concat_df = pd.concat(motifs_dfs)
        motif_sum_abs_df = motifs_concat_df.abs().groupby(motifs_concat_df.index).sum()
        # Trim: as trim_motif(), per position importance vs. total importance
        if trim_stack is not False:
            if trim_stack is True:
                trim_stack = 1 / L  # Trim: True
            elif isinstance(trim_stack, (int, float)):
                pass  # Trim: Float/Int
            position_totals = motif_sum_abs_df.sum(axis=1)
            nonzero_mask = position_totals > (trim_stack * position_totals.sum())
            nonzero_idx = motif_sum_abs_df.index[nonzero_mask]
            if len(nonzero_idx) > 0:  # If everything is trimmed, keep the full bounds
                x_min = nonzero_idx.min()
                x_max = nonzero_idx.max()
        # Length:
        elif length_stack is not None:
            # Exactly length_stack positions of the aligned stack (x_min..x_max), not of one motif
            width = x_max - x_min + 1
            if length_stack > width:  # Pad both flanks (the extra one on the left)
                x_min -= (length_stack - width + 1) // 2
                x_max = x_min + length_stack - 1
            elif length_stack < width:  # The window with the most importance
                per_position_sums = (
                    motif_sum_abs_df.sum(axis=1)
                    .reindex(range(x_min, x_max + 1), fill_value=0)
                    .to_numpy()
                )
                window_totals = np.convolve(per_position_sums, np.ones(length_stack), 'valid')
                x_min += int(np.argmax(window_totals))  # Position -> x-axis label
                x_max = x_min + length_stack - 1
        for motif_info in motif_info_list:
            motif_info.set_bounds(x_min, x_max)
    # Plot
    if parallel:
        motif_info_list = plot_many_motif_logos(motif_info_list)
    else:
        for motif_info in motif_info_list:
            _plot_motif_logo(motif_info)
    # Determine if plots need to be transferred (ocurrs when parallel plotting)
    if motif_info_list[0].ax.figure != fig:
        # Create new figure
        new_fig = plt.figure(figsize=(6, 2 * N))
        for motif_info in motif_info_list:
            # Get variables
            motif_info_ax = motif_info.ax
            motif_info_figure = motif_info_ax.figure
            # Assign axis to new figure
            motif_info_ax.remove()
            motif_info_ax.figure = new_fig
            new_fig.add_axes(motif_info_ax)
            # Remove axis's figure
            plt.close(motif_info_figure)
        # Remove old figure
        plt.close(fig)
        fig = new_fig
        fig.tight_layout()
    # Output
    if save_loc is not None:
        fig.savefig(save_loc, bbox_inches="tight")
    if show:
        plt.show()
    if encode:
        return encode_figure_as_utf8(fig)  # Closes fig
    plt.close(fig)


def plot_motif_stacks(
    motifs_stack_list: list[np.ndarray],
    alignment_rc_list: list[np.ndarray] | None = None,
    alignment_h_list: list[np.ndarray] | None = None,
    trim: bool | float | int = False,
    length: int | None = None,
    encode: bool = False,
    save_locs: list[str] | None = None,
) -> list[str] | None:
    """Plots multiple stacks of motifs.

    Plots multiple stacks of motifs by calling plot_motif_stack() on each stack in
      motifs. If show is True, the figure is shown. If save_locs is not None, the motif
      stack plots are saved to the corresponding locations in save_locs.

    Args:
        motifs_stack_list: A list of stacks of motifs to be plotted. Each stack should have shape
          (N, L, 4).
        alignment_rc_list: A list of alignment_rc matrices corresponding to each motif stack.
        alignment_h_list: A list of alignment_h matrices corresponding to each motif stack.
        trim: A bool or float/int indicating how the motifs should be trimmed when
          plotting.
        length: An int indicating the length of the motifs to be trimmed to, with the
          maximum importance. If None, no trimming is done.
        encode: A bool indicating whether to encode the figure as a UTF-8 string.
        save_locs: A list of where to save the motif stack plots to. If None, the motif
          stack plots are not saved. If not None, must be the same length as motifs_stack_list.

    Returns:
        A list of UTF-8 encoded strings of the figures if encode is True, else None.
    """
    if save_locs is not None and len(save_locs) != len(motifs_stack_list):
        raise ValueError("The number of save locations must match the number of motif stacks.")

    # Pair each motif with its save location
    if alignment_rc_list is None:
        alignment_rc_list = [None] * len(motifs_stack_list)
    if alignment_h_list is None:
        alignment_h_list = [None] * len(motifs_stack_list)
    if save_locs is None:
        save_locs = [None] * len(motifs_stack_list)
    inputs = list(zip(motifs_stack_list, alignment_rc_list, alignment_h_list, save_locs))

    # Run
    num_processes = min(utils_config.get_max_cpus(), multiprocessing.cpu_count())
    if num_processes == 1 or len(inputs) == 1:
        utf8_images = [
            plot_motif_stack(
                motif_stack=motif_stack,
                alignment_rc=alignment_rc,
                alignment_h=alignment_h,
                trim=trim,
                length=length,
                encode=encode,
                show=False,
                save_loc=save_loc,
                parallel=False,
            )
            for motif_stack, alignment_rc, alignment_h, save_loc in inputs
        ]
    else:
        args = [
            (motif_stack, alignment_rc, alignment_h, trim, length, encode, False, save_loc, False)
            for motif_stack, alignment_rc, alignment_h, save_loc in inputs
        ]

        with multiprocessing.Pool(processes=num_processes) as p:
            utf8_images = p.starmap(plot_motif_stack, args)

    if encode:
        return utf8_images
    return None


def plot_many_motif_logos(
    motif_info_list: list[LogoPlottingInput],
) -> list[LogoPlottingInput]:
    """Plot the logos of multiple motifs.

    Calls plot_motif_logo() on each motif in motif_info_list and returns the updated
      list. Parallelizes the plotting if config.get_max_cpus() > 1.

    Args:
        motif_info_list: A list of LogoPlottingInput object specifying how each motif
          should be plotted.

    Returns:
        A list of LogoPlottingInput objects containing the plots of the motifs.
    """
    # Use Agg backend
    current_backend = matplotlib.get_backend()
    matplotlib.use("Agg")  # Use Agg backend
    # Determine the number of processes to use
    num_processes = min(
        utils_config.get_max_cpus(), multiprocessing.cpu_count()
    )  # don't use more CPUs than available
    # Plot
    if num_processes == 1 or len(motif_info_list) == 1:
        for motif_info in motif_info_list:
            _plot_motif_logo(motif_info)
    else:
        with multiprocessing.Pool(processes=num_processes) as p:
            motif_info_list = p.map(
                _plot_motif_logo, motif_info_list
            )  # Overwrite because map not pass by ref
    # Reset backend
    matplotlib.use(current_backend)
    # Return updated LogoPlottingInputs
    return motif_info_list


def encode_figure_as_utf8(fig: matplotlib.figure.Figure) -> str:
    """Encodes a figure as a UTF-8 string.

    Encodes a figure as a UTF-8 string and returns the string. The figure is saved as
      with bbox_inches="tight" (see _logo_bbox_inches()), as a palette PNG when that
      changes no pixel by more than _MAX_PALETTE_ERROR (see _palette_png()).

    Args:
        fig: A matplotlib.figure.Figure object.

    Returns:
        A UTF-8 encoded string of the figure.
    """
    buf = io.BytesIO()
    fig.savefig(
        buf,
        bbox_inches=_logo_bbox_inches(fig),
        format="png",
        pil_kwargs={"compress_level": 0},  # Re-encoded by _palette_png()
    )
    plt.close(fig)
    return base64.b64encode(_palette_png(buf.getvalue())).decode("utf-8")


def _logo_bbox_inches(fig: matplotlib.figure.Figure) -> Bbox | str:
    """The area bbox_inches="tight" saves for a logo figure, without its extra draw.

    Logos are axis-off axes whose artists are clipped to them, so the tight bbox is the
      union of the axes, padded by savefig.pad_inches. Any other figure gets "tight".
    """
    axes = [ax for ax in fig.axes if ax.get_visible()]
    if (not axes) or fig.texts or fig.legends or any(
        ax.axison
        or ax.texts
        or ax.get_legend() is not None
        or any(ax.get_title(loc) for loc in ("left", "center", "right"))
        for ax in axes
    ):
        return "tight"
    bbox = Bbox.union([ax.get_position().transformed(fig.transFigure) for ax in axes])
    return bbox.transformed(fig.dpi_scale_trans.inverted()).padded(
        matplotlib.rcParams["savefig.pad_inches"]
    )


_MAX_PALETTE_ERROR = 8  # Max change of any pixel channel (of 255) allowed by _palette_png()


def _palette_png(png: bytes) -> bytes:
    """Re-encodes an opaque PNG with a 256 color palette, to shrink embedded logos.

    Exact when the image has at most 256 colors (fast plotting). Otherwise (antialiased
      logomaker letters) the image is quantized, and kept as an RGB PNG if that would
      change any pixel channel by more than _MAX_PALETTE_ERROR. PNGs with transparency
      are only recompressed.
    """
    image = Image.open(io.BytesIO(png)).convert("RGBA")
    rgba = np.asarray(image)
    out = io.BytesIO()
    if not (rgba[..., 3] == 255).all():
        image.save(out, format="png")
        return out.getvalue()
    rgb = np.ascontiguousarray(rgba[..., :3])
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    colors, index = np.unique(packed, return_inverse=True)
    if len(colors) <= 256:  # Exact palette
        palette_image = Image.fromarray(index.reshape(packed.shape).astype(np.uint8))
        palette = np.stack([colors >> 16, (colors >> 8) & 255, colors & 255], axis=-1)
        palette_image.putpalette(palette.astype(np.uint8).ravel().tolist())  # L -> P
    else:
        palette_image = Image.fromarray(rgb).quantize(
            256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE
        )
        error = np.abs(np.asarray(palette_image.convert("RGB"), dtype=int) - rgb).max()
        if error > _MAX_PALETTE_ERROR:
            palette_image = Image.fromarray(rgb)
    palette_image.save(out, format="png")
    return out.getvalue()


############################
# OTHER PLOTTING FUNCTIONS #
############################
def plot_heatmap(
    data: np.ndarray,
    annot: bool = False,
    labels: list[str] | None = None,
    show: bool = False,
    save_loc: str | None = None,
):
    """Plot a heatmap.

    Creates a heatmap. Includes additional options to annotate/label the heatmap and
      optionally show and/or save the resulting plot.

    Args:
        data: A np.ndarray to plot a heatmap of.
        annot: Whether or not to annotate each cell of the heatmap with its value.
        labels: Labels for the rows/columns of the heatmap. If None, rows and columns
          are not annotated. If labels are provided, data is assumed to be square.
        show: Whether or not to show the heatmap with plt.show().
        save_loc: Where to save the heatmap to. If None, the heatmap is not saved.
    """
    if labels is None:
        df = pd.DataFrame(data)
    else:
        df = pd.DataFrame(data, index=labels, columns=labels)
    plt.figure(figsize=(10, 10))
    heatmap = sns.heatmap(df, annot=annot)
    # Save/show/close
    if save_loc is not None:
        heatmap.get_figure().savefig(save_loc)
    if show:
        plt.show()
    plt.close()


###################################
# PRIVATE LOGO PLOTTING FUNCTIONS #
###################################
def _plot_motif_logo(motif_info: LogoPlottingInput) -> LogoPlottingInput:
    """Plots the logo of a motif.

    Plots the logo of a motif as specified by a LogoPlottingInput object. If
      motif_info.ax is not None, the logo is plotted to that Axes object. If
      motif_info.encode is True, the plot is encoded as a UTF-8 string and stored in
      motif_info.utf8_plot. Returns the updated LogoPlottingInput object.

    Args:
        motif_info: A LogoPlottingInput object specifying how the motif should be
          plotted.

    Returns:
        A LogoPlottingInput object containing the plot of the motif.
    """
    # Get Axes
    if motif_info.ax is None:
        fig, ax = plt.subplots(figsize=(6, 2), facecolor=motif_info.bgcolor)
        plot_ax = ax
    else:
        plot_ax = motif_info.ax
        fig = plot_ax.figure
    # Plot
    motif_df = motif_info.get_motif_df()
    if motif_df is not None and not np.all(motif_info.motif == 0):
        # Only plot if motif is not all zeros
        if utils_config.get_fast_plotting():
            _plot_logo_on_axis_fast(motif_df, plot_ax)
        else:
            logo = logomaker.Logo(motif_df, ax=plot_ax)
    plot_ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    plot_ax.set_axis_off()
    # Encode image in UTF-8
    if motif_info.encode:
        motif_info.utf8_plot = encode_figure_as_utf8(fig)
    elif motif_info.ax is None:
        plt.close(fig)  # Figure was created here and is not returned
    # Return updated LogoPlottingInput
    return motif_info


def _plot_logo_on_axis_fast(motif_df: pd.DataFrame, ax: matplotlib.axes.Axes) -> None:
    """Plots a motif with rectangles.

    Fast custom code for plotting a motif with rectangles. This is faster than using
        logomaker.Logo().

    Args:
        motif_df: A pd.DataFrame of the motif.
        ax: A matplotlib.axes.Axes object to plot the motif on.
    """
    cols = motif_df.columns
    patches = []  # Drawn as one collection: adding ~600 patches one by one is slow
    max_y = 0
    min_y = 0
    for index, row in motif_df.iterrows():
        # Get order of nucleotides
        pos_nucleotides = []
        neg_nucleotides = []
        for c in cols:
            if row[c] > 0:
                pos_nucleotides.append((row[c], c))
            if row[c] < 0:
                neg_nucleotides.append((row[c], c))
        pos_nucleotides = sorted(pos_nucleotides)
        neg_nucleotides = sorted(neg_nucleotides, reverse=True)
        # Plot
        x = index - 0.5  # Between (index - 0.5, index + 0.5)
        # Plot pos nucleotides
        y = 0
        for n_height, n in pos_nucleotides:
            match (n):
                case "A":
                    _plot_a(x + 0.05, y, 0.9, n_height, patches)
                case "T":
                    _plot_t(x + 0.05, y, 0.9, n_height, patches)
                case "C":
                    _plot_c(x + 0.05, y, 0.9, n_height, patches)
                case "G":
                    _plot_g(x + 0.05, y, 0.9, n_height, patches)
                case _:
                    raise KeyError("Illegal nucleotide")
            y += n_height
        max_y = max(max_y, y)
        # Plot neg nucleotides
        y = 0
        for n_height, n in neg_nucleotides:
            match (n):
                case "A":
                    _plot_a(x + 0.05, y, 0.9, n_height, patches)
                case "T":
                    _plot_t(x + 0.05, y, 0.9, n_height, patches)
                case "C":
                    _plot_c(x + 0.05, y, 0.9, n_height, patches)
                case "G":
                    _plot_g(x + 0.05, y, 0.9, n_height, patches)
                case _:
                    raise KeyError("Illegal nucleotide")
            y += n_height
        min_y = min(min_y, y)
    collection = PatchCollection(patches, match_original=True)
    collection.set_linewidth(0)  # As the edgeless patches draw: pixel snapping depends on it
    ax.add_collection(collection, autolim=False)
    # Set xlim, ylim
    ax.set_xlim([min(motif_df.index) - 0.5, max(motif_df.index) + 0.5])
    ax.set_ylim([1.1 * min_y, 1.1 * max_y])


def _plot_a(x, y, width, height, patches) -> None:
    """Plots adenine."""
    dx = width / 4
    dy = height / 6
    # left
    patches.append(
        matplotlib.patches.Rectangle((x, y), dx, 5 * dy, facecolor="green", aa=False)
    )
    # right
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y), dx, 5 * dy, facecolor="green", aa=False
        )
    )
    # top
    patches.append(
        matplotlib.patches.Rectangle(
            (x + dx, y + 5 * dy), 2 * dx, dy, facecolor="green", aa=False
        )
    )
    patches.append(
        matplotlib.patches.Polygon(
            [[x, y + 5 * dy], [x + dx, y + 5 * dy], [x + dx, y + 6 * dy]],
            closed=False,
            facecolor="green",
            aa=False,
        )
    )
    patches.append(
        matplotlib.patches.Polygon(
            [
                [x + 4 * dx, y + 5 * dy],
                [x + 3 * dx, y + 5 * dy],
                [x + 3 * dx, y + 6 * dy],
            ],
            closed=False,
            facecolor="green",
            aa=False,
        )
    )
    # middle
    patches.append(
        matplotlib.patches.Rectangle(
            (x + dx, y + 3 * dy), 2 * dx, dy, facecolor="green", aa=False
        )
    )


def _plot_t(x, y, width, height, patches) -> None:
    """Plots thyamine."""
    dx = width / 8
    dy = height / 6
    # top
    patches.append(
        matplotlib.patches.Rectangle(
            (x, y + 5 * dy), 8 * dx, dy, facecolor="red", aa=False
        )
    )
    # middle
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y), 2 * dx, 5 * dy, facecolor="red", aa=False
        )
    )


def _plot_c(x, y, width, height, patches) -> None:
    """Plots cytosine."""
    dx = width / 4
    dy = height / 6
    # right bottom lip
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y + dy), dx, dy, facecolor="mediumblue", aa=False
        )
    )
    # right top lip
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y + 4 * dy), dx, dy, facecolor="mediumblue", aa=False
        )
    )
    # left
    patches.append(
        matplotlib.patches.Rectangle(
            (x, y + dy), dx, 4 * dy, facecolor="mediumblue", aa=False
        )
    )
    # bottom
    patches.append(
        matplotlib.patches.Polygon(
            [[x, y + dy], [x + 4 * dx, y + dy], [x + 3 * dx, y], [x + dx, y]],
            closed=False,
            facecolor="mediumblue",
            aa=False,
        )
    )
    # ax.add_patch(matplotlib.patches.Rectangle((x+dx, y), 2*dx, dy, facecolor="mediumblue", aa=False)) # bottom
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x, y + dy], [x+dx, y + dy], [x+dx, y]],
    #     closed=False,
    #     facecolor="mediumblue",
    #     aa=False
    # ))
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x+4*dx, y+dy], [x+3*dx, y+dy], [x+3*dx, y]],
    #     closed=False,
    #     facecolor="mediumblue",
    #     aa=False
    # ))
    # top
    patches.append(
        matplotlib.patches.Polygon(
            [
                [x, y + 5 * dy],
                [x + 4 * dx, y + 5 * dy],
                [x + 3 * dx, y + 6 * dy],
                [x + dx, y + 6 * dy],
            ],
            closed=False,
            facecolor="mediumblue",
            aa=False,
        )
    )
    # ax.add_patch(matplotlib.patches.Rectangle((x+dx, y+5*dy), 2*dx, dy, facecolor="mediumblue", aa=False)) # top
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x, y + 5*dy], [x + dx, y + 5*dy], [x + dx, y + 6*dy]],
    #     closed=False,
    #     facecolor="mediumblue",
    #     aa=False
    # ))
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x+4*dx, y + 5*dy], [x + 3*dx, y + 5*dy], [x + 3*dx, y + 6*dy]],
    #     closed=False,
    #     facecolor="mediumblue",
    #     aa=False
    # ))
    return


def _plot_g(x, y, width, height, patches) -> None:
    """Plots guanine."""
    dx = width / 4
    dy = height / 6
    # right bottom lip
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y + dy), dx, dy, facecolor="orange", aa=False
        )
    )
    # right top lip
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 3 * dx, y + 4 * dy), dx, dy, facecolor="orange", aa=False
        )
    )
    # left
    patches.append(
        matplotlib.patches.Rectangle(
            (x, y + dy), dx, 4 * dy, facecolor="orange", aa=False
        )
    )
    # G line
    patches.append(
        matplotlib.patches.Rectangle(
            (x + 2 * dx, y + 2 * dy), 2 * dx, dy, facecolor="orange", aa=False
        )
    )
    # bottom
    patches.append(
        matplotlib.patches.Polygon(
            [[x, y + dy], [x + 4 * dx, y + dy], [x + 3 * dx, y], [x + dx, y]],
            closed=False,
            facecolor="orange",
            aa=False,
        )
    )
    # ax.add_patch(matplotlib.patches.Rectangle((x+dx, y), 2*dx, dy, facecolor="orange", aa=False)) # bottom
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x, y + dy], [x+dx, y + dy], [x+dx, y]],
    #     closed=False,
    #     facecolor="orange",
    #     aa=False
    # ))
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x+4*dx, y+dy], [x+3*dx, y+dy], [x+3*dx, y]],
    #     closed=False,
    #     facecolor="orange",
    #     aa=False
    # ))
    # top
    patches.append(
        matplotlib.patches.Polygon(
            [
                [x, y + 5 * dy],
                [x + 4 * dx, y + 5 * dy],
                [x + 3 * dx, y + 6 * dy],
                [x + dx, y + 6 * dy],
            ],
            closed=False,
            facecolor="orange",
            aa=False,
        )
    )
    # ax.add_patch(matplotlib.patches.Rectangle((x+dx, y+5*dy), 2*dx, dy, facecolor="orange", aa=False)) # top
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x, y + 5*dy], [x + dx, y + 5*dy], [x + dx, y + 6*dy]],
    #     closed=False,
    #     facecolor="orange",
    #     aa=False
    # ))
    # ax.add_patch(matplotlib.patches.Polygon(
    #     [[x+4*dx, y + 5*dy], [x + 3*dx, y + 5*dy], [x + 3*dx, y + 6*dy]],
    #     closed=False,
    #     facecolor="orange",
    #     aa=False
    # ))
    return


def _transfer_axis_content(source_ax, target_ax):
    """
    Transfer all content from source_ax to target_ax
    """
    # Transfer patches (rectangles, polygons, etc)
    for patch in source_ax.patches[
        :
    ]:  # Use [:] to make a copy since we'll modify the list
        patch_type = type(patch)

        # Get general properties that apply to most patches
        props = {
            "alpha": patch.get_alpha(),
            "facecolor": patch.get_facecolor(),
            "edgecolor": patch.get_edgecolor(),
            "linewidth": patch.get_linewidth(),
            "linestyle": patch.get_linestyle(),
            "zorder": patch.get_zorder(),
            "aa": getattr(patch, "_antialiased", False),  # Your patches use aa=False
        }

        # Filter out None properties
        props = {k: v for k, v in props.items() if v is not None}

        # Handle specific patch types
        if isinstance(patch, matplotlib.patches.Rectangle):
            xy = patch.get_xy()
            width = patch.get_width()
            height = patch.get_height()
            new_patch = matplotlib.patches.Rectangle(xy, width, height, **props)

        elif isinstance(patch, matplotlib.patches.Polygon):
            vertices = patch.get_xy()
            closed = patch.get_closed()
            new_patch = matplotlib.patches.Polygon(vertices, closed=closed, **props)

        # Add other patch types as needed
        else:
            print(f"Warning: Patch type {patch_type} not handled")
            continue

        target_ax.add_patch(new_patch)

    # Transfer lines
    for line in source_ax.lines[:]:
        target_ax.plot(
            line.get_xdata(),
            line.get_ydata(),
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            marker=line.get_marker(),
            markersize=line.get_markersize(),
            alpha=line.get_alpha(),
            zorder=line.get_zorder(),
        )

    # Transfer text elements
    for text in source_ax.texts[:]:
        target_ax.text(
            text.get_position()[0],
            text.get_position()[1],
            text.get_text(),
            fontsize=text.get_fontsize(),
            color=text.get_color(),
            ha=text.get_ha(),
            va=text.get_va(),
            alpha=text.get_alpha(),
            rotation=text.get_rotation(),
            zorder=text.get_zorder(),
        )

    # Transfer collections (like scatter plots)
    for collection in source_ax.collections[:]:
        # This is a bit complex as collections can vary
        # Possible to add more specific handling based on your needs
        target_ax.add_collection(collection.copy())

    # Transfer images
    for image in source_ax.images[:]:
        target_ax.imshow(
            image.get_array(),
            extent=image.get_extent(),
            alpha=image.get_alpha(),
            zorder=image.get_zorder(),
        )

    # Copy axis limits and settings
    target_ax.set_xlim(source_ax.get_xlim())
    target_ax.set_ylim(source_ax.get_ylim())
    target_ax.set_xscale(source_ax.get_xscale())
    target_ax.set_yscale(source_ax.get_yscale())

    # Copy visibility settings for spines
    for spine in source_ax.spines:
        target_ax.spines[spine].set_visible(source_ax.spines[spine].get_visible())

    # Copy axis visibility
    if not source_ax.axison:
        target_ax.set_axis_off()

    # Make sure changes are reflected
    target_ax.figure.canvas.draw_idle()

    return target_ax
