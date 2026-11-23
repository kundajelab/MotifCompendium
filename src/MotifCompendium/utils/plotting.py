import base64
import io
import multiprocessing

import logomaker
import matplotlib
from matplotlib.collections import PatchCollection
import matplotlib.pyplot as plt
import matplotlib.style as mplstyle
from matplotlib.transforms import Bbox

mplstyle.use("fast")
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns

import MotifCompendium.utils.config as utils_config
import MotifCompendium.utils.motif as utils_motif


################
# LOGO OPTIONS #
################
_TRIM_FORMS = "None, ('trim', <bool or number in [0, 1]>) or ('length', <int>)"

LOGO_PLOTTING_KWS = ("ic_scale", "trim", "bgcolor")
"""The keys that logo_plotting_kws (MotifCompendium.add_logos() and others) can have."""


def validate_trim(
    trim: tuple[str, bool | float | int] | None, name: str = "trim"
) -> tuple[str, bool | float | int] | None:
    """Validates how a logo is trimmed, and returns it as it is applied.

    A logo trim is one of:

    - None: No trimming.
    - ("trim", value): The flanks are trimmed with utils_motif.trim_motif(). value is
      False (no trimming, as None), True (the standard threshold of 1/L) or a number in
      [0, 1], the threshold itself: at 0, only zero positions are trimmed, and at 1, all
      positions would be trimmed.
    - ("length", n): The motif is resized to n positions with utils_motif.resize_motif()
      (the window of length n with the maximum importance, or zero padding). n is a
      positive int.

    Args:
        trim: The logo trim.
        name: The name of the argument, for the error messages.

    Returns:
        None if the logo is not trimmed (None or ("trim", False)), ("trim", value) with
          value True or a number, or ("length", n) with n an int.

    Raises:
        TypeError: If trim is neither None nor a tuple (e.g. a bare True, 0.1 or 30).
        ValueError: If trim is a tuple that is not one of the forms above.

    Example:
        >>> validate_trim(("trim", True))
        ('trim', True)
        >>> validate_trim(("trim", False)) is None
        True
    """
    if trim is None:
        return None
    if not isinstance(trim, tuple):
        raise TypeError(
            f"{name} must be {_TRIM_FORMS}, e.g. ('trim', True) or ('length', 30);"
            f" got {trim!r}."
        )
    if len(trim) == 2 and trim[0] == "trim":
        value = trim[1]
        if isinstance(value, (bool, np.bool_)):
            return ("trim", True) if value else None
        if isinstance(value, (int, float, np.integer, np.floating)) and 0 <= value <= 1:
            return ("trim", value)
    elif len(trim) == 2 and trim[0] == "length":
        value = trim[1]
        if (
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            and value > 0
        ):
            return ("length", int(value))
    raise ValueError(f"{name} must be {_TRIM_FORMS}; got {trim!r}.")


def validate_logo_plotting_kws(logo_plotting_kws: dict) -> dict:
    """Validates logo_plotting_kws, the logo options of MotifCompendium methods.

    Args:
        logo_plotting_kws: A dictionary with any of the keys in LOGO_PLOTTING_KWS:

          - "ic_scale": A bool, whether or not the motifs are IC scaled when plotting.
          - "trim": How the logos are trimmed (see validate_trim()).
          - "bgcolor": A str, the background color of the logos.

    Returns:
        A dictionary of the given keys and values, with "trim" as validate_trim()
          returns it. It can be passed as keyword arguments to plot_motifs() and
          plot_motif_stacks().

    Raises:
        TypeError: If logo_plotting_kws is not a dictionary, or a value has the wrong
          type.
        ValueError: If a key is not in LOGO_PLOTTING_KWS (such as "length", which is
          now "trim": ("length", n)), or "trim" is a wrong tuple.
    """
    if not isinstance(logo_plotting_kws, dict):
        raise TypeError("logo_plotting_kws must be a dictionary.")
    unknown = [k for k in logo_plotting_kws if k not in LOGO_PLOTTING_KWS]
    if "length" in unknown:
        raise ValueError(
            "logo_plotting_kws has no 'length' key: use"
            f" {{'trim': ('length', {logo_plotting_kws['length']!r})}}."
        )
    if unknown:
        raise ValueError(
            f"logo_plotting_kws has unknown keys {unknown}; the allowed keys are"
            f" {list(LOGO_PLOTTING_KWS)}."
        )
    logo_plotting_kws = dict(logo_plotting_kws)
    if "ic_scale" in logo_plotting_kws and not isinstance(
        logo_plotting_kws["ic_scale"], bool
    ):
        raise TypeError("logo_plotting_kws['ic_scale'] must be a boolean.")
    if "bgcolor" in logo_plotting_kws and not isinstance(
        logo_plotting_kws["bgcolor"], str
    ):
        raise TypeError("logo_plotting_kws['bgcolor'] must be a string.")
    if "trim" in logo_plotting_kws:
        logo_plotting_kws["trim"] = validate_trim(
            logo_plotting_kws["trim"], "logo_plotting_kws['trim']"
        )
    return logo_plotting_kws


#######################
# LOGO PLOTTING INPUT #
#######################
class LogoPlottingInput:
    """An object for storing inputs and outputs for plotting the logo of a motif.

    The LogoPlottingInput object is intended to the input to logo plotting functions.
      The .get_motif_df() method produces a pd.DataFrame that can be passed to
      logomaker.

    Attributes:
        motif: A np.ndarray of shape (L, 4) representing the motif that needs to be
          plotted.
        ic_scale: A boolean indicating whether or not the motif should be IC scaled when
          plotting.
        revcomp: A boolean indicating whether or not the motif needs to be reverse
          complemented.
        pos: An int representing the position of the motif (shifted after reverse
          complement).
        xmin: An int representing the minimum value of the x-axis in the logo plot.
        xmax: An int representing the maximum value of the x-axis in the logo plot.
        trim: How the motif should be trimmed when plotting, as validate_trim() returns
          it: None (no trimming), ("trim", value) to trim the flanks (value True for the
          standard threshold of 1/L, or a threshold in [0, 1]: at 0, only zero positions
          are trimmed and at 1, all positions would be trimmed), or ("length", n) to
          resize the motif to n positions with utils_motif.resize_motif() (the most
          important window, or zero padding). If trim is not None, then the motif is
          not repositioned or reindexed.
        bgcolor: A str representing the background color of the logo.
        encode: A bool representing whether the plot should be encoded as a UTF-8
          string.
        utf8_plot: A str representing the UTF-8 encoded plot of the motif.
        ax: A matplotlib.axes.Axes object representing the axes of the plot.
        name: A str representing the name of the motif. Not plotted.
    """

    def __init__(
        self,
        motif: np.ndarray,
        ic_scale: bool = False,
        revcomp: bool = False,
        pos: int = 0,
        trim: tuple[str, bool | float | int] | None = None,
        bgcolor: str = "white",
        encode: bool = True,
        ax: matplotlib.axes.Axes | None = None,
        name: str = "motif",
    ) -> None:
        """LogoPlottingInput constructor.

        This constructor takes in a motif and additional formatting arguments.

        Args:
            motif: A np.ndarray that is assigned to self.motifs.
            ic_scale: A bool that is assigned to self.ic_scale.
            revcomp: A bool that is assigned to self.revcomp.
            pos: An int that is assigned to self.pos.
            trim: None, ("trim", value) or ("length", n) (see validate_trim()), assigned
              to self.trim as validate_trim() returns it.
            bgcolor: A str that is assigned to self.bgcolor.
            encode: A bool that is assigned to self.encode.
            ax: A matplotlib.axes.Axes object that is assigned to self.ax.
            name: A str that is assigned to self.name.

        Raises:
            TypeError: If an argument has the wrong type (e.g. a bare trim=True instead
              of trim=("trim", True)).
            ValueError: If trim is a tuple that validate_trim() does not accept.
        """
        # Validate inputs
        utils_motif.validate_single_motif(motif)
        if not isinstance(ic_scale, bool):
            raise TypeError("ic_scale must be a boolean.")
        # Not adding checks for revcomp and pos
        trim = validate_trim(trim)
        if not isinstance(bgcolor, str):
            raise TypeError("bgcolor must be a string.")
        if not isinstance(encode, bool):
            raise TypeError("encode must be a boolean.")
        if not (ax is None or isinstance(ax, matplotlib.axes.Axes)):
            raise TypeError("ax must be a matplotlib.axes.Axes object or None.")
        if not isinstance(name, str):
            raise TypeError("name must be a string.")
        # Motif
        self.motif = motif
        self.ic_scale = ic_scale
        self.revcomp = revcomp
        self.pos = pos
        self.xmin = 0
        self.xmax = motif.shape[0] - 1
        # Display options
        self.trim = trim
        self.bgcolor = bgcolor
        # Saving
        self.encode = encode
        self.utf8_plot = ""
        # Figure options
        self.ax = ax
        # Other
        self.name = name

    def set_bounds(self, xmin: int, xmax: int) -> None:
        """Sets the bounds of the x-axis for the motif."""
        self.xmin = xmin
        self.xmax = xmax

    def get_motif_df(self) -> pd.DataFrame:
        """Returns a pd.DataFrame of the motif that can be passed to logomaker."""
        # If motif is all zeros, return None
        if np.all(self.motif == 0):
            return None
        motif_to_plot = self.motif.copy()
        # Transform motif representation
        if self.ic_scale:
            motif_to_plot = utils_motif.ic_scale(motif_to_plot)
        # Trim or resize motif if needed (in the forward orientation, so that the
        # reverse complement shows the same positions)
        if self.trim is not None:
            kind, value = self.trim
            if kind == "trim":
                threshold = 1 / motif_to_plot.shape[0] if value is True else value
                motif_to_plot = utils_motif.trim_motif(motif_to_plot, threshold)
            else:  # "length"
                motif_to_plot = utils_motif.resize_motif(motif_to_plot, value)
        # If trimming deletes motif, return None
        if motif_to_plot is None:
            return None
        # Reverse complement
        if self.revcomp:
            motif_to_plot = utils_motif.reverse_complement(motif_to_plot)
        # Create df
        motif_df = utils_motif.motif_to_df(motif_to_plot)
        # If any trimming or resizing happened, don't reposition or index
        if self.trim is not None:
            return motif_df
        # Shift and set bounds
        motif_df.index += self.pos
        return motif_df.reindex(range(self.xmin, self.xmax + 1), fill_value=0)


###########################
# LOGO PLOTTING FUNCTIONS #
###########################
def plot_motif(
    motif: np.ndarray,
    trim: tuple[str, bool | float | int] | None = None,
    encode: bool = False,
    show: bool = False,
    save_loc: str | None = None,
    *,
    ic_scale: bool = False,
    bgcolor: str = "white",
) -> str | None:
    """Plots a single motif.

    Args:
        motif: A np.ndarray of shape (L, 4) representing the motif to be plotted.
        trim: How the motif should be trimmed when plotting: None (no trimming),
          ("trim", value) or ("length", n) (see validate_trim()).
        encode: Whether to return the figure as a UTF-8 encoded PNG string.
        show: Whether or not to show the motif plot with plt.show().
        save_loc: Where to save the motif plot to. If None, the motif plot is not saved.
        ic_scale: Whether or not the motif should be IC scaled when plotting.
        bgcolor: The background color of the logo.

    Returns:
        The UTF-8 encoded figure if encode is True, else None.

    Example:
        >>> plot_motif(motif, ("trim", True), show=True)
    """
    # Check inputs
    motif_logo = LogoPlottingInput(
        motif, ic_scale=ic_scale, trim=trim, bgcolor=bgcolor, encode=False
    )
    # Plot
    fig, motif_logo.ax = plt.subplots(figsize=(6, 2), facecolor=bgcolor)
    _plot_motif_logo(motif_logo)
    # Output
    return _finish_figure(fig, show, save_loc, encode)


def plot_motifs(
    motifs: np.ndarray,
    trim: tuple[str, bool | float | int] | None = None,
    encode: bool = False,
    save_locs: list[str] | None = None,
    *,
    ic_scale: bool = False,
    bgcolor: str = "white",
) -> list[str] | None:
    """Plots the logos of multiple motifs, one figure per motif.

    The logos are plotted with plot_many_motif_logos() (in parallel if
    utils_config.get_max_cpus() > 1), or serially when they are saved to files.

    Args:
        motifs: A (N, L, 4) stack of motifs to be plotted.
        trim: How each motif should be trimmed when plotting: None (no trimming),
          ("trim", value) or ("length", n) (see validate_trim()).
        encode: Whether to return the figures as UTF-8 encoded PNG strings.
        save_locs: Where to save each motif plot. If None, the plots are not saved. If
          not None, it must have one location per motif.
        ic_scale: Whether or not the motifs should be IC scaled when plotting.
        bgcolor: The background color of the logos.

    Returns:
        A list of UTF-8 encoded figures if encode is True, else None.
    """
    utils_motif.validate_motif_stack(motifs)
    if save_locs is not None and len(save_locs) != len(motifs):
        raise ValueError(
            "The number of save locations must match the number of motifs."
        )
    trim = validate_trim(trim)
    # Prepare plotting
    logo_plotting_inputs = [
        LogoPlottingInput(
            m, ic_scale=ic_scale, trim=trim, bgcolor=bgcolor, encode=encode
        )
        for m in motifs
    ]
    # Plot (saving needs each figure, so plot those serially on figures kept here)
    if save_locs is not None:
        for motif_logo, save_loc in zip(logo_plotting_inputs, save_locs):
            fig, motif_logo.ax = plt.subplots(
                figsize=(6, 2), facecolor=motif_logo.bgcolor
            )
            motif_logo.encode = False
            _plot_motif_logo(motif_logo)
            fig.savefig(save_loc, bbox_inches="tight")
            if encode:
                motif_logo.utf8_plot = encode_figure_as_utf8(fig)  # Closes fig
            plt.close(fig)
            motif_logo.ax = None
    else:
        logo_plotting_inputs = plot_many_motif_logos(logo_plotting_inputs)
    # Output
    if encode:
        return [motif_logo.utf8_plot for motif_logo in logo_plotting_inputs]
    return None


def plot_motif_stack(
    motif_stack: np.ndarray,
    alignment_rc: np.ndarray | None = None,
    alignment_h: np.ndarray | None = None,
    trim: tuple[str, bool | float | int] | None = None,
    encode: bool = False,
    show: bool = False,
    save_loc: str | None = None,
    parallel: bool = True,
    *,
    ic_scale: bool = False,
    bgcolor: str = "white",
) -> str | None:
    """Plots a stack of motifs.

    Plots a stack of motifs by calling plot_many_motif_logos(). If alignment information
    is provided, the motifs are aligned accordingly. All motifs are plotted on the same
    figure. If show is True, the figure is shown.

    Args:
        motif_stack: A (N, L, 4) stack of motifs to be plotted (or a single (L, 4) motif).
        alignment_rc: A (N, ) forward/reverse complement alignment vector. If None, no
          alignment is performed.
        alignment_h: A (N, ) horizontal alignment vector. If None, no alignment is
          performed.
        trim: How the whole stack should be trimmed (see validate_trim()), on the
          per-position importance summed over all motifs: None (no trimming);
          ("trim", value), value True for a 1/L threshold or a threshold in [0, 1]:
          positions whose summed importance is at most value times the total are trimmed
          from the flanks of the stack (if everything would be trimmed, the full bounds
          are kept); or ("length", n): the stack is shown with n positions, the window
          with the most summed importance, or zero-padded flanks.
        encode: Whether to return the figure as a UTF-8 encoded PNG string.
        show: Whether or not to show the motif plot with plt.show().
        save_loc: Where to save the motif plot to. If None, the motif plot is not saved.
        parallel: Whether to plot the motifs with plot_many_motif_logos() (in parallel if
          utils_config.get_max_cpus() > 1) or serially.
        ic_scale: Whether or not the motifs should be IC scaled when plotting.
        bgcolor: The background color of the figure.

    Returns:
        The UTF-8 encoded figure if encode is True, else None. None (and nothing saved)
          for an empty or all-zero stack.
    """
    # Check inputs
    trim = validate_trim(trim)
    if not isinstance(ic_scale, bool):
        raise TypeError("ic_scale must be a boolean.")
    if not isinstance(bgcolor, str):
        raise TypeError("bgcolor must be a string.")
    if motif_stack is None or len(motif_stack) == 0 or np.all(motif_stack == 0):
        return None
    if isinstance(motif_stack, np.ndarray) and motif_stack.ndim == 2:
        motif_stack = motif_stack[np.newaxis, :, :]
    utils_motif.validate_motif_stack(motif_stack)
    N, L, _ = motif_stack.shape
    if alignment_rc is not None and not (
        isinstance(alignment_rc, np.ndarray) and alignment_rc.shape == (N,)
    ):
        raise TypeError(
            "alignment_rc must be a vector whose length matches that of the motif stack."
        )
    if alignment_h is not None and not (
        isinstance(alignment_h, np.ndarray) and alignment_h.shape == (N,)
    ):
        raise TypeError(
            "alignment_h must be a vector whose length matches that of the motif stack."
        )
    # Defaults for alignment_rc and alignment_h
    if alignment_rc is None:
        alignment_rc = np.zeros(N).astype(bool)
    if alignment_h is None:
        alignment_h = np.zeros(N)
    # Create figure
    fig, axs = plt.subplots(N, figsize=(6, 2 * N), facecolor=bgcolor)
    axs = np.atleast_1d(axs)
    # Prepare inputs (trim applies to the whole stack, not to each motif)
    motif_info_list = []
    for i, ax in enumerate(axs):
        motif_info_list.append(
            LogoPlottingInput(
                motif_stack[i],
                revcomp=alignment_rc[i],
                ic_scale=ic_scale,
                pos=alignment_h[i],
                bgcolor=bgcolor,
                encode=False,
                ax=ax,
            )
        )
    x_min = int(np.min(alignment_h))
    x_max = int(np.max(alignment_h)) + L - 1  # Inclusive bound
    for motif_info in motif_info_list:
        motif_info.set_bounds(x_min, x_max)
    # Stack trimming / resizing, on the per-position importance summed over motifs
    if trim is not None:
        kind, value = trim
        motif_dfs = [motif_info.get_motif_df() for motif_info in motif_info_list]
        motif_dfs = [df for df in motif_dfs if df is not None]  # All-zero motifs
        if len(motif_dfs) > 0:
            motifs_concat_df = pd.concat(motif_dfs)
            position_totals = (
                motifs_concat_df.abs().groupby(motifs_concat_df.index).sum().sum(axis=1)
            )
            position_totals = position_totals.reindex(
                range(x_min, x_max + 1), fill_value=0
            )
            if kind == "trim":
                # As trim_motif(): position importance vs. the total importance
                trim_threshold = 1 / L if value is True else value
                keep_idx = position_totals.index[
                    position_totals > trim_threshold * position_totals.sum()
                ]
                if len(keep_idx) > 0:  # If everything is trimmed, keep the full bounds
                    x_min, x_max = int(keep_idx.min()), int(keep_idx.max())
            else:  # "length"
                length = value
                width = x_max - x_min + 1
                if length > width:  # Pad both flanks
                    x_min -= (length - width + 1) // 2
                    x_max = x_min + length - 1
                elif length < width:  # The most important window
                    window_totals = np.convolve(
                        position_totals.to_numpy(), np.ones(length), "valid"
                    )
                    x_min = int(position_totals.index[int(np.argmax(window_totals))])
                    x_max = x_min + length - 1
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
        new_fig = plt.figure(figsize=(6, 2 * N), facecolor=bgcolor)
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
    return _finish_figure(fig, show, save_loc, encode)


def plot_motif_stacks(
    motifs_stack_list: list[np.ndarray],
    alignment_rc_list: list[np.ndarray] | None = None,
    alignment_h_list: list[np.ndarray] | None = None,
    trim: tuple[str, bool | float | int] | None = None,
    encode: bool = False,
    save_locs: list[str] | None = None,
    *,
    ic_scale: bool = False,
    bgcolor: str = "white",
) -> list[str | None] | None:
    """Plots multiple stacks of motifs, one figure per stack.

    Calls plot_motif_stack() on each stack, in parallel over stacks if
    utils_config.get_max_cpus() > 1.

    Args:
        motifs_stack_list: A list of motif stacks, each of shape (N_i, L, 4).
        alignment_rc_list: A list of alignment_rc vectors, one per stack, or None.
        alignment_h_list: A list of alignment_h vectors, one per stack, or None.
        trim: How each stack should be trimmed: None (no trimming), ("trim", value) or
          ("length", n) (see plot_motif_stack()).
        encode: Whether to return the figures as UTF-8 encoded PNG strings.
        save_locs: Where to save each stack plot. If None, the plots are not saved. If
          not None, it must have one location per stack.
        ic_scale: Whether or not the motifs should be IC scaled when plotting.
        bgcolor: The background color of the figures.

    Returns:
        A list of UTF-8 encoded figures (None for an empty stack) if encode is True, else
          None.
    """
    trim = validate_trim(trim)
    n = len(motifs_stack_list)
    for name, values in [
        ("alignment_rc_list", alignment_rc_list),
        ("alignment_h_list", alignment_h_list),
        ("save_locs", save_locs),
    ]:
        if values is not None and len(values) != n:
            raise ValueError(f"{name} must have one entry per motif stack.")
    alignment_rc_list = [None] * n if alignment_rc_list is None else alignment_rc_list
    alignment_h_list = [None] * n if alignment_h_list is None else alignment_h_list
    save_locs = [None] * n if save_locs is None else save_locs
    payloads = [
        dict(
            motif_stack=motif_stack,
            alignment_rc=alignment_rc,
            alignment_h=alignment_h,
            trim=trim,
            encode=encode,
            show=False,
            save_loc=save_loc,
            parallel=False,
            ic_scale=ic_scale,
            bgcolor=bgcolor,
        )
        for motif_stack, alignment_rc, alignment_h, save_loc in zip(
            motifs_stack_list, alignment_rc_list, alignment_h_list, save_locs
        )
    ]
    # Run
    num_processes = min(utils_config.get_max_cpus(), multiprocessing.cpu_count())
    if num_processes == 1 or len(payloads) <= 1:
        utf8_images = [_plot_motif_stack_kwargs(payload) for payload in payloads]
    else:
        current_backend = matplotlib.get_backend()
        matplotlib.use("Agg")
        with multiprocessing.Pool(processes=num_processes) as p:
            utf8_images = p.map(_plot_motif_stack_kwargs, payloads)
        matplotlib.use(current_backend)
    if encode:
        return utf8_images
    return None


def plot_many_motif_logos(
    motif_info_list: list[LogoPlottingInput],
) -> list[LogoPlottingInput]:
    """Plot the logos of multiple motifs.

    Calls plot_motif_logo() on each motif in motif_info_list and returns the updated
    list. Parallelizes the plotting if utils_config.get_max_cpus() > 1.

    Args:
        motif_info_list: A list of LogoPlottingInput object specifying how each motif
          should be plotted.

    Returns:
        A list of updated LogoPlottingInput objects that optionally contain the UTF-8
          encoded plot of the motif.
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
    """Produces a UTF-8 string representation of a figure, and closes the figure.

    The figure is saved as with bbox_inches="tight" (see _logo_bbox_inches()), as a
    palette PNG when that changes no pixel channel by more than _MAX_PALETTE_ERROR (see
    _palette_png()).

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


def _finish_figure(
    fig: matplotlib.figure.Figure, show: bool, save_loc: str | None, encode: bool
) -> str | None:
    """Saves, shows, and encodes a figure, then closes it unless it is left on screen."""
    if save_loc is not None:
        fig.savefig(save_loc, bbox_inches="tight")
    if show:
        plt.show()
    if encode:
        return encode_figure_as_utf8(fig)  # Closes fig
    if not (show and plt.isinteractive()):  # Keep figures shown in interactive mode
        plt.close(fig)
    return None


def _plot_motif_stack_kwargs(kwargs: dict) -> str | None:
    """plot_motif_stack() on a dict of arguments (for multiprocessing)."""
    return plot_motif_stack(**kwargs)


def _logo_bbox_inches(fig: matplotlib.figure.Figure) -> Bbox | str:
    """The area bbox_inches="tight" saves for a logo figure, without its extra draw.

    Logos are axis-off axes whose artists are clipped to them, so the tight bbox is the
    union of the axes, padded by savefig.pad_inches. Any other figure gets "tight".
    """
    axes = [ax for ax in fig.axes if ax.get_visible()]
    if (
        (not axes)
        or fig.texts
        or fig.legends
        or any(
            ax.axison
            or ax.texts
            or ax.get_legend() is not None
            or any(ax.get_title(loc) for loc in ("left", "center", "right"))
            for ax in axes
        )
    ):
        return "tight"
    bbox = Bbox.union([ax.get_position().transformed(fig.transFigure) for ax in axes])
    return bbox.transformed(fig.dpi_scale_trans.inverted()).padded(
        matplotlib.rcParams["savefig.pad_inches"]
    )


_MAX_PALETTE_ERROR = (
    8  # Max change of any pixel channel (of 255) allowed by _palette_png()
)


def _palette_png(png: bytes) -> bytes:
    """Re-encodes an opaque PNG with a 256 color palette, to shrink embedded logos.

    Exact when the image has at most 256 colors (fast plotting). Otherwise (antialiased
    logomaker letters) the image is quantized, and kept as an RGB PNG if that would
    change any pixel channel by more than _MAX_PALETTE_ERROR. PNGs with transparency are
    only recompressed.
    """
    image = Image.open(io.BytesIO(png)).convert("RGBA")
    rgba = np.asarray(image)
    out = io.BytesIO()
    if not (rgba[..., 3] == 255).all():
        image.save(out, format="png")
        return out.getvalue()
    rgb = np.ascontiguousarray(rgba[..., :3])
    packed = (
        (rgb[..., 0].astype(np.uint32) << 16)
        | (rgb[..., 1].astype(np.uint32) << 8)
        | rgb[..., 2]
    )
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
) -> None:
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
    motif_info.utf8_plot. Returns the updated LogoPlottingInput object. A motif with
    nothing to plot (all zeros, or everything trimmed) gives a blank logo.

    Args:
        motif_info: A LogoPlottingInput object specifying how the motif should be
          plotted.

    Returns:
        An updated instance of the input LogoPlottingInput object that optionally
          contains the UTF-8 encoded plot of the motif.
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
    if motif_df is not None:
        # Only plot motif_df if not None (handles all 0 case already)
        if utils_config.get_fast_plotting():
            _plot_logo_on_axis_fast(motif_df, plot_ax)
        else:
            logo = logomaker.Logo(motif_df, ax=plot_ax)
    plot_ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    plot_ax.set_axis_off()
    # Encode image in UTF-8
    if motif_info.encode:
        motif_info.utf8_plot = encode_figure_as_utf8(fig)  # Closes fig
    elif motif_info.ax is None:
        plt.close(fig)  # Figure was created here and is not returned
    # Return updated LogoPlottingInput
    return motif_info


def _plot_logo_on_axis_fast(motif_df: pd.DataFrame, ax: matplotlib.axes.Axes) -> None:
    """Plots a motif quickly using basic shapes.

    Fast custom code for plotting a motif with polygons. This is faster than using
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
    collection.set_linewidth(
        0
    )  # As the edgeless patches draw: pixel snapping depends on it
    ax.add_collection(collection, autolim=False)
    # Set xlim, ylim
    ax.set_xlim([min(motif_df.index) - 0.5, max(motif_df.index) + 0.5])
    ax.set_ylim([1.1 * min_y, 1.1 * max_y])


def _plot_a(x, y, width, height, patches) -> None:
    """Adds the patches of adenine in the specified rectangle to patches."""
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
    """Adds the patches of thyamine in the specified rectangle to patches."""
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
    """Adds the patches of cytosine in the specified rectangle to patches."""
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


def _plot_g(x, y, width, height, patches) -> None:
    """Adds the patches of guanine in the specified rectangle to patches."""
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


def _transfer_axis_content(source_ax, target_ax):
    """Transfer all content from source_ax to target_ax."""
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
