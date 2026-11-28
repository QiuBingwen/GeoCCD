"""Interactive viewer for a BEV feature map or a 2D attention matrix."""

import tkinter as tk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


def show_bev(features, title="BEV", channel=None):
    """Display [B,C,H,W], [C,H,W], or [H,W]. Wait for the window to close. Batched input shows sample 0."""
    data = features.detach()
    if data.ndim == 4:
        data = data[0]
    if data.ndim == 3:
        data = data.abs().float().mean(0) if channel is None else data[channel]
    elif data.ndim != 2 or channel is not None:
        raise ValueError("Pass [B,C,H,W], [C,H,W], or a 2D matrix without a channel.")

    fig = Figure()
    ax = fig.subplots()
    image = ax.imshow(data.float().cpu().numpy(), origin="lower", interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
    window = tk.Tk()
    window.title(title)
    canvas = FigureCanvasTkAgg(fig, master=window)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    canvas.draw()
    window.wait_window()
