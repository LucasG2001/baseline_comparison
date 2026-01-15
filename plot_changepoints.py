import matplotlib.pyplot as plt
import numpy as np
from typing import List


def plot_displacement_with_changepoints(
    displacement: np.ndarray,
    changepoints: List[int],
    title: str = "Displacement with Detected Breakthroughs",
):
    """
    Plot displacement time series with change points indicated.

    Parameters
    ----------
    displacement : np.ndarray
        1D displacement signal
    changepoints : List[int]
        Indices of detected change points
    title : str
        Plot title
    """
    time = np.arange(len(displacement))

    plt.figure(figsize=(12, 5))
    plt.plot(time, displacement, linewidth=2, label="Displacement")

    for i, cp in enumerate(changepoints):
        plt.axvline(
            cp,
            linestyle="--",
            linewidth=2,
            alpha=0.8,
            label="Breakthrough" if i == 0 else None,
        )

    plt.xlabel("Time step")
    plt.ylabel("Displacement")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()