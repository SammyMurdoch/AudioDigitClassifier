import numpy as np
import matplotlib.pyplot as plt


def display_spectrogram(file_path, xlab, ylab):
    S = np.load(file_path)

    plt.figure(figsize=(10, 6))
    plt.imshow(S, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(label='Intensity')
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title("Scale")
    plt.show()


file_path = "spectrograms_npy/1_jackson_0.npy"

display_spectrogram(file_path, "Time", "Scale")
