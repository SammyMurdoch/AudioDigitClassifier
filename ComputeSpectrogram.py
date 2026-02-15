import numpy as np
import librosa
import pywt
from scipy.ndimage import zoom


def compute_cwt_spectrogram(
    filepath,
    image_size=(128, 128),
    wavelet='morl',
    n_freqs=128,
    fmin=20,
    fmax=None
):
    # Load audio file and normalise
    y, sr = librosa.load(filepath, sr=None)
    y = y / (np.max(np.abs(y)) + 1e-8)

    # Generate scales from frequencies
    if fmax is None:
        fmax = sr / 2
    frequencies = np.geomspace(fmin, fmax, num=n_freqs)
    scales = pywt.central_frequency(wavelet) * sr / frequencies

    # Compute the CWT, take absolute value and apply log1p as audio has high dynamic range
    coeffs, _ = pywt.cwt(y, scales, wavelet, sampling_period=1/sr)
    S = np.abs(coeffs)
    S = np.log1p(S)

    # Resize to fixed CNN input size
    zoom_factors = (
        image_size[0] / S.shape[0],
        image_size[1] / S.shape[1]
    )
    S_resized = zoom(S, zoom_factors)

    return S_resized
