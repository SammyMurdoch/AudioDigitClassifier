import os
import numpy as np
from ComputeSpectrogram import compute_cwt_spectrogram

input_folder = 'recordings'
output_folder = 'spectrograms_npy'
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.wav', '.flac', '.mp3')):
        filepath = os.path.join(input_folder, filename)

        S_resized = compute_cwt_spectrogram(filepath, image_size=(128, 128))
        out_path = os.path.join(output_folder, os.path.splitext(filename)[0] + '.npy')
        np.save(out_path, S_resized)

        print(f"Saved {filename} → {out_path}")

print("All files processed!")