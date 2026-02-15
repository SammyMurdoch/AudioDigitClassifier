import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


import os
import numpy as np
import torch
from torch.utils.data import Dataset


class SpectrogramDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.samples = []
        self.class_to_idx = {}

        classes = sorted(os.listdir(root_dir))
        for idx, cls in enumerate(classes):
            self.class_to_idx[cls] = idx
            class_path = os.path.join(root_dir, cls)

            for file in os.listdir(class_path):
                if file.endswith(".npy"):
                    self.samples.append(
                        (os.path.join(class_path, file), idx)
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        array = np.load(path)
        tensor = torch.from_numpy(array).float()

        tensor = tensor.unsqueeze(0)

        if self.transform:
            tensor = self.transform(tensor)

        return tensor, label
