import torch

import numpy as np
from numpy.typing import NDArray

import cv2
import jpeg4py as jpeg

import matplotlib.pyplot as plt

from typing import Tuple

def read_image(image_path: str) -> NDArray[np.uint8]:
    """Credit: github.com/xevolesi/alexnet_pytorch/blob/master/source/datasets/utils.py
    """
    try:
        image = jpeg.JPEG(image_path).decode()
    except jpeg.JPEGRuntimeError:
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def show_samples_per_class(
        data: torch.Tensor, 
        labels: torch.Tensor, 
        class_id: int, 
        n_samples: int = 10, 
        figsize=(10,10)) -> None:
    """Show random data points from a given class.
    """
    fig, ax = plt.subplots(1, n_samples, figsize=figsize)
    samples = data[labels == class_id]
    samples = samples.numpy()
    np.random.shuffle(samples)
    samples = samples[:n_samples]
    for i in range(n_samples):
        ax[i].imshow(samples[i])
        ax[i].set_xticks([])
        ax[i].set_yticks([])
    plt.show()


def dataset2tensor(
        dataset: torch.utils.data.Dataset,
        batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Store all dataset (data x labels) into tensors.
    """
    data, labels = [], []
    loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size)
    for sample, label in loader:
        data.append(sample)
        labels.append(label)
    data = torch.cat(data)
    labels = torch.cat(labels)
    return data, labels
