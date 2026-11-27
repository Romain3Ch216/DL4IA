import os

import torch
from torch.utils.data import Dataset

from _utils import read_image


class ImageNet(Dataset):
    def __init__(self, data_folder: str, labels_file: str):
        super().__init__()
        self.data_folder = data_folder
        self.files = os.listdir(data_folder)
        self.files.sort()

        with open(labels_file, 'r') as f:
            labels = f.readlines()
        self.labels = [int(x.split('\n')[0]) for x in labels]
        
        self.transform = None

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, i):
        file_path = os.path.join(self.data_folder, self.files[i])
        img = read_image(file_path)

        # Convert to tensor
        img = torch.as_tensor(img)

        # Permute axis
        img = img.permute(2, 0, 1)

        # Convert to float in [0, 1]
        img = img.float() / 255

        if self.transform is not None:
            img = self.transform(img)

        label = self.labels[i] - 1
        return img, label


class SubsetImageNet(ImageNet):
    """A subset of ImageNet given a subset of classes, e.g. [1, 2, 3].
    """
    def __init__(self, data_folder: str, labels_file: str, classes: list):
        super().__init__(data_folder, labels_file)

        self.labels = torch.tensor(self.labels)
        self.mask = torch.zeros_like(self.labels)
        self.classes = classes

        for class_id in classes:
            self.mask[self.labels == class_id] = 1

        self.indices = torch.where(self.mask == 1)[0]

    def __len__(self):
        return self.mask.sum()
    
    def __getitem__(self, i):
        img, label = super().__getitem__(self.indices[i])
        label = self.classes.index(label.item() + 1)
        return img, label