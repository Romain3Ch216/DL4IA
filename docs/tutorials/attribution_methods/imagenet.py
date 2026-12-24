import os

import json
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

import torch
from torch.utils.data import Dataset

from _utils import read_image


# Maps output index -> [WNID, name], in the class order torchvision uses
CLASS_INDEX_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/imagenet_class_index.json"
)


DEVKIT_META = "meta.mat"
GROUND_TRUTH = "ILSVRC2010_validation_ground_truth.txt"

class ImageNet(Dataset):
    def __init__(self, data_folder: str):
        super().__init__()
        self.data_folder = data_folder
        self.files = os.listdir(data_folder)
        self.files.sort()
        
        self.transform = None

        try:
            self.labels = np.load('ILSVRC2010_validation_labels_0_999.npy')
        except:
            self.labels = map_ilsvrc2010_to_alexnet(GROUND_TRUTH, DEVKIT_META)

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

        label = self.labels[i]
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


def map_ilsvrc2010_to_alexnet(gt_path, meta_path, class_index_path=None):
    """Convert ILSVRC2010 validation labels to torchvision AlexNet indices.

    Returns a list with one entry per validation image, in file order.
    An entry is an int in [0, 999], or None if the 2010 class is not
    among the ILSVRC2012 classes AlexNet was trained on.

    class_index_path: optional local copy of imagenet_class_index.json.
    If omitted, the file is downloaded.
    """
    if class_index_path is None:
        with urlopen(CLASS_INDEX_URL, timeout=30) as f:
            class_index = json.load(f)
    else:
        with open(class_index_path, encoding="utf-8") as f:
            class_index = json.load(f)
    wnid_to_idx = {wnid: int(i) for i, (wnid, _) in class_index.items()}

    meta = loadmat(meta_path, squeeze_me=True, struct_as_record=False)
    id_to_wnid = {int(s.ILSVRC2010_ID): str(s.WNID) for s in meta["synsets"]}

    with open(gt_path) as f:
        return [wnid_to_idx.get(id_to_wnid[int(line)])
                for line in f if line.strip()]
