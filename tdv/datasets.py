import urllib.request
import torch
from torch.utils.data import Dataset
from torchvision.transforms.v2 import ToImage, Compose, Grayscale, ToDtype
import zipfile
import os
import os.path
from pathlib import Path
from PIL import Image
import numpy as np

# TDV_DATASET: the data folder, if it is not the repo's datasets/
DATASET = Path(os.environ.get("TDV_DATASET", Path(__file__).resolve().parents[1] / "datasets"))


class BSDS500Dataset(Dataset):
    def __init__(self, root, download=True, test=False, transform=None, rotate=False):
        self.base_path = root
        self.rotate = rotate
        self.transforms = transform
        if not os.path.exists(self.base_path):
            os.makedirs(self.base_path)
        zip_path = os.path.join(self.base_path, "download.zip")
        if download and not os.path.exists(zip_path):
            urllib.request.urlretrieve(
                "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip",
                zip_path,
            )
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(self.base_path)
        if not download and not os.path.exists(zip_path):
            raise NameError(
                "Dataset does not exist. Set download=True for downloading it."
            )
        image_path_train = os.path.join(
            self.base_path, "BSDS500-master/BSDS500/data/images/train"
        )
        image_path_val = os.path.join(
            self.base_path, "BSDS500-master/BSDS500/data/images/test"
        )
        image_path_test = os.path.join(
            self.base_path, "BSDS500-master/BSDS500/data/images/val"
        )
        if test:
            file_list = os.listdir(image_path_test)
            self.file_list = [
                os.path.join(image_path_test, f) for f in file_list if f.endswith("jpg")
            ]
        else:
            file_list = os.listdir(image_path_train)
            self.file_list = [
                os.path.join(image_path_train, f)
                for f in file_list
                if f.endswith("jpg")
            ]
            file_list = os.listdir(image_path_val)
            self.file_list = self.file_list + [
                os.path.join(image_path_val, f) for f in file_list if f.endswith("jpg")
            ]
        self.file_list.sort()

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, IDX):
        img = Image.open(self.file_list[IDX]).convert("RGB")
        img = np.array(img) / 255.0
        if self.transforms is not None:
            img = self.transforms(img)
        if self.rotate:
            if isinstance(img, (tuple, list)):
                img = [
                    i.transpose(-2, -1) if i.shape[-1] > i.shape[-2] else i for i in img
                ]
            else:
                img = img.transpose(-2, -1) if img.shape[-1] > img.shape[-2] else img
        return img


class BSD68(Dataset):
    def __init__(self, transform=None):
        self.transforms = transform
        image_path = DATASET / "BSD68"
        if not image_path.exists():
            raise FileNotFoundError(f"{image_path} is missing: python datasets/bsd68.py downloads it")
        file_list = os.listdir(image_path)
        self.file_list = [
            os.path.join(image_path, f) for f in file_list if f.endswith("jpg")
        ]
        self.file_list.sort()

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, IDX):
        img = Image.open(self.file_list[IDX]).convert("RGB")
        img = np.array(img) / 255.0
        if self.transforms is not None:
            img = self.transforms(img)
        return img


def get_dataset(key, test=False, transform=None, root=None, rotate=False):
    """
    Load the datasets used in the chapter as torch.data.Dataset object.

    Available datasets are:

    - BSD68: A gray-valued version of BSD68
    - BSDS500_gray: gray-valued Berkley Segmentation Dataset (BSDS500)

    Note that this routine automatically downloads the dataset if it is not available at the specified root directory.

    Input arguments:
    key - specify which dataset shoud be loaded. Choices are "BSDS500_gray" and "BSD68"
    test - if True, we use the test split, if False we use the Train split for the dataset
    transform - any transforms (e.g. via torchvision)
    root - optionally define the base directory, where the dataset is located (or the destination where it will
        be downloaded). If None, "." will be used
    rotate - only relevant for the BSD68 and BSDS500 dataset. If set to True images are rotated such that all images
        in the dataset have the same orientation (portrait or landscape).
    """
    if root is not None:
        location = os.path.join(root, key)
    else:
        location = key
    if key == "BSDS500_gray":
        location = location[:-5]
        if transform is None:
            transforms = Compose(
                [ToImage(), ToDtype(torch.float32, scale=True), Grayscale()]
            )
        else:
            transforms = Compose(
                [ToImage(), ToDtype(torch.float32, scale=True), Grayscale(), transform]
            )
        return BSDS500Dataset(
            root=location, download=True, test=test, transform=transforms, rotate=rotate
        )
    elif key == "BSD68":
        if transform is None:
            transforms = Compose(
                [ToImage(), ToDtype(torch.float32, scale=True), Grayscale()]
            )
        else:
            transforms = Compose(
                [ToImage(), ToDtype(torch.float32, scale=True), Grayscale(), transform]
            )
        return BSD68(transform=transforms)
    else:
        raise NameError("Unknown dataset!")
