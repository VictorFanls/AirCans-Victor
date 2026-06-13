import os
import numpy as np
import torch
from torch.utils.data import Dataset
from data.obj_prepare import load_msh_file

class BaseDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.root = opt.dataroot
        self.dir = os.path.join(self.root, opt.phase)
        self.paths = self.make_dataset(self.dir)
        if len(self.paths) == 0:
            raise ValueError(f"No samples found in dataset at {self.dir}. Please check your data.")
        self.mean, self.std = self.get_mean_std()

    def make_dataset(self, dir):
        paths = []
        for root, _, fnames in sorted(os.walk(dir)):
            for fname in fnames:
                if fname.endswith('.msh'):
                    path = os.path.join(root, fname)
                    paths.append(path)
        return paths

    def get_mean_std(self):
        print("computing mean std from train data...")
        total_samples = 0
        sum_features = None
        for path in self.paths:
            vertices, _, _ = load_msh_file(path)
            features = vertices
            if sum_features is None:
                sum_features = np.zeros(features.shape[1])
            sum_features += features.sum(axis=0)
            total_samples += features.shape[0]
        if total_samples == 0:
            raise ValueError("No samples found in dataset. Please check your data.")
        mean = sum_features / total_samples
        sum_sq_diff = np.zeros(sum_features.shape)
        for path in self.paths:
            vertices, _, _ = load_msh_file(path)
            features = vertices
            sum_sq_diff += ((features - mean) ** 2).sum(axis=0)
        std = np.sqrt(sum_sq_diff / total_samples)
        return mean, std


def collate_fn(batch):
    """Creates mini-batch tensors
    We should build custom collate_fn rather than using default collate_fn
    """
    meta = {}
    keys = batch[0].keys()
    for key in keys:
        meta.update({key: np.array([d[key] for d in batch])})
    return meta