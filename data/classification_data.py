import os
import pickle

from torch.utils.data import Dataset
from models.layers.mesh import Mesh
from data.obj_prepare import get_ninput
from data.obj_prepare import update_obj
from util.util import is_mesh_file, pad
import numpy as np
import torch


class ClassificationDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.root = opt.dataroot
        self.dir = os.path.join(opt.dataroot)
        self.classes, self.class_to_idx = self.find_classes(self.dir)
        self.paths_ori = self.make_dataset(self.dir, self.class_to_idx, 'msh')
        self.nclasses = len(self.classes)
        # _, _, self.ninput_edges, min_e = get_ninput(self.paths_ori)
        # print(f"Remark {update_obj(self.paths_ori)} files to obj files")

        self.paths = self.make_dataset(self.dir, self.class_to_idx, opt.phase)
        self.size = len(self.paths)

        # print(self.paths)

        self.mean = 0
        self.std = 1
        self.get_mean_std()
        opt.nclasses = self.nclasses
        opt.input_nc = self.ninput_channels

        # self.mean, self.std = self.get_mean_std()

    @staticmethod
    def find_classes(dir):
        classes = [d for d in os.listdir(dir) if os.path.isdir(os.path.join(dir, d))]
        classes.sort()
        class_to_idx = {classes[i]: i for i in range(len(classes))}
        return classes, class_to_idx

    @staticmethod
    def make_dataset(dir, class_to_idx, phase):
        paths = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir
        if phase == 'train' or phase == 'test':
            for target in sorted(os.listdir(dir)):
                d = os.path.join(dir, target)
                if not os.path.isdir(d):
                    continue
                for root, _, fnames in sorted(os.walk(d)):
                    for fname in sorted(fnames):
                        if is_mesh_file(fname):
                            if root.count(phase)==1:
                                path = os.path.join(root, fname)
                                item = (path, class_to_idx[target])
                                paths.append(item)
        elif phase == "msh":
            for target in sorted(os.listdir(dir)):
                d = os.path.join(dir, target)
                if not os.path.isdir(d):
                    continue
                for fnames in sorted(os.listdir(d)):
                    if is_mesh_file(fnames):
                        paths.append(os.path.join(d, fnames))

        return paths

    def __getitem__(self, index):
        path = self.paths[index][0]
        label = self.paths[index][1]

        # print(f"Loading mesh at index {index} with path {path} and label {label}")

        mesh = Mesh(file=path, opt=self.opt, hold_history=False, export_folder=self.opt.export_folder)
        meta = {'mesh': mesh, 'label': label}
        # get edge features
        edge_features = mesh.extract_features()
        # print(f"edge_features shape: {edge_features.shape}")
        # print(f"path: {path}")
        edge_features = pad(edge_features, self.opt.ninput_edges)
        # print(f"Edge features shape:")
        # print(edge_features.shape)
        # print(edge_features)
        meta['edge_features'] = (edge_features - self.mean) / self.std
        # print(f"Meta edge features shape:")
        # print(meta['mesh'])
        # print(meta['label'])
        # print(meta['edge_features'])
        return meta

    def __len__(self):
        return len(self.paths)

    def get_mean_std(self):
        mean_std_cache = os.path.join(self.root, 'mean_std_cache.p')
        # print('mean_std_cache: ', mean_std_cache)
        if not os.path.isfile(mean_std_cache):
            print('computing mean std from train data...')
            # doesn't run augmentation during m/std computation
            num_aug = self.opt.num_aug
            # print('opt.num_aug: ', self.opt.num_aug)
            self.opt.num_aug = 1
            mean, std = np.array(0), np.array(0)
            for i, data in enumerate(self):
                if i % 500 == 0:
                    print('{} of {}'.format(i, self.size))
                features = data['edge_features']
                # print('for i is {}, mean is {}, features is {}'.format(str(i), mean, features.mean(axis=1)))
                mean = mean + features.mean(axis=1)
                std = std + features.std(axis=1)
            mean = mean / (i + 1)
            std = std / (i + 1)
            transform_dict = {'mean': mean[:, np.newaxis], 'std': std[:, np.newaxis],
                              'ninput_channels': len(mean)}
            with open(mean_std_cache, 'wb') as f:
                pickle.dump(transform_dict, f)
            print('saved: ', mean_std_cache)
            self.opt.num_aug = num_aug
        # open mean / std from file
        with open(mean_std_cache, 'rb') as f:
            transform_dict = pickle.load(f)
            print('loaded mean / std from cache')
            self.mean = transform_dict['mean']
            self.std = transform_dict['std']
            self.ninput_channels = transform_dict['ninput_channels']

    def prepare_mesh(self, vertices, faces):
        # 将 vertices 和 faces 转换为 Tensor 并返回
        vertices_tensor = torch.tensor(vertices, dtype=torch.float32)
        print(f"Vertices shape: {vertices_tensor.shape}")
        faces_tensor = torch.tensor(faces, dtype=torch.long)
        return vertices_tensor

    def prepare_label(self, labels):
        # 将 labels 转换为 Tensor 并返回
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        return labels_tensor
