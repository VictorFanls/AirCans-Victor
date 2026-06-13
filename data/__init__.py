import torch
from torch.utils.data import DataLoader
from data.classification_data import ClassificationDataset
from data.segmentation_data import SegmentationDataset
from data.base_dataset import collate_fn


def CreateDataset(opt):
    if opt.dataset_mode == 'classification':
        dataset = ClassificationDataset(opt)
    elif opt.dataset_mode == 'segmentation':
        dataset = SegmentationDataset(opt)
    else:
        raise ValueError(f"Dataset mode {opt.dataset_mode} is not recognized.")
    return dataset


class CustomDataLoader:
    def __init__(self, opt):
        self.opt = opt
        self.dataset = CreateDataset(opt)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=opt.batch_size,
            shuffle=not opt.serial_batches,
            num_workers=int(opt.num_threads),
            collate_fn=collate_fn
        )

    def load_data(self):
        return self

    def __len__(self):
        return min(len(self.dataset), self.opt.max_dataset_size)

    def __iter__(self):
        for i, data in enumerate(self.dataloader):
            if i * self.opt.batch_size >= self.opt.max_dataset_size:
                break
            yield data

