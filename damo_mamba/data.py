import glob
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ToTensor:
    def __call__(self, sample):
        hazy_image, clean_image = sample['hazy'], sample['clean']
        hazy_image = torch.from_numpy(np.array(hazy_image).astype(np.float32))
        hazy_image = torch.transpose(torch.transpose(hazy_image, 2, 0), 1, 2)
        clean_image = torch.from_numpy(np.array(clean_image).astype(np.float32))
        clean_image = torch.transpose(torch.transpose(clean_image, 2, 0), 1, 2)
        return {'hazy': hazy_image, 'clean': clean_image}


class UnderwaterDataset(Dataset):
    def __init__(self, data_path, dataset_name='UIEB', transform=None):
        self.data_path = data_path
        self.filesA, self.filesB = self.get_file_paths(data_path, dataset_name)
        self.len = min(len(self.filesA), len(self.filesB))
        self.transform = transform

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        hazy_im = cv2.resize(
            cv2.imread(self.filesA[index % self.len]), (256, 256),
            interpolation=cv2.INTER_AREA,
        )
        hazy_im = np.float32(hazy_im[:, :, ::-1]) / 255.0

        clean_im = cv2.resize(
            cv2.imread(self.filesB[index % self.len]), (256, 256),
            interpolation=cv2.INTER_AREA,
        )
        clean_im = np.float32(clean_im[:, :, ::-1]) / 255.0

        sample = {'hazy': hazy_im, 'clean': clean_im}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

    @staticmethod
    def get_file_paths(root, dataset_name):
        if dataset_name not in ('UIEB', 'LSUI'):
            raise ValueError(f'Unsupported dataset: {dataset_name}')
        files_a = sorted(glob.glob(os.path.join(root, 'raw', '*.*')))
        files_b = sorted(glob.glob(os.path.join(root, 'gt', '*.*')))
        return files_a, files_b
