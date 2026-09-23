import torch
from torch.utils.data import Dataset
import numpy as np
import h5py

# Loading data
class LFDatatest(Dataset):
    """Light Field dataset."""

    def __init__(self, opt):
        super(LFDatatest, self).__init__()
        print("Attempting to open:", opt.datatest)
        with h5py.File(opt.datatest, 'r') as f:
            self.lfSet = f['org'][:] # Adjust dimensions as per the dataset format
            self.lowlfSet = f['water'][:]  # Same for lowlf_noise
        print('TestDataSize:',self.lowlfSet.shape)

    def __getitem__(self, idx):
        lf = self.lfSet[idx]
        lowlf = self.lowlfSet[idx]
        if lf.max()>1:
            lfPatch = torch.from_numpy(lf.astype(np.float32))/255
            lowlfPatch = torch.from_numpy(lowlf.astype(np.float32))/255
        else:
            lfPatch = torch.from_numpy(lf.astype(np.float32))
            lowlfPatch = torch.from_numpy(lowlf.astype(np.float32))

        sample = {'lf': lfPatch, 'lowlf': lowlfPatch}
        return sample

    def __len__(self):
        return self.lfSet.shape[0]



