import torch
from torch.utils.data import Dataset
import numpy as np
import h5py
from Functions import ExtractPatch

class LFDataset(Dataset):
    """Light Field dataset."""
    def __init__(self, opt):
        super(LFDataset, self).__init__() 
        print("Attempting to open:", opt.dataset)
        with h5py.File(opt.dataset, 'r') as f:
            # Assuming that 'lf' and 'lowlf_noise' are the keys in the HDF5 file
            self.lfSet = f['org'][:] # Adjust dimensions as per the dataset format
            self.lowlfSet = f['water'][:]  # Same for lowlf_noise
        self.patchSize = opt.patchSize
        self.augment = opt.augment

    def __getitem__(self, idx):
        
        lf=self.lfSet[idx]
        lowlf = self.lowlfSet[idx]
        if lf.max()>1:
            lf = np.array(lf, dtype="float32")/255
            lowlf =  np.array(lowlf, dtype="float32")/255
        else:
            lf =  np.array(lf, dtype="float32")
            lowlf =  np.array(lowlf, dtype="float32")
        H = self.lfSet.shape[4]
        W = self.lfSet.shape[5]
       # 确保补丁尺寸小于图像尺寸，并且步长不会导致越界
        if H - self.patchSize < 8:
            self.patchSize = H - 8  # 调整补丁尺寸以避免越界
        lfPatch, lowlfPatch =ExtractPatch(lf, lowlf, H, W, self.patchSize) #[u v c x y]
        lfPatch= torch.from_numpy(lfPatch)
        lowlfPatch= torch.from_numpy(lowlfPatch)
        sample = {'lf':lfPatch,'lowlf':lowlfPatch}
        return sample
        
    def __len__(self):
        return self.lfSet.shape[0]
