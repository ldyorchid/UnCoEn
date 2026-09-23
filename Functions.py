from __future__ import print_function, division
from torch.autograd import Variable
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import math
import warnings
from scipy import sparse
import random
import numpy as np

warnings.filterwarnings("ignore")
plt.ion()

def crop_boundary(I, crop_size):
    '''crop the boundary (the last 2 dimensions) of a tensor'''
    if crop_size == 0:
        return I

    if crop_size > 0:
        size = list(I.shape)
        I_crop = I.reshape(-1, size[-2], size[-1])
        I_crop = I_crop[:, crop_size:-crop_size, crop_size:-crop_size]
        size[-1] -= crop_size * 2
        size[-2] -= crop_size * 2
        I_crop = I_crop.reshape(size)
        return I_crop


# Initiate parameters in model
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('ConvTranspose2d') != -1:
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias.data, 0.0)
    if classname.find('Conv3d') != -1:
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('ConvTranspose3d') != -1:
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('Linear') != -1:
        torch.nn.init.xavier_uniform_(m.weight.data)
        # torch.nn.init.constant_(m.bias.data, 0.0)
        
def ExtractPatch(lf, lowlf, H, W, patchSize):
    indx = random.randrange(0, H - patchSize, 8)
    indy = random.randrange(0, W - patchSize, 8)

    lfPatch = lf[:, :, :, indx:indx + patchSize, indy:indy + patchSize]
    lowlfPatch = lowlf[:, :, :, indx:indx + patchSize, indy:indy + patchSize]
    return lfPatch, lowlfPatch  # [u v c x y]

def CropLF(lf, patchSize, overlap):  # lf [b,u,v,c,x,y]
    b,u,v,c,x,y=lf.shape
    numX=0
    numY=0
    while (patchSize-overlap)*numX < x:
        numX = numX + 1 
    while (patchSize-overlap)*numY < y:
        numY = numY + 1 
    lfStack=torch.zeros(b,numX*numY,u,v,c,patchSize,patchSize)
    indCurrent=0
    for i in range(numX):
        for j in range(numY):
            if (i != numX-1)and(j != numY-1): 
                lfPatch=lf[:,:,:,:,i*(patchSize-overlap):(i+1)*patchSize-i*overlap,j*(patchSize-overlap):(j+1)*patchSize-j*overlap]
            elif (i != numX-1)and(j == numY-1): 
                lfPatch=lf[:,:,:,:,i*(patchSize-overlap):(i+1)*patchSize-i*overlap,-patchSize:]
            elif (i == numX-1)and(j != numY-1): 
                lfPatch=lf[:,:,:,:,-patchSize:,j*(patchSize-overlap):(j+1)*patchSize-j*overlap]
            else : 
                lfPatch=lf[:,:,:,:,-patchSize:,-patchSize:]
            # print(numX,numY,i,j,lfPatch.shape)
            lfStack[:,indCurrent,:,:,:,:,:]=lfPatch
            indCurrent=indCurrent+1
    return lfStack, [numX,numY]








def MergeLF(lfStack, coordinate, overlap, x, y):
    b, n, u, v, c, patchSize, _ = lfStack.shape
    lfMerged = torch.zeros(b, u, v, c, x - overlap, y - overlap)
    for i in range(coordinate[0]):
        for j in range(coordinate[1]):
            if (i != coordinate[0] - 1) and (j != coordinate[1] - 1):
                lfMerged[:, :, :, :,
                i * (patchSize - overlap):(i + 1) * (patchSize - overlap),
                j * (patchSize - overlap):(j + 1) * (patchSize - overlap)] = lfStack[:, i * coordinate[1] + j, :, :, :,
                                                                             overlap // 2:-overlap // 2,
                                                                             overlap // 2:-overlap // 2]
            elif (i == coordinate[0] - 1) and (j != coordinate[1] - 1):
                lfMerged[:, :, :, :, i * (patchSize - overlap):,
                j * (patchSize - overlap):(j + 1) * (patchSize - overlap)] = lfStack[:, i * coordinate[1] + j, :, :, :,
                                                                             -((x - overlap) - i * (
                                                                                         patchSize - overlap)) - overlap // 2:-overlap // 2,
                                                                             overlap // 2:-overlap // 2]
            elif (i != coordinate[0] - 1) and (j == coordinate[1] - 1):
                lfMerged[:, :, :, :, i * (patchSize - overlap):(i + 1) * (patchSize - overlap),
                j * (patchSize - overlap):] = lfStack[:, i * coordinate[1] + j, :, :, :,
                                              overlap // 2:-overlap // 2,
                                              -((y - overlap) - j * (patchSize - overlap)) - overlap // 2:-overlap // 2]
            else:
                lfMerged[:, :, :, :, i * (patchSize - overlap):,
                j * (patchSize - overlap):] = lfStack[:, i * coordinate[1] + j, :, :, :,
                                              -((x - overlap) - i * (patchSize - overlap)) - overlap // 2:-overlap // 2,
                                              -((y - overlap) - j * (patchSize - overlap)) - overlap // 2:-overlap // 2]
    return lfMerged  



