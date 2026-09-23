# Underwater Light-Field Coding via Spatial-Angular Reconstruction and Probabilistic Color Correction




UnCoEn is an end-to-end framework for joint compression and enhancement of underwater light-field images. It integrates angular-spatial reconstruction and adaptive probabilistic color correction into a unified learned image compression framework.

The code is released to facilitate reproducibility and further research on underwater light-field compression and enhancement.

---


## 1. Requirements

The implementation is based on Python and PyTorch.

The main dependencies include:

- Python
- PyTorch
- tensorboardX
- CompressAI
- h5py

Please make sure the corresponding packages are installed before running the code.

---

## 2. Dataset

The experiments use the underwater light-field dataset introduced in:

> **Enhancing Underwater Imaging with 4-D Light Fields: Dataset and Method**

Please obtain the dataset from the corresponding dataset source.

---

## 3. Training

UnCoEn is trained independently at different rate-distortion operating points.

The supported values of `lambda` are: 8192、6144、 4096、2048、 1024、 512、 256

For example, to train the model at lambda = 8192:
```
    python train.py -e 10001 --lambda 8192 --savepath ./checkpoint8192
```
For other operating points, replace the value of --lambda accordingly.


## 4. Updating the Entropy Model

```
    python updata.py checkpoint_path -n checkpoint
```

## 5. Testing


```
    python Inference.py --output_path ./checkpoint/ -p checkpoint.pth.tar
```


## 6. BD Calculation

To ensure a reproducible BD comparison, the corresponding BD calculation script is provided in this repository.

## 7. License

This repository is released for academic and research purposes.
