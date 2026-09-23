import argparse
import json
import math
import os
import sys
import time
import csv
from torch.utils.data import DataLoader
from Functions import CropLF, MergeLF
import scipy.io as scio
from collections import defaultdict
from LFDatatest import LFDatatest
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity
import compressai
from einops import rearrange
import numpy as np
from compressai.zoo import load_state_dict
from utils import *
from Network import UnCoEn
torch.backends.cudnn.deterministic = True
torch.set_num_threads(1)



def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    return -10 * math.log10(mse)


def ComptSSIM(img1, img2):   #正确的
    """计算两个图像的结构相似性指数（SSIM）。"""
    # 确保输入为浮点型并在 [0, 1] 范围内
    img1 = img1.astype(np.float32) / 255.0
    img2 = img2.astype(np.float32) / 255.0

    # 如果输入是多通道图像，可以选择计算每个通道的 SSIM
    if img1.ndim == 3:  # 多通道图像
        ssim_values = []
        for i in range(img1.shape[2]):
            ssim_value = structural_similarity(img1[:, :, i], img2[:, :, i], data_range=img2[:, :, i].max() - img2[:, :, i].min())
            ssim_values.append(ssim_value)
        return np.mean(ssim_values)  # 返回平均 SSIM

def ComptPSNR(img1, img2):
    mse = np.mean( (img1 - img2) ** 2 )
    if mse == 0:
        return 100
    PIXEL_MAX = 1.0
    
    if mse > 1000:
        return -100
    return 20 * math.log10(PIXEL_MAX / math.sqrt(mse))

num=0
# 先拼再测
@torch.no_grad()
def inference(model, lowlf, org, outputpath, patch):
    global num 
    num = num + 1
    csvfile = outputpath + '/result.csv'
    b, u, v, c, h, w = lowlf.shape
    overlap=8    
    x_padded, coordinate = CropLF(lowlf, patch, overlap)  
    _, n, u, v, _, hCrop, wCrop = x_padded.shape
    RecStack = torch.zeros_like(x_padded)
    enc_time = 0
    dec_time = 0
    bpp = 0
    for i in range(n):
        start = time.time()
        out_enc = model.compress(x_padded[:,i].cuda())    
        enc_time += time.time() - start
        start = time.time()
        out_dec = model.decompress(out_enc["strings"], out_enc["shape"])
        dec_time += time.time() - start
        for s in out_enc["strings"]:
            for j in s:
                bpp += len(j)
        RecStack[0,i,:, :, :, :] = out_dec["x_hat"]
    Rec = MergeLF(RecStack, coordinate,overlap, h, w)
    Rec=rearrange(Rec, 'b u v c h w -> (b u v) c h w')
    _,_, hRe, wRe = Rec.shape
    Rec = torch.clamp(Rec, min=0.0, max=1.0)
    org = org[:,:,:,:, overlap // 2: overlap // 2 + hRe, overlap // 2:overlap // 2 + wRe]
    org=rearrange(org, 'b u v c h w -> (b u v) c h w')
    num_pixels = b * u * v * n * hCrop * wCrop
    bpp *= 8.0 / num_pixels  # 计算bpp
    scio.savemat(os.path.join(outputpath,'SGN'+ str(num) + '.mat'),{'lf_recons':torch.squeeze(Rec).cpu().numpy()})
    SSIM = 0
    PSNR = 0
    
    for ind_uv in range(u*v):
        PSNR += ComptPSNR(Rec[ind_uv].cpu().numpy(),org[ind_uv].cpu().numpy()) / (u * v)
        SSIM += ComptSSIM((Rec.permute(0,2,3,1)[ind_uv].cpu().numpy() * 255.0).astype(np.uint8), (
                                                 org.permute(0,2,3,1)[ind_uv].cpu().numpy() * 255.0).astype(np.uint8)) / (u * v)
    with open(csvfile, 'a+') as f:
        row = [num, bpp * num_pixels, num_pixels, bpp, F.mse_loss(org, Rec.cuda()).item()*255**2,
               PSNR,  SSIM, enc_time, dec_time]
        write = csv.writer(f)
        write.writerow(row)
    print('num:{}, bpp:{}, PSNR: {},SSIM: {}, encoding time: {}, decoding time: {}'.format(num,bpp, PSNR,SSIM, enc_time, dec_time))
    return {
        "psnr": PSNR,
        "bpp": bpp,
        "ssim":SSIM,
        "encoding_time": enc_time,
        "decoding_time": dec_time,
    }


def eval_model(model, args, entropy_estimation=False, half=False, outputpath='Recon', patch=576,epoch=10000):
    device = next(model.parameters()).device
    metrics = defaultdict(float)
    csvfile = outputpath + '/result.csv'
    with open(csvfile, 'w') as f:
        row = ['name', 'bits', 'pixels', 'bpp', 'mse', 'psnr(dB)', 'ms-ssim', 'enc_time', 'dec_time']
        write = csv.writer(f)
        write.writerow(row)
    
    test_dataset = LFDatatest(args)
    test_dataloader = DataLoader(test_dataset,batch_size=args.test_batch_size,shuffle=False,pin_memory=(device == "cuda"))
    print('loaded {} LFIs from {}'.format(len(test_dataloader), args.datatest))
    for i, d in enumerate(test_dataloader):
        LF = d['lf']  
        lowlf = d['lowlf']
        LF = LF.cuda()
        lowlf = lowlf.cuda()
        if not entropy_estimation:
            rv = inference(model, lowlf, LF, outputpath, patch)
        else:
            rv = inference_entropy_estimation(model, x_batch, f, outputpath, patch)
            
        for k, v in rv.items():
            metrics[k] += v

    for k, v in metrics.items():
        metrics[k] = v / len(test_dataloader)

    with open(csvfile, 'a+') as f:
        row = ['平均', 0, 0, metrics['bpp'], 0,metrics['psnr'],  metrics['ssim'], metrics['encoding_time'], metrics['decoding_time']]
        write = csv.writer(f)
        write.writerow(row)
  
    return metrics


def setup_args():
    parser = argparse.ArgumentParser(
        add_help=False,
    )

    # Common options.
    parser.add_argument(
        "--datatest",
        default='../dataset/UnderWaterValid.h5',
        type=str,
        help="Training dataset"
    )
    parser.add_argument(
        "--test-batch-size",
        type=int,
        default=1,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--output_path",
        help="result output path",
    )
    parser.add_argument(
        "-c",
        "--entropy-coder",
        choices=compressai.available_entropy_coders(),
        default=compressai.available_entropy_coders()[0],
        help="entropy coder (default: %(default)s)",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="enable CUDA",
    )
    parser.add_argument(
        "--epoch",
        type=int,
         default=9440
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="convert model to half floating point (fp16)",
    )
    parser.add_argument(
        "--entropy-estimation",
        action="store_true",
        help="use evaluated entropy estimation (no entropy coding)",
    )

    parser.add_argument(
        "-p",
        "--path",
        dest="paths",
        type=str,
        required=True,
        help="checkpoint path",
    )
    parser.add_argument(
        "--patch",
        type=int,
        default=192,
        help="padding patch size (default: %(default)s)",
    )
    return parser


def main(argv):
    parser = setup_args()
    args = parser.parse_args(argv)
    if not os.path.exists(args.output_path):
        try:
            os.mkdir(args.output_path)
        except:
            os.makedirs(args.output_path)

    compressai.set_entropy_coder(args.entropy_coder)

    state_dict = load_state_dict(torch.load(args.paths))
    model_cls = UnCoEn(N=192, M=192, angRes=5, n_blocks=1)
    model = model_cls.from_state_dict(state_dict).eval()

    results = defaultdict(list)

    model = model.to("cuda")

    metrics = eval_model(model, args, args.entropy_estimation, args.half, args.output_path, args.patch,args.epoch)
    
    
    for k, v in metrics.items():
        results[k].append(v)

    description = (
        "entropy estimation" if args.entropy_estimation else args.entropy_coder
    )
    output = {
        "description": f"Inference ({description})",
        "results": results,
    }
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main(sys.argv[1:])
