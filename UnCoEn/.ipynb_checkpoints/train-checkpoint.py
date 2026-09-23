import argparse
import math
import random
import sys
import os
import time
from einops import rearrange
import torch
import torch.nn as nn
import torch.optim as optim
import logging
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from PIL import ImageFile
from LFDatatest import LFDatatest
from LFDataset import LFDataset
ImageFile.LOAD_TRUNCATED_IMAGES = True
from Network import UnCoEn
from utils import *
from Functions import CropLF, MergeLF
torch.cuda.is_available()


class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda=1e-2):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda

    def forward(self, output, target):
        target = rearrange(target, 'b u v c h w -> ( b u v ) c h w')
        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W
        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        ) 
        out["mse_loss"] = self.mse(output["x_hat"], target)
        out["loss"] = self.lmbda * out["mse_loss"] + out["bpp_loss"]
        return out


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""

    parameters = {
        n
        for n, p in net.named_parameters()
        if not n.endswith(".quantiles") and p.requires_grad
    }
    aux_parameters = {
        n
        for n, p in net.named_parameters()
        if n.endswith(".quantiles") and p.requires_grad
    }

    # Make sure we don't have an intersection of parameters
    params_dict = dict(net.named_parameters())

    optimizer = optim.Adam(
        (params_dict[n] for n in sorted(parameters)),
        lr=args.learning_rate,
    )
    # 主优化器：AdamW + 权重衰减
    # optimizer = torch.optim.AdamW(
    #     (params_dict[n] for n in sorted(parameters)),
    #     lr=args.learning_rate,
    #     weight_decay=1e-5,
    # )
    aux_optimizer = optim.Adam(
        (params_dict[n] for n in sorted(aux_parameters)),
        lr=args.aux_learning_rate,
    )
    return optimizer, aux_optimizer


def train_one_epoch(
    model, criterion, train_dataloader, optimizer, aux_optimizer, clip_max_norm, ste, lr_scheduler,epoch
):
    model.train()
    device = next(model.parameters()).device
    train_loss = AverageMeter()
    train_bpp_loss = AverageMeter()
    train_mse_loss = AverageMeter()
    start = time.time()
    for i, d in enumerate(train_dataloader):
        optimizer.zero_grad()
        aux_optimizer.zero_grad()
        out_net = model(d['lowlf'].cuda())
        out_criterion = criterion(out_net, d['lf'].cuda())
        train_bpp_loss.update(out_criterion["bpp_loss"].item())
        train_loss.update(out_criterion["loss"].item())
        train_mse_loss.update(out_criterion["mse_loss"].item())
        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()
        lr_scheduler.step()
        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()
        
    if epoch % 10 == 0:
        print(f"Train epoch {epoch}: Average losses:"
              f"\tLoss: {train_loss.avg:.3f} |"
              f"\tMSE loss: {train_mse_loss.avg:.6f} |"
              f"\tBpp loss: {train_bpp_loss.avg:.4f} |"
              f"\tTime (s) : {time.time()-start:.4f} |"
              f"\tAux loss: {aux_loss.item():.2f}"
              )
    return train_loss.avg, train_bpp_loss.avg, train_mse_loss.avg

# 先拼再测
def test_epoch(test_dataloader, model, criterion, ste,lmbda,epoch):
    model.eval()
    device = next(model.parameters()).device

    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()
    mse = nn.MSELoss()
    start = time.time()
    with torch.no_grad():
        for i, d in enumerate(test_dataloader):
            LF = d['lf']  
            b, u, v, c, h, w = LF.shape
            LF=rearrange(LF, 'b u v c h w -> (b u v) c h w')
            lowlf = d['lowlf']
            LF = LF.cuda()
            lowlf = lowlf.cuda()
            overlap=8
            LowlfStack, coordinate = CropLF(lowlf, 64, overlap)  
            b,n,u,v,c,hcrop,wcrop=LowlfStack.shape
            RecStack = torch.zeros(b,n,u*v,c,hcrop,wcrop)
            n = LowlfStack.shape[1]
            bpp_loss_sum=0
            num_pixels = b*n*u*v*hcrop*wcrop
            for i in range(LowlfStack.shape[1]):
                out_net = model(LowlfStack[:, i, :, :, :, :, :].cuda())   
                RecStack[0, i, :, :, :, :] = out_net["x_hat"].cuda()
                bpp_loss_sum += sum(
                    (torch.log(likelihood).sum() / (-math.log(2) * num_pixels))
                    for likelihood in out_net["likelihoods"].values()
                )
            RecStack=rearrange(RecStack, 'b n (u v) c h w -> b n u v c h w',b=1,u=u,v=v)
            Rec = MergeLF(RecStack, coordinate, overlap, h, w)   
            _,_,_,_ ,hRe, wRe = Rec.shape
            LF = LF[:,:, overlap // 2: overlap // 2 + hRe, overlap // 2:overlap // 2 + wRe]
            output = rearrange(Rec, 'b u v c h w -> ( b u v ) c h w')
            mse_loss_sum = mse(output.cuda(), LF.cuda())
            loss_sum = lmbda * mse_loss_sum + bpp_loss_sum   

            aux_loss.update(model.aux_loss())
            bpp_loss.update(bpp_loss_sum)
            loss.update(loss_sum)
            mse_loss.update(mse_loss_sum)

    print(
        f"lambda: {criterion.lmbda}, "
        f"Test epoch {epoch}: Average losses:"
        f"\tLoss: {loss.avg:.3f} |"
        f"\tMSE loss: {mse_loss.avg:.6f} |"
        f"\tBpp loss: {bpp_loss.avg:.4f} |" 
        f"\tTime (s) : {time.time()-start:.4f}"
        f"\tAux loss: {aux_loss.avg:.4f}\n"
    )

    return loss.avg, bpp_loss.avg, mse_loss.avg


def save_checkpoint(state, filename="checkpoint.pth.tar"):
    torch.save(state, filename)

def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument(
        "--dataset",
        default='../dataset/UnderWaterTrain.h5',
        type=str,
        help="Training dataset"
    )
    parser.add_argument(
        "--datatest",
        default='../dataset/UnderWaterValid.h5',
        type=str,
        help="Training dataset"
    )
    parser.add_argument(
        "--N",
        default=192,
        type=int,
        help="Number of channels of main codec",
    )
    parser.add_argument(
        "--angRes",
        default=5,
        type=int,
        help="Angular resolution",
    )
    parser.add_argument(
        "--n_blocks",
        default=1,
        type=int,
        help="Number of interation blocks",
    )
    parser.add_argument(
        "-e",
        "--epochs",
        default=10001,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )
    parser.add_argument(
        "-lr",
        "--learning-rate",
        default=1e-4,    #1e-3,5e-4
        type=float,
        help="Learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        default=1,
        help="Dataloaders threads (default: %(default)s)",
    )
    parser.add_argument(
        "--lambda",
        dest="lmbda",
        type=float,
        default=1e-2,
        help="Bit-rate distortion parameter (default: %(default)s)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Batch size (default: %(default)s)"
    )
    parser.add_argument(
        "--test-batch-size",
        type=int,
        default=1,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--aux-learning-rate",
        type=float,
        default=1e-3,
        help="Auxiliary loss learning rate (default: %(default)s)",
    )
    parser.add_argument("--cuda", action="store_true", help="Use cuda")
    parser.add_argument(
        "--save", action="store_true", default=True, help="Save model to disk"
    )
    parser.add_argument(
        "--seed", type=float, help="Set random seed for reproducibility"
    )
    parser.add_argument(
        "--clip_max_norm",
        default=1.0,
        type=float,
        help="gradient clipping max norm (default: %(default)s",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="use the pretrain model to refine the models",
    )
    parser.add_argument('--gpu-id', default='2,3', type=str, help='id(s) for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--savepath', default='./checkpoint', type=str, help='Path to save the checkpoint')
    parser.add_argument("--checkpoint", type=str, help="Path to a checkpoint")
    parser.add_argument("--ste", default=0, type=int, help="Using ste round in the finetune stage")
    parser.add_argument("--patchSize", type=int, default=64, help="The size of croped LF patch")
    parser.add_argument("--augment", type=bool, default=False, help="Whether to perform data augmentation")
    args = parser.parse_args(argv)
    return args


def main(argv):
    args = parse_args(argv)
    if not os.path.exists(args.savepath+'/models/'):
        try:
            os.makedirs(args.savepath+'/models/')
        except:
            print('目录创建失败')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(args.savepath+'/training_log.txt')]  # 只写入文件
    )
    log = logging.getLogger()
    log.info(args.pretrained)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = False

    train_dataset = LFDataset(args)
    test_dataset = LFDatatest(args)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=(device == "cuda"),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=(device == "cuda"),
    )
    net = UnCoEn(N=args.N, M=args.N, angRes=args.angRes, n_blocks=args.n_blocks)
    net = net.cuda()

    writer = SummaryWriter(args.savepath)
    if args.cuda and torch.cuda.device_count() > 1:
        net = CustomDataParallel(net)

    optimizer, aux_optimizer = configure_optimizers(net, args)
    lr_scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr = args.learning_rate,steps_per_epoch=len(train_dataloader),epochs=args.epochs,pct_start = 0.2, div_factor = 10, final_div_factor = 10)
    
    criterion = RateDistortionLoss(lmbda=args.lmbda)
    print(args.lmbda)
    last_epoch = 0
    if args.checkpoint:  # load from previous checkpoint
        print("Loading", args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        last_epoch = checkpoint["epoch"] + 1
        net.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    if args.checkpoint and args.pretrained:
        print(args.learning_rate)
        optimizer.param_groups[0]['lr'] = args.learning_rate
        aux_optimizer.param_groups[0]['lr'] = args.aux_learning_rate
        last_epoch = 0

    ste = False if args.ste==0 else True

    best_loss = float("inf")
    for epoch in range(last_epoch, args.epochs):
        print(f"Learning rate: {optimizer.param_groups[0]['lr']}," f"Train epoch {epoch}")
        train_loss, train_bpp, train_mse = train_one_epoch(
            net,
            criterion,
            train_dataloader,
            optimizer,
            aux_optimizer,
            args.clip_max_norm,
            ste,
            lr_scheduler,
            epoch
        )
        writer.add_scalar('Train/loss', train_loss, epoch)
        writer.add_scalar('Train/mse', train_mse, epoch)
        writer.add_scalar('Train/bpp', train_bpp, epoch)

        log.info('Learning rate %f Train epoch: %d  loss: %.5f  mse: %.4F  bpp: %.4F' % (optimizer.param_groups[0]['lr'],epoch, train_loss,train_mse, train_bpp))
        
        loss, bpp, mse=0, 0, 0
        if epoch%20==0 and epoch>=args.epochs*0.6:   
            loss, bpp, mse = test_epoch(test_dataloader, net, criterion, ste,args.lmbda,epoch)
            writer.add_scalar('Test/loss', loss, epoch)
            writer.add_scalar('Test/mse', mse, epoch)
            writer.add_scalar('Test/bpp', bpp, epoch)
            
            log.info('Test epoch: %d  loss: %.5f  mse: %.4F  bpp: %.4F' % (epoch, loss.item(), mse.item(),bpp.item()))

            is_best = loss < best_loss
            best_loss = min(loss, best_loss)
            if args.save:
                if is_best:
                    DelfileList(args.savepath, "checkpoint_best")
                    save_checkpoint(
                        {
                            "epoch": epoch,
                            "state_dict": net.state_dict(),
                            "loss": loss,
                            "optimizer": optimizer.state_dict(),
                            "aux_optimizer": aux_optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                        },
                        filename=os.path.join(args.savepath, "checkpoint_best_{:05d}_{:.5f}_{:.4f}_{:4f}.pth.tar".format(epoch,loss.item(), mse.item(),bpp.item()))
                    )
                
        if args.save:
            DelfileList(args.savepath, "checkpoint_last")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": loss,
                    "optimizer": optimizer.state_dict(),
                    "aux_optimizer": aux_optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                filename=os.path.join(args.savepath, "checkpoint_last_{}.pth.tar".format(epoch))
            )

if __name__ == "__main__":
    main(sys.argv[1:])
