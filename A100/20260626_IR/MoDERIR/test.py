import os
import pathlib
import numpy as np

from tqdm import tqdm
from skimage import img_as_ubyte
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader

from net.MoDERIR import MoDERIR
from options import train_options
from utils.test_utils import save_img
from data.dataset_utils import IRBenchmarks, CDD11


####################################################################################################
## HELPERS
def compute_psnr(image_true, image_test, image_mask, data_range=None):
    # this function is based on skimage.metrics.peak_signal_noise_ratio
    err = np.sum((image_true - image_test) ** 2, dtype=np.float64) / np.sum(image_mask)
    return 10 * np.log10((data_range ** 2) / err)


def compute_ssim(tar_img, prd_img, cr1):
    ssim_pre, ssim_map = structural_similarity(tar_img, prd_img, channel_axis=2, gaussian_weights=True, data_range=1.0,
                                               full=True)
    ssim_map = ssim_map * cr1
    r = int(3.5 * 1.5 + 0.5)  # radius as in ndimage
    win_size = 2 * r + 1
    pad = (win_size - 1) // 2
    ssim = ssim_map[pad:-pad, pad:-pad, :]
    crop_cr1 = cr1[pad:-pad, pad:-pad, :]
    ssim = ssim.sum(axis=0).sum(axis=0) / crop_cr1.sum(axis=0).sum(axis=0)
    ssim = np.mean(ssim)
    return ssim


def calc_psnr(img1, img2, data_range=1.0):
    err = np.sum((img1 - img2) ** 2, dtype=np.float64)
    return 10 * np.log10((data_range ** 2) / (err / img1.size))


def calc_ssim(img1, img2):
    return structural_similarity(img1, img2, channel_axis=2, gaussian_weights=True, data_range=1.0, full=False)


####################################################################################################
## PL Test Model
class PLTestModel(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.net = self.build_network(opt)

    @staticmethod
    def build_network(opt):
        return MoDERIR(
            in_channels=opt.in_channels,
            out_channels=opt.out_channels,
            base_dim=opt.base_dim,
            encoder_blocks=opt.encoder_blocks,
            decoder_blocks=opt.decoder_blocks,
            refinement_blocks=opt.refinement_blocks,
            modra_num_experts=opt.modra_num_experts,
            damoe_num_experts=opt.damoe_num_experts,
            modra_top_k=opt.modra_top_k,
            modra_region_sizes=opt.modra_region_sizes,
            modra_overlap_ratios=opt.modra_overlap_ratios,
            modra_top_ks=opt.modra_top_ks,
            ffn_expansion_factor=opt.ffn_expansion_factor,
            noisy_gating=opt.noisy_gating,
        )

    def forward(self, x):
        return self.net(x)


def resolve_checkpoint_path(opt):
    if opt.checkpoint_id is None:
        raise ValueError("Please set --checkpoint_id to the checkpoint folder name or a .ckpt file.")

    if opt.checkpoint_id.endswith(".ckpt"):
        ckpt_path = opt.checkpoint_id
        if not os.path.isabs(ckpt_path) and not os.path.isfile(ckpt_path):
            ckpt_path = os.path.join(opt.ckpt_dir, opt.checkpoint_id)
    else:
        ckpt_path = os.path.join(opt.ckpt_dir, opt.checkpoint_id, "last.ckpt")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return ckpt_path


####################################################################################################
def run_test(opts, net, dataset, factor=8):
    device = next(net.parameters()).device
    testloader = DataLoader(
        dataset,
        batch_size=1,
        pin_memory=device.type == "cuda",
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    if opts.save_results:
        pathlib.Path(os.path.join(os.getcwd(), f"results/{opts.checkpoint_id}/{opts.benchmarks[0]}")).mkdir(
            parents=True, exist_ok=True)
    calc_lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True, reduction="mean").to(device)
    psnr, ssim, lpips = [], [], []
    with torch.inference_mode():

        for ([clean_name, de_id], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device, non_blocking=True)
            clean_patch = clean_patch.to(device, non_blocking=True)

            # Forward pass
            restored = net(degrad_patch)
            if isinstance(restored, (list, tuple)):
                restored = restored[0]

            # Unpad images to original dimensions
            assert restored.shape == clean_patch.shape, "Restored and clean patch shape mismatch."

            # save output images
            restored = torch.clamp(restored, 0, 1)
            lpips.append(calc_lpips(clean_patch, restored).cpu().numpy())

            restored = restored.cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
            clean = clean_patch.cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
            ssim.append(calc_ssim(clean, restored))
            psnr_temp = peak_signal_noise_ratio(clean, restored, data_range=1)
            psnr.append(psnr_temp)

            if opts.save_results:
                save_name = os.path.splitext(os.path.split(clean_name[0])[-1])[0] + '_' + str(
                    round(psnr_temp, 2)) + '.png'
                save_img(
                    (os.path.join(os.getcwd(),
                                  f"results/{opts.checkpoint_id}/{opts.benchmarks[0]}",
                                  save_name)),
                    img_as_ubyte(restored))

    print('PSNR: {:f} SSIM: {:f} LPIPS: {:f}\n'.format(np.mean(psnr), np.mean(ssim), np.mean(lpips)))


## test LolV1
def run_lolv1(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


## test GoPro
def run_gopro(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


## test Derain
def run_derain(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


## test Dehaze
def run_dehaze(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


## test synthetic denoising
def run_denoise_15(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


def run_denoise_25(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


def run_denoise_50(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


# test CDD11
def run_cdd11(opts, net, dataset, factor=8):
    run_test(opts, net, dataset, factor)


####################################################################################################
## main
def main(opt):
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    if opt.benchmarks is None:
        raise ValueError("Please set --benchmarks for testing.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_checkpoint_path(opt)
    print(f"Loading checkpoint: {ckpt_path}")

    # Load model
    net = PLTestModel.load_from_checkpoint(ckpt_path, opt=opt, map_location=device).to(device)
    net.eval()

    for de in opt.benchmarks:
        ind_opt = opt
        ind_opt.benchmarks = [de]

        if "CDD11" in opt.trainset:
            _, subset = opt.trainset.split("_", maxsplit=1)
            dataset = CDD11(opt, split="test", subset=subset)
        else:
            dataset = IRBenchmarks(ind_opt)

        print("--------> Testing on", de, "testset.")
        print("\n")
        globals()[f"run_{de}"](opt, net, dataset, factor=8)


if __name__ == '__main__':
    train_opt = train_options()
    main(train_opt)
