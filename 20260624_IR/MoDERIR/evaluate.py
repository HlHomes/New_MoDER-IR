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
class ExpertUtilizationTracker:
    """通过 Hook score_mlp 间接捕获路由权重（绕过 Router.forward 不被触发的问题）"""
    def __init__(self, num_experts=4):
        self.num_experts = num_experts
        self.total_weights = torch.zeros(num_experts, dtype=torch.float64)
        self.total_patches = 0
        self.hooks = []
        self._hook_count = 0  # 防止重复计数
        
    def register(self, model):
        registered = 0
        for name, module in model.named_modules():
            # ✅ 改为 Hook score_mlp，它的输出一定是 [B*N, num_experts] 的路由分数
            if module.__class__.__name__ == "RouterMLP" and "score_mlp" in name:
                hook = module.register_forward_hook(self._make_hook(name))
                self.hooks.append(hook)
                registered += 1
        print(f"[Tracker] ✅ Registered {registered} score_mlp hooks (num_experts={self.num_experts})")
        if registered == 0:
            print("[Tracker] ⚠️ No score_mlp found!")
            
    def _make_hook(self, name):
        def hook_fn(module, input, output):
            # output shape: [B, N, num_experts] 或 [B*N, num_experts]
            w = output.detach().double()
            
            # ✅ 统一 reshape 为 [total_patches, num_experts]
            if w.dim() == 3:
                # [B, N, C] → [B*N, C]
                w = w.view(-1, w.size(-1))
            elif w.dim() == 2:
                # [B*N, C] → already good
                pass
            else:
                print(f"[WARN] Unexpected score_mlp output shape: {w.shape} in {name}")
                return
            
            # 现在 w.shape == [total_patches, num_experts]
            if w.size(1) == self.num_experts:
                # 如果是 logits（值域不在 [0,1]），做 softmax
                if w.min() < 0 or w.max() > 1.001:
                    w = torch.softmax(w, dim=-1)
                self.total_weights += w.sum(dim=0).cpu()
                self.total_patches += w.size(0)
                self._hook_count += 1
            else:
                print(f"[WARN] Mismatched expert count: expected {self.num_experts}, got {w.size(1)} in {name}")
        return hook_fn
            
    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        
    def report(self):
        if self.total_patches == 0:
            print("[Tracker] ❌ No patches captured! Hook did not fire.")
            print(f"[Tracker] Debug: _hook_count={self._hook_count}, hooks_registered={len(self.hooks)}")
            return {}
            
        fractions = (self.total_weights / self.total_patches).numpy()
        print("\n" + "="*55)
        print("         EXPERT UTILIZATION REPORT")
        print(f"         Total patches scored: {self.total_patches:,}")
        print("="*55)
        for i, f in enumerate(fractions):
            if f < 0.05:   status = "🔴 COLLAPSE"
            elif f > 0.6:  status = "⚡ DOMINANT"
            elif 0.15 <= f <= 0.35: status = "✅ HEALTHY"
            else:          status = "🟡 WARNING"
            bar = "█" * int(f * 40)
            print(f"  Expert {i}: {f:.4f}  |{bar:<40s}| {status}")
        print("-"*55)
        std = np.std(fractions)
        print(f"  Std Dev: {std:.4f}  {'✅ STABLE' if std < 0.08 else '⚠️ UNSTABLE'}")
        print("="*55 + "\n")
        return dict(zip([f"expert_{i}" for i in range(len(fractions))], fractions))

# 全局实例
_tracker = ExpertUtilizationTracker(num_experts=4)


# ==================== 替换原有的 run_test 函数 ====================
def run_test(opts, net, dataset, factor=8):
    device = next(net.parameters()).device
    testloader = DataLoader(dataset, batch_size=1, pin_memory=device.type=="cuda",
                            shuffle=False, drop_last=False, num_workers=0)

    if opts.save_results:
        pathlib.Path(os.path.join(os.getcwd(), f"results/{opts.checkpoint_id}/{opts.benchmarks[0]}")).mkdir(
            parents=True, exist_ok=True)

    calc_lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True, reduction="mean").to(device)
    psnr, ssim, lpips = [], [], []

    # ✅ 必须在 inference_mode 上下文之外注册
    _tracker.register(net)

    with torch.no_grad():
        for ([clean_name, de_id], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device, non_blocking=True)
            clean_patch = clean_patch.to(device, non_blocking=True)
            restored = net(degrad_patch)
            if isinstance(restored, (list, tuple)):
                restored = restored[0]
            assert restored.shape == clean_patch.shape
            restored = torch.clamp(restored, 0, 1)
            lpips.append(calc_lpips(clean_patch, restored).cpu().numpy())
            restored_np = restored.cpu().detach().permute(0,2,3,1).squeeze(0).numpy()
            clean_np = clean_patch.cpu().detach().permute(0,2,3,1).squeeze(0).numpy()
            ssim.append(calc_ssim(clean_np, restored_np))
            psnr_temp = peak_signal_noise_ratio(clean_np, restored_np, data_range=1)
            psnr.append(psnr_temp)
            if opts.save_results:
                save_name = os.path.splitext(os.path.split(clean_name[0])[-1])[0] + '_' + str(round(psnr_temp,2)) + '.png'
                save_img(os.path.join(os.getcwd(), f"results/{opts.checkpoint_id}/{opts.benchmarks[0]}", save_name),
                         img_as_ubyte(restored_np))

    # ✅ 移除 hook 并打印报告
    _tracker.report()
    _tracker.remove()
    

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
