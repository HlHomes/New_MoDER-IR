import os
import time
import pathlib
from datetime import datetime

import lightning.pytorch as pl
import torch.optim as optim
from lightning.pytorch.callbacks import ModelCheckpoint, Callback
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger, CSVLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from torch.utils.data import DataLoader

from net.MoDERIR import MoDERIR
from options import train_options
from utils.schedulers import LinearWarmupCosineAnnealingLR
from data.dataset_utils import AIOTrainDataset, CDD11
from utils.loss_utils import FocalL1Loss, FFTLoss


# ==================== 训练耗时统计回调 ====================
class TrainingTimeCallback(Callback):
    def __init__(self):
        super().__init__()
        self.start_time = None

    def on_train_start(self, trainer, pl_module):
        self.start_time = time.time()
        rank_zero_info(f"Training started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    def on_train_end(self, trainer, pl_module):
        total_time = time.time() - self.start_time
        h, m, s = int(total_time // 3600), int((total_time % 3600) // 60), int(total_time % 60)
        rank_zero_info(f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        rank_zero_info(f"Total training time: {h}h {m}m {s}s ({total_time:.2f}s)")


# ==================== Lightning 模型定义 ====================
class PLTrainModel(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.save_hyperparameters({k: v.tolist() if hasattr(v, 'tolist') else str(v) if isinstance(v, pathlib.Path) else v 
                                   for k, v in vars(opt).items()})

        self.net = MoDERIR(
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
        self.criterion_pixel = FocalL1Loss(gamma=0.5, alpha=1.0)
        self.criterion_fft = FFTLoss(loss_weight=0.1)

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        _, degrad_patch, clean_patch = batch
        restored, aux_train = self.net(degrad_patch, return_aux=True)

        l_pixel = self.criterion_pixel(restored, clean_patch)
        l_fft = self.criterion_fft(restored, clean_patch)
        modra_balance_loss = aux_train['modra_balance_loss']
        loss = l_pixel + l_fft + self.opt.lambda_modra_balance * modra_balance_loss

        self.log("loss/total", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("loss/l1", l_pixel, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("loss/fft", l_fft, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("loss/modra", modra_balance_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("lr", self.trainer.optimizers[0].param_groups[0]["lr"], on_step=True, on_epoch=False, prog_bar=True)

        return loss

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.opt.lr)
        scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=1, max_epochs=self.opt.epochs)
        return [optimizer], [scheduler]


# ==================== 主训练流程 ====================
def main(opt):
    if opt.fine_tune_from and opt.resume_from:
        raise ValueError("Cannot set both fine_tune_from and resume_from!")

    # 1. 创建日志与检查点目录
    log_dir = os.path.join("logs", opt.time_stamp)
    ckpt_dir = os.path.join(opt.ckpt_dir, opt.time_stamp)
    pathlib.Path(log_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    # 2. 配置 Logger（CSVLogger 自动将所有指标写入文件，无需劫持 stdout）
    loggers = [CSVLogger(save_dir=log_dir, name="csv_logs")]
    if opt.wblogger:
        loggers.append(WandbLogger(name=f"{opt.model}_{opt.time_stamp}", save_dir=log_dir, config=opt, log_model="all"))
    else:
        loggers.append(TensorBoardLogger(save_dir=log_dir, default_hp_metric=False))

    # 3. 打印训练配置（仅 Rank0 输出，安全可靠）
    rank_zero_info("=" * 50)
    rank_zero_info("Training Options")
    for k, v in sorted(vars(opt).items()):
        rank_zero_info(f"  {k:<30}: {v}")
    rank_zero_info(f"  Logs & CSV saved to       : {log_dir}")
    rank_zero_info("=" * 50)

    # 4. 初始化模型
    if opt.fine_tune_from:
        model = PLTrainModel.load_from_checkpoint(
            os.path.join(opt.ckpt_dir, opt.fine_tune_from, "last.ckpt"), opt=opt
        )
    else:
        model = PLTrainModel(opt)

    # 5. 数据集与加载器
    if "CDD11" in opt.trainset:
        trainset = CDD11(opt, split="train", subset=opt.trainset.split("_")[1])
    else:
        trainset = AIOTrainDataset(opt)

    trainloader = DataLoader(
        trainset, batch_size=opt.batch_size, pin_memory=True,
        shuffle=True, drop_last=True, num_workers=opt.num_workers
    )

    # 6. 回调函数
    callbacks = [
        ModelCheckpoint(dirpath=ckpt_dir, every_n_epochs=5, save_top_k=-1, save_last=True),
        TrainingTimeCallback(),
    ]

    # 7. 创建 Trainer（enable_progress_bar 默认为 True，原生 TQDM 实时显示所有 prog_bar=True 的指标）
    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu" if opt.num_gpus > 0 else "cpu",
        devices=opt.num_gpus,
        strategy="ddp_find_unused_parameters_true",
        logger=loggers,
        callbacks=callbacks,
        accumulate_grad_batches=opt.accum_grad,
        deterministic=True,
        log_every_n_steps=1,
        precision=opt.precision,
    )

    # 8. 恢复训练
    resume_ckpt = os.path.join(opt.ckpt_dir, opt.resume_from, "last.ckpt") if opt.resume_from else None
    if resume_ckpt:
        rank_zero_info(f"Resuming from checkpoint: {resume_ckpt}")

    # 9. 开始训练
    trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=resume_ckpt)


if __name__ == '__main__':
    train_opt = train_options()
    train_opt.time_stamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    pl.seed_everything(42, workers=True)
    main(train_opt)