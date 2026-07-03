import os
import pathlib
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import lightning.pytorch as pl
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_info
from torch.utils.data import DataLoader

from data.dataset_utils import AIOTrainDataset, CDD11
from utils.loss_utils import FFTLoss, FocalL1Loss
from net.MoDERIR import MoDERIR
from options import train_options
from utils.schedulers import LinearWarmupCosineAnnealingLR

import logging

def setup_logging(log_file_path):
    """
    配置双写日志：同时输出到控制台和文件。
    兼容 PyTorch Lightning 的 rank_zero 机制。
    """
    # 使用固定 logger 名称，避免重复创建
    logger = logging.getLogger("MoDERIR_Train")
    
    # 如果已经配置过（例如 resume 时），直接返回
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 1. 文件 Handler（UTF-8, 行缓冲确保实时写入）
    fh = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
    fh.setFormatter(formatter)
    
    # 2. 控制台 Handler（保留原始 stdout 行为）
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    
    # 防止日志向 root logger 传播导致重复打印
    logger.propagate = False
    
    return logger

_train_logger = logging.getLogger("MoDERIR_Train")

class PrintEpochCallback(Callback):
    METRIC_NAMES = [
        ("total", "loss/total"),
        ("l1", "loss/l1"),
        ("fft", "loss/fft"),
        ("modra_balance", "loss/modra_balance"),
        ("lr", "lr"),
    ]

    @staticmethod
    def _get_metric(callback_metrics, name):
        for key in (f"{name}_epoch", name):
            value = callback_metrics.get(key)
            if value is not None:
                return value
        return None

    @staticmethod
    def _format_metric(value, precision=6):
        if value is None:
            return "N/A"
        if torch.is_tensor(value):
            value = value.detach().float().mean().item()
        return f"{value:.{precision}f}"

    def on_train_epoch_end(self, trainer, pl_module):
        metric_text = []
        for label, metric_name in self.METRIC_NAMES:
            value = self._get_metric(trainer.callback_metrics, metric_name)
            precision = 8 if label == "lr" else 6
            metric_text.append(f"{label}: {self._format_metric(value, precision)}")

        # ✅ 替换 rank_zero_info
        _train_logger.info("\n" + "-" * 40)
        _train_logger.info(f"Epoch [{trainer.current_epoch}/{trainer.max_epochs}] completed")
        _train_logger.info(" | ".join(metric_text))
        _train_logger.info("-" * 40 + "\n")



class TrainingTimeCallback(Callback):
    def __init__(self):
        super().__init__()
        self.start_time = None
        self.end_time = None

    def on_train_start(self, trainer, pl_module):
        self.start_time = time.time()
        _train_logger.info(f"\nTraining started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    def on_train_end(self, trainer, pl_module):
        self.end_time = time.time()
        total_time = self.end_time - self.start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)
        _train_logger.info(f"\nTraining completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        _train_logger.info(f"Total training time: {hours}h {minutes}m {seconds}s")


class PLTrainModel(pl.LightningModule):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.save_hyperparameters(self._namespace_to_dict(opt))

        self.net = self.build_network(opt)
        self.criterion_l1 = nn.L1Loss()
        # self.criterion_l1 = FocalL1Loss()
        self.criterion_fft = FFTLoss(self.opt.lambda_fft)

    @staticmethod
    def _namespace_to_dict(opt):
        opt_dict = vars(opt).copy()
        for key, value in opt_dict.items():
            if isinstance(value, (np.ndarray, np.generic)):
                opt_dict[key] = value.tolist()
            elif isinstance(value, pathlib.Path):
                opt_dict[key] = str(value)
        return opt_dict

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
            noisy_gating=opt.noisy_gating,)

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def unpack_batch(batch):
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            _, degrad_patch, clean_patch = batch
            return degrad_patch, clean_patch
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            degrad_patch, clean_patch = batch
            return degrad_patch, clean_patch
        raise ValueError("Unsupported batch format. Expected (meta, lq, gt) or (lq, gt).")

    @staticmethod
    def get_aux_loss(aux, key, ref):
        if aux is None:
            return ref.new_tensor(0.0)
        return aux.get(key, ref.new_tensor(0.0))

    def compute_losses(self, restored, clean, aux):
        l1_loss = self.criterion_l1(restored, clean)
        fft_loss = self.criterion_fft(restored, clean)

        modra_balance_loss = self.get_aux_loss(aux, "modra_balance_loss", restored)

        total_loss = (l1_loss + fft_loss + self.opt.lambda_modra_balance * modra_balance_loss)

        return total_loss, {
            "l1": l1_loss,
            "fft": fft_loss,
            "modra_balance": modra_balance_loss,
            "total": total_loss,
        }

    def training_step(self, batch, batch_idx):
        degrad_patch, clean_patch = self.unpack_batch(batch)
        restored, aux = self.net(degrad_patch, return_aux=True)
        loss, loss_items = self.compute_losses(restored, clean_patch, aux)

        self.log("loss/total", loss_items["total"], on_step=True, on_epoch=True, prog_bar=True, sync_dist=False)
        for key in ["l1", "fft", "modra_balance",]:
            self.log(f"loss/{key}", loss_items[key], 
                    on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)

        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr, on_step=True, on_epoch=True, prog_bar=True, sync_dist=False)
        if batch_idx % self.opt.log_every_n_steps == 0:
            _train_logger = logging.getLogger("MoDERIR_Train")
            _train_logger.info(
                f"Step {batch_idx:5d} | "
                f"total: {loss_items['total'].item():.6f} | "
                f"l1: {loss_items['l1'].item():.6f} | "
                f"fft: {loss_items['fft'].item():.6f} | "
                f"modra_bal: {loss_items['modra_balance'].item():.6f} | "
                f"lr: {lr:.8f}"
            )
        return loss
    

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step()

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.opt.lr)
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=self.opt.warmup_epochs,
            max_epochs=self.opt.epochs,
        )
        if self.opt.fine_tune_from:
            scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=1,max_epochs=self.opt.epochs)

        return [optimizer], [scheduler]


def build_logger(opt, log_dir):
    if opt.wblogger:
        return WandbLogger(
            name=f"{opt.model}_{opt.time_stamp}",
            save_dir=log_dir,
            config=opt,
            log_model="all",
        )
    return TensorBoardLogger(
        save_dir=log_dir,
        default_hp_metric=False,
    )


def build_datamodule_loader(opt):
    if "CDD11" in opt.trainset:
        _, subset = opt.trainset.split("_")
        trainset = CDD11(opt, split="train", subset=subset)
    else:
        trainset = AIOTrainDataset(opt)

    return DataLoader(
        trainset,
        batch_size=opt.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        persistent_workers=opt.num_workers > 0,
        prefetch_factor=3,           
        multiprocessing_context="forkserver",  
    )


def build_trainer(opt, logger, callbacks):
    strategy = opt.strategy
    if opt.num_gpus <= 1 and strategy != "auto":
        strategy = "auto"

    return pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu" if opt.num_gpus > 0 else "cpu",
        devices=opt.num_gpus if opt.num_gpus > 0 else 1,
        strategy=strategy,
        logger=logger,
        callbacks=callbacks,
        accumulate_grad_batches=opt.accum_grad,
        deterministic=opt.deterministic,
        log_every_n_steps=opt.log_every_n_steps,
        precision=opt.precision,
    )


def build_model_module(opt):
    if opt.fine_tune_from:
        ckpt_path = os.path.join(opt.ckpt_dir, opt.fine_tune_from, "last.ckpt")
        rank_zero_info(f"Fine-tuning from checkpoint: {ckpt_path}")
        return PLTrainModel.load_from_checkpoint(ckpt_path, opt=opt)
    return PLTrainModel(opt)


def print_options(opt, log_file_path):
    rank_zero_info("=" * 50)
    rank_zero_info("Training Options")
    rank_zero_info("=" * 50)
    for key, value in sorted(vars(opt).items()):
        rank_zero_info(f"{key:<30}: {value}")
    rank_zero_info("=" * 50)
    rank_zero_info(f"Logging to file: {log_file_path}")


def main(opt):
    log_dir = os.path.join("logs", opt.time_stamp)
    pathlib.Path(log_dir).mkdir(parents=True, exist_ok=True)

    log_file_path = os.path.join(log_dir, f"train_log_{opt.time_stamp}.txt")
    logger = setup_logging(log_file_path)

    logger.info("=" * 50)
    logger.info("Training Options")
    logger.info("=" * 50)
    for key, value in sorted(vars(opt).items()):
        logger.info(f"{key:<30}: {value}")
    logger.info("=" * 50)
    logger.info(f"Logging to file: {log_file_path}")

    pl_logger = build_logger(opt, log_dir)
    model = build_model_module(opt)
    logger.info(str(model))  # ✅ 替换 rank_zero_info

    checkpoint_path = os.path.join(opt.ckpt_dir, opt.time_stamp)
    pathlib.Path(checkpoint_path).mkdir(parents=True, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_path,
        every_n_epochs=opt.save_every_n_epochs,
        save_top_k=-1,
        save_last=True,
    )

    callbacks = [
        checkpoint_callback,
        TrainingTimeCallback(),
        PrintEpochCallback(),
    ]

    trainloader = build_datamodule_loader(opt)
    trainer = build_trainer(opt, logger, callbacks)

    resume_ckpt_path = None
    if opt.resume_from:
        resume_ckpt_path = os.path.join(opt.ckpt_dir, opt.resume_from, "last.ckpt")
        logger.info(f"Resuming training from checkpoint: {resume_ckpt_path}") 

    logger.info("Starting training...")
    trainer.fit(
        model=model,
        train_dataloaders=trainloader,
        ckpt_path=resume_ckpt_path,
    )

    logger.info("=" * 50)  # ✅
    logger.info("Training Summary")
    logger.info("=" * 50)
    logger.info(f"Epochs completed: {trainer.current_epoch}")
    logger.info(f"Model checkpoints saved to: {checkpoint_path}")
    logger.info(f"Logs saved to: {log_dir}")
    logger.info("=" * 50)


if __name__ == "__main__":
    train_opt = train_options()
    train_opt.time_stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    seed_everything(train_opt.seed, workers=True)
    main(train_opt)
