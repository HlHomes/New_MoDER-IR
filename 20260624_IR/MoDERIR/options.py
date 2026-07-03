import argparse
import os
import pathlib


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "y", "1"):
        return True
    if value in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def add_common_options(parser):
    # Run
    parser.add_argument("--model", type=str, default="model", choices=["model", "model_s"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accum_grad", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=12)
    

    # Optimizer and scheduler
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_epochs", type=int, default=10)

    # Lightning / distributed
    parser.add_argument("--num_gpus", type=int, default=4)
    parser.add_argument("--strategy", type=str, default="ddp_find_unused_parameters_true")
    parser.add_argument("--precision", type=str, default="bf16-mixed")
    parser.add_argument("--deterministic", type=str2bool, default=True)
    parser.add_argument("--log_every_n_steps", type=int, default=200)
    parser.add_argument("--save_every_n_epochs", type=int, default=5)

    # Data hooks kept for the user's dataset code.
    parser.add_argument("--de_type", nargs="+", default=None)
    parser.add_argument(
        "--trainset",
        type=str,
        default="standard",
        help="Dataset to use. Supports 'standard', 'CDD11_all/single/double/triple', or any CDD11_<folder_name> format."
    )
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--data_file_dir", type=str, default=os.path.join(pathlib.Path.home(), "datasets"))
    parser.add_argument("--output_path", type=str, default="output/")
    parser.add_argument("--benchmarks", nargs="+", default=None)
    parser.add_argument("--save_results", action="store_true")

    # Logging and checkpoints
    parser.add_argument("--wblogger", action="store_true")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument('--fine_tune_from', type=str, default=None, help='Fine-tune from checkpoint.')
    parser.add_argument("--checkpoint_id", type=str, default=None)
    return parser


def model_options(parser, *, base_dim):
    parser.add_argument("--in_channels", type=int, default=3)
    parser.add_argument("--out_channels", type=int, default=3)
    parser.add_argument("--base_dim", type=int, default=base_dim)
    parser.add_argument("--encoder_blocks", nargs=4, type=int, default=[4, 6, 6, 8])
    parser.add_argument("--decoder_blocks", nargs=3, type=int, default=[4, 4, 2])
    parser.add_argument("--refinement_blocks", type=int, default=1)
    parser.add_argument("--ffn_expansion_factor", type=float, default=2)

    parser.add_argument("--modra_num_experts", type=int, default=4)
    parser.add_argument("--modra_top_k", type=int, default=2)
    parser.add_argument("--modra_region_sizes", nargs=8, type=int, default=None)
    parser.add_argument("--modra_overlap_ratios", nargs=8, type=float, default=None)
    parser.add_argument("--modra_top_ks", nargs=8, type=int, default=None)
    parser.add_argument("--noisy_gating", type=str2bool, default=True)
    return parser


def add_loss_options(parser):
    parser.add_argument("--lambda_fft", type=float, default=0.1)
    parser.add_argument("--lambda_modra_balance", type=float, default=0.01)
    return parser


def build_parser():
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--model", type=str, default="model", choices=["model", "model_s"])
    base_args, _ = probe.parse_known_args()

    parser = argparse.ArgumentParser()
    add_common_options(parser)

    if base_args.model == "model_s":
        model_options(parser, base_dim=32)
    else:
        model_options(parser, base_dim=48)

    add_loss_options(parser)
    return parser


def validate_options(options):
    if options.accum_grad < 1:
        raise ValueError("accum_grad must be >= 1.")
    if options.accum_grad > 1:
        options.batch_size = max(options.batch_size // options.accum_grad, 1)

    if options.modra_top_k < 1 or options.modra_top_k > options.modra_num_experts:
        raise ValueError("modra_top_k must satisfy 1 <= modra_top_k <= modra_num_experts.")
    if options.modra_top_ks is not None:
        invalid = [k for k in options.modra_top_ks if k < 1 or k > options.modra_num_experts]
        if invalid:
            raise ValueError("Each value in modra_top_ks must satisfy 1 <= top_k <= modra_num_experts.")

    return options


def train_options():
    parser = build_parser()
    options = parser.parse_args()
    return validate_options(options)
