import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
import numpy as np

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config import cfg

from datasets.dataloader_humannerf_smplx import MultiHumanNeRFDataset

from datasets.utils.image_util import (
    ImageWriter,
    to_8b3ch_image,
    to_8b_image,
)
from nets.humannerf_smplx_multi import Network

from utils.train_utils import cpu_data_to_gpu

EXCLUDE_KEYS_TO_GPU = ["frame_name", "img_width", "img_height", "ray_mask", "identity"]


def load_network(identities):
    model = Network(identities=identities)
    ckpt_path = os.path.join(cfg.logdir, f"{cfg.load_net}.tar")
    ckpt = torch.load(ckpt_path, map_location="cuda")
    model.load_state_dict(ckpt["network"], strict=False)
    model.identities = ckpt["identities"]
    print("load network from ", ckpt_path)
    return model.cuda(), ckpt["iter"]


def create_dataloader(args, test_poses=None):
    dataset = MultiHumanNeRFDataset(
        args,
        bgcolor=cfg.bgcolor,
        ray_shoot_mode="image",
        test_poses=test_poses,
        test=True,
        freeview=(args.type == "freeview"),
        frame_idx_freeview=args.frame_idx_freeview,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, drop_last=False)
    return dataloader, dataset.identities


def unpack_alpha_map(alpha_vals, ray_mask, width, height):
    alpha_map = np.zeros((height * width), dtype="float32")
    alpha_map[ray_mask] = alpha_vals
    return alpha_map.reshape((height, width))


def unpack_to_image(width, height, ray_mask, bgcolor, rgb, alpha, truth=None):
    rgb_image = np.full((height * width, 3), bgcolor, dtype="float32")
    truth_image = np.full((height * width, 3), bgcolor, dtype="float32")

    rgb_image[ray_mask] = rgb
    rgb_image = to_8b_image(rgb_image.reshape((height, width, 3)))

    if truth is not None:
        truth_image[ray_mask] = truth
        truth_image = to_8b_image(truth_image.reshape((height, width, 3)))

    alpha_map = unpack_alpha_map(alpha, ray_mask, width, height)
    alpha_image = to_8b3ch_image(alpha_map)

    return rgb_image, alpha_image, truth_image


def _freeview(args, test_poses=None, data_type="freeview", folder_name=None):
    cfg.perturb = 0.0

    test_loader, ids = create_dataloader(args, test_poses=test_poses)

    model, iter_val = load_network(ids)
    folder_name = folder_name + "_iter{}".format(iter_val)
    writer = ImageWriter(
        output_dir=os.path.join(cfg.logdir, cfg.load_net), exp_name=folder_name
    )

    model.eval()
    for batch in tqdm(test_loader):
        for k, v in batch.items():
            batch[k] = v[0]

        data = cpu_data_to_gpu(batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)

        with torch.no_grad():
            net_output = model(**data, iter_val=iter_val)

        rgb = net_output["rgb"]
        alpha = net_output["alpha"]

        width = batch["img_width"]
        height = batch["img_height"]
        ray_mask = batch["ray_mask"]
        target_rgbs = batch.get("target_rgbs", None)

        rgb_img, alpha_img, _ = unpack_to_image(
            width,
            height,
            ray_mask,
            np.array(cfg.bgcolor) / 255.0,
            rgb.data.cpu().numpy(),
            alpha.data.cpu().numpy(),
        )

        imgs = [rgb_img]
        if cfg.show_truth and target_rgbs is not None:
            target_rgbs = to_8b_image(target_rgbs.numpy())
            imgs.append(target_rgbs)
        if cfg.show_alpha:
            imgs.append(alpha_img)

        img_out = np.concatenate(imgs, axis=1)
        writer.append(img_out)

    writer.finalize()


def run_freeview(args, test_poses=None, folder_name="freeview"):
    _freeview(
        args,
        data_type="freeview",
        folder_name=folder_name,
        test_poses=test_poses,
    )


def run_tpose():
    cfg.ignore_non_rigid_motions = True
    _freeview(
        data_type="tpose",
        folder_name="tpose" if not cfg.render_folder_name else cfg.render_folder_name,
    )


def run_movement(args, render_folder_name="movement", test_poses=None):
    cfg.perturb = 0.0

    test_loader, ids = create_dataloader(args, test_poses=test_poses)

    model, iter_val = load_network(ids)
    render_folder_name = render_folder_name + "_iter{}".format(iter_val)
    writer = ImageWriter(
        output_dir=os.path.join(cfg.logdir, cfg.load_net), exp_name=render_folder_name
    )

    model.eval()
    for idx, batch in enumerate(tqdm(test_loader)):
        for k, v in batch.items():
            batch[k] = v[0]

        data = cpu_data_to_gpu(batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)

        with torch.no_grad():
            net_output = model(**data, iter_val=iter_val)

        rgb = net_output["rgb"]
        alpha = net_output["alpha"]

        width = batch["img_width"]
        height = batch["img_height"]
        ray_mask = batch["ray_mask"]

        gt_img = data["img"].cpu().numpy()
        gt_mask = data["alpha"].cpu().numpy()

        rgb_img, alpha_img, truth_img = unpack_to_image(
            width,
            height,
            ray_mask,
            np.array(cfg.bgcolor) / 255.0,
            rgb.data.cpu().numpy(),
            alpha.data.cpu().numpy(),
            batch["target_rgbs"],
        )

        # rgb_img = (rgb_img * gt_mask) + (1 - gt_mask) * gt_img
        # rgb_img = (rgb_img * gt_mask) + (1 - gt_mask) * np.ones_like(gt_img) * 255.
        # rgb_img = rgb_img.astype(np.uint8)

        imgs = [rgb_img]
        if cfg.show_truth:
            imgs.append(truth_img)
        if cfg.show_alpha:
            imgs.append(alpha_img)

        img_out = np.concatenate(imgs, axis=1)
        writer.append(img_out, img_name=f"{idx:06d}")

    writer.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        help="Test data",
        type=str,
        default="/home/aggelina/data/cc/",
    )
    parser.add_argument(
        "--outdir",
        help="Where to save the results",
        default="/home/aggelina/exp/talkinnerf/multi/",
    )
    parser.add_argument("--type", default="movement")
    parser.add_argument("--identity", default="1149_13")
    parser.add_argument("--test_subject", default=None)
    parser.add_argument("--frame_idx_freeview", default=723, type=int)

    args = parser.parse_args()

    cfg.logdir = args.outdir
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    test_poses = None

    def load_data_expose(data_paths):
        data = {}
        print("Loading data...")
        for i, path in enumerate(data_paths):
            data_for_frame = np.load(path, allow_pickle=True)
            print(path)
            for key, value in data_for_frame.items():
                if key in ["fname", "full_pose"]:
                    continue
                if i == 0:
                    data[key] = [value]
                else:
                    data[key].append(value)
        for key, value in data.items():
            data[key] = np.array(value).astype(np.float32)
        return data

    test_subject = args.identity if args.test_subject is None else args.test_subject
    
    if args.test_subject is not None:
        pose_path = os.path.join(args.data, f"{test_subject}/expose/")
        data_paths = [
            os.path.join(pose_path, fname)
            for fname in os.listdir(pose_path)
            if fname.endswith(".npz")
        ]
        test_poses = load_data_expose(data_paths)

    if args.type == "movement":
        run_movement(
            args,
            render_folder_name=f"movement_{args.identity}_{test_subject}",
            test_poses=test_poses,
        )
    elif args.type == "freeview":
        run_freeview(
            args,
            test_poses=test_poses,
            folder_name=f"freeview_{args.frame_idx_freeview}",
        )
