import os

import numpy as np

import torch
import torch.nn as nn

from lpips import LPIPS
from PIL import Image

from tqdm import tqdm

from configs.config import cfg

from datasets.utils.image_util import tile_images, to_3ch_image, to_8b_image

from utils.train_utils import cpu_data_to_gpu, Timer
from trainer.exp_decay import update_lr


img2mse = lambda x, y: torch.mean((x - y) ** 2)
img2l1 = lambda x, y: torch.mean(torch.abs(x - y))
to8b = lambda x: (255.0 * np.clip(x, 0.0, 1.0)).astype(np.uint8)

EXCLUDE_KEYS_TO_GPU = [
    "frame_name",
    "img_width",
    "img_height",
    "target_rgbs",
    "target_seg",
    "identity",
]

N_CLASSES = 5


def _unpack_imgs(rgbs, seg, patch_masks, bgcolor, targets, targets_seg, div_indices):
    N_patch = len(div_indices) - 1
    assert patch_masks.shape[0] == N_patch
    assert targets.shape[0] == N_patch

    patch_imgs = bgcolor.expand(targets.shape).clone()  # (N_patch, H, W, 3)
    if seg is not None:
        patch_seg = torch.zeros(list(targets_seg.shape) + [seg.shape[-1]]).to(
            seg.device
        )
    else:
        patch_seg = None
    for i in range(N_patch):
        patch_imgs[i, patch_masks[i]] = rgbs[div_indices[i] : div_indices[i + 1]]
        if seg is not None:
            patch_seg[i, patch_masks[i]] = seg[div_indices[i] : div_indices[i + 1]]

    return patch_imgs, patch_seg


def scale_for_lpips(image_tensor):
    return image_tensor * 2.0 - 1.0


def set_requires_grad(nets, requires_grad=False):
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad


class Trainer(object):
    def __init__(self, args, network, optimizer, prog_dataloader):
        print("\n********** Init Trainer ***********")

        # network = network.cuda() #.deploy_mlps_to_secondary_gpus()
        self.network = network

        self.optimizer = optimizer
        self.update_lr = update_lr

        if cfg.resume and Trainer.ckpt_exists(cfg.load_net):
            self.load_ckpt(f"{cfg.load_net}")
        else:
            self.iter = 0
            self.save_ckpt("init")
            self.iter = 1

        self.timer = Timer()

        if "lpips" in cfg.train.lossweights.keys():
            self.lpips = LPIPS(net="vgg").cuda()
            set_requires_grad(self.lpips, requires_grad=False)
            # self.lpips = nn.DataParallel(self.lpips).cuda()

        # print("Load Progress Dataset ...")
        # # dataset = HumanNeRFDataset(
        # #     config,
        # #     args.logdir,
        # #     speakers=args.speakers,
        # #     split="test",
        # #     bgcolor=cfg.bgcolor,
        # #     n_seq=args.n_seq,
        # # )
        # dataset = HumanNeRFDataset(args, bgcolor=cfg.bgcolor)
        # self.prog_dataloader = DataLoader(
        #     dataset, batch_size=1, shuffle=True, drop_last=False
        # )
        # print("************************************")
        self.prog_dataloader = prog_dataloader

    @staticmethod
    def get_ckpt_path(name):
        return os.path.join(cfg.logdir, f"{name}.tar")

    @staticmethod
    def ckpt_exists(name):
        return os.path.exists(Trainer.get_ckpt_path(name))

    ######################################################3
    ## Training

    def get_img_rebuild_loss(self, loss_names, rgb, target, seg, target_seg):
        losses = {}

        if "mse" in loss_names:
            losses["mse"] = img2mse(rgb, target)

        if "mse_hands" in loss_names and (target_seg == 1).sum().item() > 0:
            losses["mse_hands"] = img2mse(rgb[target_seg == 1], target[target_seg == 1])

        if "seg" in loss_names:
            seg = seg.permute(0, 3, 1, 2)
            # weight = torch.tensor([1, 5, 2, 0.5]).to(seg.device)
            losses["seg"] = nn.CrossEntropyLoss()(seg, target_seg.long())

        if "l1" in loss_names:
            losses["l1"] = img2l1(rgb, target)

        if "lpips" in loss_names:
            lpips_loss = self.lpips(
                scale_for_lpips(rgb.permute(0, 3, 1, 2)),
                scale_for_lpips(target.permute(0, 3, 1, 2)),
            )
            losses["lpips"] = torch.mean(lpips_loss)

        return losses

    def get_loss(
        self, net_output, patch_masks, bgcolor, targets, targets_seg, div_indices
    ):
        lossweights = cfg.train.lossweights
        loss_names = list(lossweights.keys())

        rgb = net_output["rgb"]
        seg = net_output["seg"] if "seg" in net_output else None
        rgb, seg = _unpack_imgs(
            rgb, seg, patch_masks, bgcolor, targets, targets_seg, div_indices
        )
        losses = self.get_img_rebuild_loss(
            loss_names,
            rgb,
            targets,
            seg,
            targets_seg,
        )

        train_losses = [
            weight * losses[k] for k, weight in lossweights.items() if k in losses
        ]

        loss_dict = {loss_names[i]: train_losses[i] for i in range(len(train_losses))}

        if net_output.__contains__("loss_consis"):
            loss_consis = net_output["loss_consis"]
            if not torch.isnan(loss_consis):
                loss_dict.update({"loss_consis": loss_consis})
                train_losses.append(loss_consis)

        return sum(train_losses), loss_dict

    def train_begin(self, train_dataloader):
        assert train_dataloader.batch_size == 1

        self.network.train()
        cfg.perturb = cfg.train.perturb

    def train_end(self):
        pass

    def train(self, epoch, train_dataloader, sample_hand_ratio):
        self.train_begin(train_dataloader=train_dataloader)

        self.timer.begin()
        for batch_idx, batch in enumerate(train_dataloader):
            if self.iter > cfg.train.maxiter:
                break

            if self.iter < cfg.hand_mlp.kick_in_iter:
                cfg.patch.sample_hand_ratio = 0.0
            else:
                if self.iter < 20000:
                    cfg.patch.sample_hand_ratio = 0.2
                    cfg.patch.sample_arm_ratio = 0.2
                elif self.iter < 40000:
                    cfg.patch.sample_hand_ratio = 0.2
                    cfg.patch.sample_arm_ratio = 0.6
                elif self.iter < 60000:
                    cfg.patch.sample_hand_ratio = 0.4
                    cfg.patch.sample_arm_ratio = 0.4
                elif self.iter < 100000:
                    cfg.patch.sample_hand_ratio = 0.8
                    cfg.patch.sample_arm_ratio = 0.2
                else:
                    cfg.patch.sample_hand_ratio = 0.2
                    cfg.patch.sample_arm_ratio = 0.0

            self.optimizer.zero_grad()

            # only access the first batch as we process one image one time
            for k, v in batch.items():
                batch[k] = v[0]
            # import pdb; pdb.set_trace()

            batch["iter_val"] = torch.full((1,), self.iter)
            data = cpu_data_to_gpu(batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)

            net_output = self.network(**data)

            train_loss, loss_dict = self.get_loss(
                net_output=net_output,
                patch_masks=data["patch_masks"],
                bgcolor=data["bgcolor"] / 255.0,
                targets=data["target_patches"],
                targets_seg=data["target_patches_seg"],
                div_indices=data["patch_div_indices"],
            )

            train_loss.backward()
            self.optimizer.step()

            if self.iter % cfg.train.log_interval == 0:
                loss_str = f"Loss: {train_loss.item():.4f} ["
                for k, v in loss_dict.items():
                    loss_str += f"{k}: {v.item():.4f} "
                loss_str += "]"

                log_str = "Epoch: {} [Iter {}, {}/{} ({:.0f}%), {}] {}"
                log_str = log_str.format(
                    epoch,
                    self.iter,
                    batch_idx * cfg.train.batch_size,
                    len(train_dataloader.dataset),
                    100.0 * batch_idx / len(train_dataloader),
                    self.timer.log(),
                    loss_str,
                )
                print(log_str)

            is_reload_model = False
            if (
                self.iter in [100, 300, 1000, 2500]
                or self.iter % cfg.progress.dump_interval == 0
            ):
                is_reload_model = self.progress()

            if not is_reload_model:
                if self.iter % cfg.train.save_checkpt_interval == 0:
                    self.save_ckpt("latest")

                if cfg.save_all:
                    if self.iter % cfg.train.save_model_interval == 0:
                        self.save_ckpt(f"iter_{self.iter}")

                self.update_lr(self.optimizer, self.iter)

                self.iter += 1

    def finalize(self):
        self.save_ckpt("latest")

    ######################################################3
    ## Progress

    def progress_begin(self):
        self.network.eval()
        cfg.perturb = 0.0

    def progress_end(self):
        self.network.train()
        cfg.perturb = cfg.train.perturb

    def progress(self):
        self.progress_begin()

        print("Evaluate Progress Images ...")

        images = []
        is_empty_img = False
        for _idx, batch in enumerate(tqdm(self.prog_dataloader)):
            # only access the first batch as we process one image one time
            for k, v in batch.items():
                batch[k] = v[0]

            width = batch["img_width"]
            height = batch["img_height"]
            ray_mask = batch["ray_mask"]

            rendered = np.full(
                (height * width, 3), np.array(cfg.bgcolor) / 255.0, dtype="float32"
            )
            truth = np.full(
                (height * width, 3), np.array(cfg.bgcolor) / 255.0, dtype="float32"
            )

            batch["iter_val"] = torch.full((1,), self.iter)
            data = cpu_data_to_gpu(
                batch,
                exclude_keys=EXCLUDE_KEYS_TO_GPU,  # + ["target_rgbs"]
            )
            with torch.no_grad():
                net_output = self.network(**data)

            rgb = net_output["rgb"].data.to("cpu").numpy()
            target_rgbs = batch["target_rgbs"]
            if "seg" in net_output:
                seg = net_output["seg"].data.to("cpu").numpy()
                target_seg = batch["target_seg"]

            rendered[ray_mask] = rgb
            truth[ray_mask] = target_rgbs
            if "seg" in net_output:
                seg_pred = np.full(
                    (height * width, N_CLASSES), (N_CLASSES - 1.0), dtype="float32"
                )
                seg_gt = np.full((height * width), (N_CLASSES - 1.0), dtype="float32")
                seg_pred[ray_mask] = seg
                seg_gt[ray_mask] = target_seg

            truth = to_8b_image(truth.reshape((height, width, -1)))
            rendered = to_8b_image(rendered.reshape((height, width, -1)))
            images.append(np.concatenate([rendered, truth], axis=1))

            if "seg" in net_output:
                seg_gt = to_8b_image(
                    to_3ch_image(seg_gt.reshape((height, width)) / (N_CLASSES - 1.0))
                )
                seg_pred = np.argmax(seg_pred, axis=-1)
                seg_pred = to_8b_image(
                    to_3ch_image(seg_pred.reshape((height, width)) / (N_CLASSES - 1.0))
                )
                images.append(np.concatenate([seg_pred, seg_gt], axis=1))

            # check if we create empty images (only at the begining of training)
            if self.iter <= 5000 and np.allclose(
                rendered, np.array(cfg.bgcolor), atol=5.0
            ):
                is_empty_img = True
                break

            if _idx >= 11:
                break

        tiled_image = tile_images(images)

        Image.fromarray(tiled_image).save(
            os.path.join(cfg.logdir, "prog_{:06}.jpg".format(self.iter))
        )

        if is_empty_img:
            print("Produce empty images; reload the init model.")
            self.load_ckpt("init")

        self.progress_end()

        return is_empty_img

    ######################################################3
    ## Utils

    def save_ckpt(self, name):
        path = Trainer.get_ckpt_path(name)
        print(f"Save checkpoint to {path} ...")

        torch.save(
            {
                "iter": self.iter,
                "network": self.network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "identities": (
                    self.network.identities
                    if hasattr(self.network, "identities")
                    else None
                ),
            },
            path,
        )

    def load_ckpt(self, name):
        path = Trainer.get_ckpt_path(name)
        print(f"Load checkpoint from {path} ...")

        ckpt = torch.load(path, map_location="cuda")
        self.iter = ckpt["iter"] + 1

        self.network.load_state_dict(ckpt["network"], strict=False)

        self.optimizer.load_state_dict(ckpt["optimizer"])

        # This is for training a novel identity
        if "identities" in ckpt and ckpt["identities"] is not None:
            self.network.identities = ckpt["identities"]
