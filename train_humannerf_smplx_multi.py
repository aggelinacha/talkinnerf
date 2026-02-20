import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import argparse
from torch.utils.data import DataLoader

from configs.config import cfg
from datasets.dataloader_humannerf_smplx import MultiHumanNeRFDataset
from nets.humannerf_smplx_multi import Network

from trainer.optimizer import get_optimizer
from trainer.trainer_humannerf_smplx import Trainer


def main(args):
    dataset = MultiHumanNeRFDataset(
        args,
        ray_shoot_mode="patch",
    )
    train_loader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=False)
    prog_dataset = MultiHumanNeRFDataset(args, bgcolor=cfg.bgcolor)
    prog_loader = DataLoader(prog_dataset, batch_size=1, shuffle=True, drop_last=False)

    model = Network(identities=dataset.identities)
    model.cuda()
    optimizer = get_optimizer(model)

    trainer = Trainer(args, model, optimizer, prog_loader)

    # estimate start epoch
    epoch = trainer.iter // len(train_loader) + 1

    sample_hand_ratio = cfg.patch.sample_hand_ratio

    while True:
        if trainer.iter > cfg.train.maxiter:
            break

        trainer.train(
            epoch=epoch,
            train_dataloader=train_loader,
            sample_hand_ratio=sample_hand_ratio,
        )
        epoch += 1

    trainer.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        help="Training data",
        type=str,
        default="/home/aggelina/data/cc/",
    )
    parser.add_argument(
        "--outdir",
        help="Where to save the results",
        default="/home/aggelina/exp/talkinnerf/multi/",
    )

    args = parser.parse_args()

    cfg.logdir = args.outdir
    os.makedirs(args.outdir, exist_ok=True)

    main(args)
