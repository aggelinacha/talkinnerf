# TalkinNeRF: Animatable Neural Fields for Full-Body Talking Humans

### Unofficial Implementation of TalkinNeRF (2024)

### [Project Page](https://aggelinacha.github.io/MIGS/) | [Paper](https://arxiv.org/abs/2409.16666)

<img src="./teaser.png" width="800"/> 



# Installation

This repo is based on HumanNeRF: https://github.com/chungyiweng/humannerf/.

Please follow their intructions to configure the environment and download the prerequisites. In addition to SMPL, you will need SMPL-X: https://smpl-x.is.tue.mpg.de/.


# Data

In addition to ZJU-Mocap dataset (see [HumanNeRF](https://github.com/chungyiweng/humannerf/)), you can also use the Casual Conversations dataset: https://ai.meta.com/research/publications/towards-measuring-fairness-in-ai-the-casual-conversations-dataset/.


# Train & Test

Example training for a single identity:
```shell
python train_humannerf_smplx.py --data /path/to/data/all_identities/id_1/
```

Example training for multiple identities:
```shell
python train_humannerf_smplx_multi.py --data /path/to/data/all_identities/
```

Correspondingly, use the test scripts (see also the usage of run.py of [HumanNeRF](https://github.com/chungyiweng/humannerf/)).


# Citation
```bibtex
    @inproceedings{chatziagapi2024talkinnerf,
        title={TalkinNeRF: Animatable Neural Fields for Full-Body Talking Humans},
        author={Aggelina Chatziagapi and Bindita Chaudhuri and Amit Kumar and Rakesh Ranjan and Dimitris Samaras and Nikolaos Sarafianos},
        year={2024},
        booktitle={ECCV},
    }
```