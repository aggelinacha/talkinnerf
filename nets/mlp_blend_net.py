import torch
import torch.nn as nn
import torch.nn.functional as F


# default tensorflow initialization of linear layers
def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight.data)
        if m.bias is not None:
            nn.init.zeros_(m.bias.data)


def fused_mean_variance(x, weight):
    mean = torch.sum(x * weight, dim=2, keepdim=True)
    var = torch.sum(weight * (x - mean) ** 2, dim=2, keepdim=True)
    return mean, var


class BlendNet(nn.Module):
    def __init__(self, in_feat_ch=32, n_samples=64, **kwargs):
        super(BlendNet, self).__init__()
        # self.cfg = cfg
        activation_func = nn.ReLU(inplace=False)
        self.n_samples = n_samples
        self.vis_fc = nn.Sequential(
            nn.Linear(5, 32),
            activation_func,
            nn.Linear(32, 1),
            activation_func,
        )
        self.weight_fc = nn.Sequential(
            nn.Linear(36, 36),
            activation_func,
            nn.Linear(36, 1),
            activation_func,
        )
        self.compress_fc = nn.Sequential(
            nn.Linear(35, 64),
            activation_func,
            nn.Linear(64, 35),
        )
        self.vis_fc.apply(weights_init)
        self.weight_fc.apply(weights_init)

        last_layer = self.compress_fc[-1]
        init_val = 1e-5
        last_layer.weight.data.uniform_(-init_val, init_val)
        last_layer.bias.data.zero_()

    def forward(self, rgb_feat):
        """
        params: @rgb_feat: rgbs and image features [n_rays, n_samples, n_views, n_feat]
        return: blend rgb_feat [n_rays, n_samples, 35]
        """

        global_feat = torch.cat(
            [rgb_feat, torch.zeros(list(rgb_feat.shape[:-1]) + [1]).to(rgb_feat)],
            dim=-1,
        )
        blend_weight = self.weight_fc(global_feat)
        blend_weight = F.softmax(blend_weight, dim=-2)
        rgb_feat = torch.sum(rgb_feat * blend_weight, dim=-2)

        return rgb_feat
