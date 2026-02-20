import torch
import torch.nn as nn

from .utils import initseq


class CanonicalMLP(nn.Module):
    def __init__(
        self,
        mlp_depth=8,
        mlp_width=256,
        input_ch=3,
        output_ch=4,
        condition_code_size=0,
        skips=None,
        init_small=False,
    ):
        super(CanonicalMLP, self).__init__()

        if skips is None:
            skips = [4]

        self.mlp_depth = mlp_depth
        self.mlp_width = mlp_width
        self.input_ch = input_ch

        pts_block_mlps = [
            nn.Linear(input_ch + condition_code_size, mlp_width),
            nn.ReLU(),
        ]

        layers_to_cat_input = []
        for i in range(mlp_depth - 1):
            if i in skips:
                layers_to_cat_input.append(len(pts_block_mlps))
                pts_block_mlps += [
                    nn.Linear(mlp_width + input_ch, mlp_width),
                    nn.ReLU(),
                ]
            else:
                pts_block_mlps += [nn.Linear(mlp_width, mlp_width), nn.ReLU()]
        self.layers_to_cat_input = layers_to_cat_input

        self.pts_linears = nn.ModuleList(pts_block_mlps)
        initseq(self.pts_linears)

        # output: rgb + sigma (density)
        self.output_linear = nn.Sequential(nn.Linear(mlp_width, output_ch))
        initseq(self.output_linear)

        if init_small:
            # init the weights of the last layer as very small value
            # -- at the beginning, we hope non-rigid offsets are zeros
            init_val = 1e-5
            self.output_linear[-1].weight.data.uniform_(-init_val, init_val)
            self.output_linear[-1].bias.data.zero_()

        # self.seg_linear = None
        # if output_ch > 4:
        #     self.output_linear = nn.Sequential(nn.Linear(mlp_width, 4))
        #     initseq(self.output_linear)
        #     self.seg_linear = nn.Sequential(nn.Linear(mlp_width, output_ch - 4))
        #     initseq(self.seg_linear)
        # else:
        #     self.output_linear = nn.Sequential(nn.Linear(mlp_width, output_ch))
        #     initseq(self.output_linear)

    def forward(self, pos_embed, condition_code=None):
        if condition_code is None:
            h = pos_embed
        else:
            h = torch.cat([pos_embed, condition_code], dim=-1)
        for i, _ in enumerate(self.pts_linears):
            if i in self.layers_to_cat_input:
                h = torch.cat([pos_embed, h], dim=-1)
            h = self.pts_linears[i](h)

        outputs = self.output_linear(h)

        # if self.seg_linear is not None:
        #     seg = self.seg_linear(h)
        #     outputs = torch.cat((outputs, seg), dim=-1)

        return outputs
