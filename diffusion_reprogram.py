import torch
from diffusers import UNet2DConditionModel

from models.conv2d_learn import RobustLearnConv2d


def load_reprogrammed_diffusion():
    model = UNet2DConditionModel.from_pretrained(
        "google/ddpm-cifar10-32"
    )

    # Reprogram first convolution layer
    model.conv_in = RobustLearnConv2d(model.conv_in)

    return model.cuda()
