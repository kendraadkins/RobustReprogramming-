import torch
from torchvision.utils import save_image
from diffusers import DDPMPipeline
from diffusion_reprogram import load_reprogrammed_diffusion


def generate_baseline(n=500, outdir="results/generated_baseline"):
    pipe = DDPMPipeline.from_pretrained("google/ddpm-cifar10-32").to("cuda")
    for i in range(n):
        img = pipe().images[0]
        save_image(torch.tensor(img).permute(2,0,1), f"{outdir}/{i}.png")


def generate_reprogrammed(n=500, outdir="results/generated_reprogrammed"):
    pipe = DDPMPipeline.from_pretrained("google/ddpm-cifar10-32").to("cuda")
    pipe.unet = load_reprogrammed_diffusion()

    for i in range(n):
        img = pipe().images[0]
        save_image(torch.tensor(img).permute(2,0,1), f"{outdir}/{i}.png")
