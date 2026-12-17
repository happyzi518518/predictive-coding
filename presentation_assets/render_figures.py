"""Rebuild all presentation panels, appendices and the PNG contact sheet."""

import argparse
from pathlib import Path
import torch

from figure_style import HERE, preview
from figures_cifar import cifar, overview, step_check
from figures_mnist import all_mnist, diversity, fig7, mnist_trajectory, sun_mnist
from figures_synthetic import access, paired_modes, sampling, sun_decay, type_models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--cifar-source",type=Path,default=HERE/"appendix"/"cifar_replay")
    parser.add_argument("--cifar-step-source",type=Path,default=HERE/"appendix"/"cifar_step_check")
    args=parser.parse_args()
    out=args.out.resolve()
    assert out.is_relative_to(HERE)
    torch.set_num_threads(2)
    for name,render in (
        ("overview",lambda:overview(out)),
        ("CIFAR",lambda:cifar(out,args.cifar_source.resolve())),
        ("CIFAR step check",lambda:step_check(out,args.cifar_source.resolve(),args.cifar_step_source.resolve())),
        ("Sun linear",lambda:sun_decay(out)),
        ("Sun MNIST",lambda:sun_mnist(out)),
        ("multimodal transition",lambda:paired_modes(out)),
        ("Ganjidoost synthetic",lambda:type_models(out)),
        ("Ganjidoost MNIST",lambda:fig7(out)),
        ("Type III access",lambda:access(out)),
        ("Type III sampling",lambda:sampling(out)),
        ("MNIST trajectory",lambda:mnist_trajectory(out)),
        ("MNIST diversity",lambda:diversity(out)),
        ("all MNIST images",lambda:all_mnist(out)),
    ):
        render()
        print(name,flush=True)
    preview(out)


if __name__=="__main__":
    main()
