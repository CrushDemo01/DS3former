import torch.nn as nn
from torch.nn import init


def _weights_init_normal(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        init.normal_(m.weight.data, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def _weights_init_xavier(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        init.xavier_normal_(m.weight.data, gain=0.02)
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def _weights_init_kaiming(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def _weights_init_orthogonal(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        init.orthogonal_(m.weight.data, gain=1)
    elif isinstance(m, nn.BatchNorm2d):
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type="normal"):
    print(f"[i] initialization method [{init_type}]")
    if init_type == "normal":
        net.apply(_weights_init_normal)
    elif init_type == "xavier":
        net.apply(_weights_init_xavier)
    elif init_type == "kaiming":
        net.apply(_weights_init_kaiming)
    elif init_type == "orthogonal":
        net.apply(_weights_init_orthogonal)
    elif init_type == "edsr":
        # Keep compatibility with previous configs that skip explicit init.
        pass
    else:
        raise NotImplementedError(
            f"initialization method [{init_type}] is not implemented"
        )


def print_network(net):
    num_params = sum(p.numel() for p in net.parameters())
    print("Network Architecture:", type(net).__name__)
    print(f"Total number of parameters: {num_params},{num_params / (1024 * 1024):.3f}Mb")
