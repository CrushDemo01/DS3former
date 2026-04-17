import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vgg import Vgg19
from models.base_block import SSIMLoss


def compute_grad(img):
    gradx = img[..., 1:, :] - img[..., :-1, :]
    grady = img[..., 1:] - img[..., :-1]
    return gradx, grady


class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss()

    def forward(self, predict, target):
        predict_gradx, predict_grady = compute_grad(predict)
        target_gradx, target_grady = compute_grad(target)
        return self.loss(predict_gradx, target_gradx) + self.loss(
            predict_grady, target_grady
        )


class MultipleLoss(nn.Module):
    def __init__(self, losses, weight=None):
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weight = weight or [1 / len(self.losses)] * len(self.losses)

    def forward(self, predict, target):
        total_loss = 0
        for weight, loss in zip(self.weight, self.losses):
            total_loss += loss(predict, target) * weight
        return total_loss


class MeanShift(nn.Conv2d):
    def __init__(self, data_mean, data_std, data_range=1, norm=True):
        c = len(data_mean)
        super().__init__(c, c, kernel_size=1)
        std = torch.tensor(data_std)
        self.weight.data = torch.eye(c).view(c, c, 1, 1)
        if norm:
            self.weight.data.div_(std.view(c, 1, 1, 1))
            self.bias.data = -1 * data_range * torch.tensor(data_mean)
            self.bias.data.div_(std)
        else:
            self.weight.data.mul_(std.view(c, 1, 1, 1))
            self.bias.data = data_range * torch.tensor(data_mean)
        self.requires_grad_(False)


class VGGLoss(nn.Module):
    def __init__(self, vgg=None, weights=None, indices=None, normalize=True):
        super().__init__()
        self.vgg = vgg
        self.criterion = nn.L1Loss()
        self.weights = weights or [1.0 / 2.6, 1.0 / 4.8, 1.0 / 3.7, 1.0 / 5.6, 10 / 1.5]
        self.indices = indices or [2, 7, 12, 21, 30]
        self.normalize = (
            MeanShift([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], norm=True)
            if normalize
            else None
        )

    def forward(self, x, y):
        if self.normalize is not None:
            self.normalize = self.normalize.to(x.device)
            x = self.normalize(x.float())
            y = self.normalize(y.float())

        active_indices = [
            self.indices[i] for i, w in enumerate(self.weights) if w > 0
        ]
        x_vgg = self.vgg(x, active_indices)
        y_vgg = self.vgg(y, active_indices)

        loss = 0
        for i in range(len(x_vgg)):
            loss += self.weights[i] * self.criterion(x_vgg[i], y_vgg[i].detach())
        return loss


class ReconsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()

    def forward(self, outputs, input_i):
        total_output = torch.zeros_like(input_i)
        for output in outputs:
            total_output += output
        return self.criterion(total_output, input_i)


class ExclusionLoss(nn.Module):
    def __init__(self, level=3, eps=1e-6):
        super().__init__()
        self.level = level
        self.eps = eps

    def forward(self, img_t, img_r):
        grad_x_loss = []
        grad_y_loss = []

        for _ in range(self.level):
            grad_x_t, grad_y_t = compute_grad(img_t)
            grad_x_r, grad_y_r = compute_grad(img_r)

            alphax = (2.0 * torch.mean(torch.abs(grad_x_t))) / (
                torch.mean(torch.abs(grad_x_r)) + self.eps
            )
            alphay = (2.0 * torch.mean(torch.abs(grad_y_t))) / (
                torch.mean(torch.abs(grad_y_r)) + self.eps
            )

            gradx1_s = (torch.sigmoid(grad_x_t) * 2) - 1
            grady1_s = (torch.sigmoid(grad_y_t) * 2) - 1
            gradx2_s = (torch.sigmoid(grad_x_r * alphax) * 2) - 1
            grady2_s = (torch.sigmoid(grad_y_r * alphay) * 2) - 1

            grad_x_loss.append(
                ((torch.mean(gradx1_s.pow(2) * gradx2_s.pow(2))) + self.eps) ** 0.25
            )
            grad_y_loss.append(
                ((torch.mean(grady1_s.pow(2) * grady2_s.pow(2))) + self.eps) ** 0.25
            )

            img_t = F.interpolate(img_t, scale_factor=0.5, mode="bilinear")
            img_r = F.interpolate(img_r, scale_factor=0.5, mode="bilinear")

        loss_gradxy = torch.sum(sum(grad_x_loss) / 3) + torch.sum(sum(grad_y_loss) / 3)
        return loss_gradxy / 2


def init_useful_loss(opt, vgg_model):
    loss_dic = {}
    loss_dic["pixel"] = MultipleLoss([nn.MSELoss(), GradientLoss()], [0.3, 0.6])
    loss_dic["ssim"] = SSIMLoss()
    loss_dic["exclu"] = ExclusionLoss(level=3)
    loss_dic["recons"] = ReconsLoss()
    loss_dic["vgg"] = VGGLoss(vgg_model)
    loss_dic["l1"] = nn.L1Loss()
    loss_dic["l2"] = nn.MSELoss()
    loss_dic["grad"] = GradientLoss()
    return loss_dic
