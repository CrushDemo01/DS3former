import torch
import torch.nn
import os
import numpy as np
from collections import OrderedDict

import models
import util.util as util
import models.networks as networks
from models import arch


from util.util import tensor2im
from torchvision.utils import save_image
from .base_model import BaseModel
from PIL import Image
from os.path import join
import torch.nn.functional as F


class sota_loss_sirs_base(BaseModel):
    def _init_optimizer(self, optimizers):
        self.optimizers = optimizers
        for optimizer in self.optimizers:
            util.set_opt_param(optimizer, "initial_lr", self.opt.lr)
            util.set_opt_param(optimizer, "weight_decay", self.opt.wd)

    def set_input(self, data, mode="train"):
        target_t = None
        target_r = None
        data_name = None
        mode = mode.lower()
        self.fake_t = None
        self.fake_r = None

        if mode == "train":
            input, target_t, target_r = (
                data["input"],
                data["target_t"],
                data["target_r"],
            )
            fake_t, fake_r = data["fake_t"], data["fake_r"]
            if fake_t is not None:
                fake_t = fake_t.to(device=self.gpu_ids[0])
                fake_r = fake_r.to(device=self.gpu_ids[0])
            self.fake_t = fake_t.float()
            self.fake_r = fake_r.float()
            # scalar_a, scalar_b = data['scalar_a'], data['scalar_b']
        elif mode == "eval":
            input, target_t, target_r, data_name = (
                data["input"],
                data["target_t"],
                data["target_r"],
                data["fn"],
            )
            # scalar_a, scalar_b = data['scalar_a'], data['scalar_b']
        elif mode == "test":
            input, data_name = data["input"], data["fn"]
        else:
            raise NotImplementedError("Mode [%s] is not implemented" % mode)

        if len(self.gpu_ids) > 0:  # transfer data into gpu
            input = input.to(device=self.gpu_ids[0])
            if target_t is not None:
                target_t = target_t.to(device=self.gpu_ids[0])
            if target_r is not None:
                target_r = target_r.to(device=self.gpu_ids[0])
        #     if scalar_a is not None:
        #         scalar_a = scalar_a.view(scalar_a.size(0), 1, 1, 1).to(device=self.gpu_ids[0])
        #     else:
        #         scalar_a = torch.ones(input.size(0), 1, 1, 1).to(device=self.gpu_ids[0])
        #     if scalar_b is not None:
        #         scalar_b = scalar_b.view(scalar_b.size(0), 1, 1, 1).to(device=self.gpu_ids[0])
        #     else:
        #         scalar_b = torch.ones(input.size(0), 1, 1, 1).to(device=self.gpu_ids[0])

        # self.scalar_a = scalar_a.float()
        # self.scalar_b = scalar_b.float()

        self.input = input.float()
        self.target_t = target_t.float()
        self.target_r = target_r.float()
        self.data_name = data_name
        self.issyn = False if "real" in data else True
        # self.aligned = False if 'unaligned' in data else True
        self.aligned = True

    def eval(self, data, savedir=None, suffix=None, pieapp=None):
        # only the 1st input of the whole minibatch would be evaluated
        self._eval()
        self.set_input(data, "eval")

        with torch.no_grad():
            self.forward()
            if self.aligned:
                res = {}
                res["PSNR"] = self.psnr_torch(self.output_t, self.target_t).item()
                res["rPSNR"] = self.psnr_torch(self.output_r, self.target_r).item()
                res["SSIM"] = self.ssim_torch(self.output_t, self.target_t).item()
                res["rSSIM"] = self.ssim_torch(self.output_r, self.target_r).item()
            else:
                res = {}

            if savedir is not None:
                tensor_imgs = self.get_current_visuals()
                # ====== 新增代码：降低分辨率至原图的0.5 ======
                # 检查输入维度是否为4D (batch, channel, height, width)
                if tensor_imgs.dim() == 3:
                    tensor_imgs = tensor_imgs.unsqueeze(0)  # 补充batch维度

                # 使用双线性插值缩小分辨率（scale_factor=0.5）
                tensor_imgs = F.interpolate(
                    tensor_imgs, scale_factor=0.5, mode="bilinear", align_corners=True
                ).squeeze()  # 移除可能的冗余维度
                # ========================================
                if self.data_name is not None:
                    name = os.path.splitext(os.path.basename(self.data_name[0]))[0]
                    # savedir = join(savedir, suffix, name)
                    savedir = join(savedir, suffix)
                    os.makedirs(savedir, exist_ok=True)
                    save_image(
                        tensor_imgs,
                        os.path.join(savedir, name + f"_combined_{self._count}.png"),
                    )
                    # save_image(tensor_imgs, savedir + 'name + f'_combined_{self._count}.png')
                else:
                    if not os.path.exists(join(savedir, "combined_image")):
                        os.makedirs(join(savedir, "combined_image"))
                    save_image(
                        tensor_imgs,
                        os.path.join(
                            savedir, "combined_image", f"combined_{self._count}.png"
                        ),
                    )
                    self._count += 1
            return res

    def test(self, data, savedir=None):
        # only the 1st input of the whole minibatch would be evaluated
        self._eval()
        self.set_input(data, "test")

        if self.data_name is not None and savedir is not None:
            name = os.path.splitext(os.path.basename(self.data_name[0]))[0]
            if not os.path.exists(join(savedir, name)):
                os.makedirs(join(savedir, name))

            if os.path.exists(join(savedir, name, "{}.png".format(self.opt.name))):
                return

        with torch.no_grad():
            output_t = self.forward()
            output_t = tensor2im(output_t)
            if self.data_name is not None and savedir is not None:
                Image.fromarray(output_t.astype(np.uint8)).save(
                    join(savedir, name, "{}.png".format(self.opt.name))
                )
                Image.fromarray(tensor2im(self.input).astype(np.uint8)).save(
                    join(savedir, name, "m_input.png")
                )

    def save_combined_image(self, savedir, imgslist):
        if len(imgslist) == 0:
            return

        # 获取每个图像的宽度和高度
        img_width, img_height = imgslist[0].size  # 使用PIL图像的size属性

        # 计算组合图像的宽度和高度
        num_imgs = len(imgslist)
        num_cols = 2  # 每行两张图片
        num_rows = (num_imgs + 1) // num_cols  # 向上取整得到行数

        combined_width = img_width * num_cols
        combined_height = img_height * num_rows

        combined_img = Image.new("RGB", (combined_width, combined_height))

        # 粘贴每个图像到大图中
        for i, img in enumerate(imgslist):
            row = i // num_cols
            col = i % num_cols
            position = (col * img_width, row * img_height)
            combined_img.paste(img, position)

        # 调整整个图像的大小，使其宽度和高度都减半
        combined_img = combined_img.resize(
            (combined_width // 2, combined_height // 2), Image.LANCZOS
        )

        # 保存最终的图像
        combined_img.save(os.path.join(savedir, "combined_image.png"))

    def saveInterData(self, savedir=None):
        """
        以npy保存imgs和vars
        """
        for i, (ts, rs) in enumerate(zip(self.output_ts, self.output_rs)):
            if ts.shape[-1] == self.output_t.shape[-1]:
                continue

            assert ts.shape[-1] == rs.shape[-1]
            size = ts.shape[-1]

            os.makedirs(os.path.join(savedir, "imgs"), exist_ok=True)

            Image.fromarray(tensor2im(ts).astype(np.uint8)).save(
                join(os.path.join(savedir, "imgs"), "ts_{}.png".format(size))
            )

            Image.fromarray(tensor2im(rs).astype(np.uint8)).save(
                join(os.path.join(savedir, "imgs"), "rs_{}.png".format(size))
            )


class sota_loss_sirs_pt_rr(sota_loss_sirs_base):
    def name(self):
        return "PT_RR"

    def __init__(self):
        self.epoch = 0
        self.iterations = 0
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def print_network(self):
        print("--------------------- Model ---------------------")
        print("##################### NetG #####################")
        networks.print_network(self.network)

    def _eval(self):
        self.network.eval()

    def _train(self):
        self.network.train()

    def initialize(self, opt):
        BaseModel.initialize(self, opt)

        losses = getattr(models, self.opt.loss)
        self.vgg = losses.Vgg19(requires_grad=False).to(self.device)
        self.network = arch.__dict__[self.opt.inet](self.opt).to(self.device)
        if opt.weight_path is not None and not opt.resume:
            self.network.load_state_dict(torch.load(opt.weight_path)["weight"])
        else:
            networks.init_weights(self.network, init_type=opt.init_type)

        if self.isTrain:
            # define loss functions
            loss_dic = losses.init_useful_loss(opt, self.vgg)
            self.loss_dic = {}
            for key, val in loss_dic.items():
                if hasattr(torch, "compile"):
                    try:
                        self.loss_dic[key] = torch.compile(val)
                    except Exception:
                        self.loss_dic[key] = val
                else:
                    self.loss_dic[key] = val
            # loss_dic['vgg'] = losses.VGGLoss(self.vgg)
            # initialize optimizers
            self.optimizer_G = torch.optim.Adam(
                self.network.parameters(),
                lr=opt.lr,
                betas=(0.9, 0.999),
                weight_decay=opt.wd,
            )

            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer_G, T_max=opt.nEpochs, eta_min=opt.lr * 0.1, last_epoch=-1
            )
            self._init_optimizer([self.optimizer_G])

        if opt.resume:
            self.load(self, opt.resume_epoch)
        if opt.no_verbose is False:
            self.print_network()

    def optimize_parameters(self, **kwargs):
        self._train()
        self.forward()

        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()

    def forward(self):
        input_i = self.input
        out_T, out_R, output_ts, output_rs, out_RR = self.network(
            input_i, self.vgg(self.input, indices=[2, 7, 12, 21])
        )

        self.output_t = out_T
        self.output_r = out_R
        self.output_ts = output_ts
        self.output_rs = output_rs
        self.output_rr = out_RR
        return out_T, out_R, out_RR

    def backward_multi_scale(self, criterion, outputs, target, eta=None):
        if eta is None:
            eta = torch.ones(target.size(0), 1, 1, 1).cuda()
        loss = []
        for sr in outputs:
            scale_factor = sr.shape[-1] / target.shape[-1]
            hr_down = F.interpolate(target, scale_factor=scale_factor, mode="bicubic")
            loss.append(criterion(sr * eta, hr_down * eta))
        loss = sum(loss) / len(loss)
        return loss

    def backward_G(self):
        self.loss_value = OrderedDict()
        self.loss_value['mTP'] = self.backward_multi_scale(
                                    self.loss_dic['pixel'], self.output_ts, self.target_t) * 0.5
        self.loss_value['mRP'] = self.backward_multi_scale(
                                    # self.loss_dic['pixel'], self.output_rs, self.target_r) * 0.5
                                    self.loss_dic['pixel'], self.output_rs, self.target_r) * 0.5
        # self.loss_value['mRE'] = 0
        # for i in range(len(self.output_ts)):
        #     scale_factor = self.output_ts[i].shape[-1] / self.input.shape[-1]
        #     lr_down = F.interpolate(self.target_t + self.target_r,
        #                             scale_factor=scale_factor, mode='bicubic')
        #     self.loss_value['mRE'] += \
        #         self.loss_dic['recons']([self.output_ts[i], self.output_rs[i]], lr_down)
        self.loss_value["RE"] = (
            self.loss_dic["recons"](
                [self.output_t, self.output_r, self.output_rr], self.input
            )
            * 0.5
        )

        self.loss_value["EX"] = self.loss_dic["exclu"](self.output_t, self.output_r) * 2

        self.loss_value["Tvgg"] = (
            self.loss_dic["vgg"](self.output_t, self.target_t) * self.opt.lambda_vgg
        )
        
        self.loss_value["Tssim"] = (
            self.loss_dic["ssim"](self.output_t, self.target_t) * 0.2
        )
        self.loss_value["Rssim"] = (
            self.loss_dic["ssim"](self.output_r, self.target_r) * 0.1
        )

        # 确保总损失不是 nan
        if isinstance(self.loss_G, (int, float)):  # 如果 self.loss_G 是标量
            self.loss_G = torch.tensor(
                self.loss_G, dtype=torch.float32, requires_grad=True, device=self.device
            )

        # 确保总损失不是 nan
        if not torch.isnan(self.loss_G).any():
            self.loss_G.backward()
        else:
            print("Total loss is NaN, skipping backward step.")

    def get_current_errors(self):
        ret_errors = OrderedDict()
        ret_errors["all_Loss"] = self.loss_G.item()
        for k, v in self.loss_value.items():
            ret_errors[k] = v.item()
        ret_errors["PSNR"] = self.psnr_torch(self.output_t, self.target_t).item()
        ret_errors["rPSNR"] = self.psnr_torch(self.output_r, self.target_r).item()
        # ret_errors['seed'] = self.opt.seed
        return ret_errors

    def get_current_visuals(self):
        ret_visuals = [self.input]
        # ret_visuals['input'] = tensor2im(self.input).astype(np.uint8)
        if hasattr(self, "output_t"):
            ret_visuals.append(self.output_t)
            # ret_visuals['output_t'] = tensor2im(self.output_t).astype(np.uint8)
        if hasattr(self, "target_t"):
            ret_visuals.append(self.target_t)
            # ret_visuals['target_t'] = tensor2im(self.target_t).astype(np.uint8)
        if hasattr(self, "output_r"):
            ret_visuals.append(self.output_r)
            # ret_visuals['output_r'] = tensor2im(self.output_r).astype(np.uint8)
        if hasattr(self, "target_r"):
            ret_visuals.append(self.target_r)
        if hasattr(self, "output_rr"):
            ret_visuals.append(torch.clip((self.output_rr + 1) / 2, 0.0, 1.0))
            # ret_visuals['target_r'] = tensor2im(self.target_r).astype(np.uint8)
        return torch.cat(ret_visuals, dim=3)

    def load(self, model, resume_epoch=None):
        weight_path = model.opt.weight_path
        state_dict = torch.load(weight_path)
        # if resume_epoch is not None:
        #     model.epoch = resume_epoch
        # else:
        #     model.epoch = state_dict['epoch']
        # model.iterations = state_dict['iterations']
        model.network.load_state_dict(state_dict["weight"])
        # if model.isTrain:
        #     model.optimizer_G.load_state_dict(state_dict['opt_g'])
        #     model.lr_scheduler.load_state_dict(state_dict['lr_scheduler_g'])

        print("Resume from epoch %d, iteration %d" % (model.epoch, model.iterations))
        return state_dict

    def state_dict(self, save_extra_state=True):
        state_dict = {
            "weight": self.network.state_dict(),
            "epoch": self.epoch,
            "iterations": self.iterations,
        }

        if save_extra_state:
            state_dict.update(
                {
                    "opt_g": self.optimizer_G.state_dict(),
                    "lr_scheduler_g": self.lr_scheduler.state_dict(),
                }
            )

        return state_dict
