import math
import os.path
import os.path
import random
from os.path import join
import re

import cv2
import numpy as np
import torch.utils.data
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.signal import convolve2d
from copy import deepcopy

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.image_folder import make_dataset
from data.torchdata import Dataset as BaseDataset
from data.transforms import to_tensor
from util.util import tensor2im

img_size = 224


def natural_sort_key(s):
    """
    为自然排序生成排序键。
    将字符串分割为数字部分和非数字部分，
    数字部分转换为整数，非数字部分保持不变。
    """
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split("([0-9]+)", s)
    ]


def __scale_width(img, target_width):
    ow, oh = img.size
    if ow == target_width:
        return img
    w = target_width
    h = int(target_width * oh / ow)
    h = math.ceil(h / 2.0) * 2  # round up to even
    return img.resize((w, h), Image.BICUBIC)


def __scale_height(img, target_height):
    ow, oh = img.size
    if oh == target_height:
        return img
    h = target_height
    w = int(target_height * ow / oh)
    w = math.ceil(w / 2.0) * 2
    return img.resize((w, h), Image.BICUBIC)


def paired_data_transforms(img_1, img_2, unaligned_transforms=False):
    """
    用于对一对图像进行数据增强和预处理操作，常用于训练图像对相关的模型，比如用于图像配对的模型或者类似对抗生成网络中的配对图像训练。
    """

    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    target_size = (
        int(random.randint(img_size, img_size * 2) / 2.0) * 2
    )  # 确定一个随机的目标尺寸 target_size，范围在 img_size 到 img_size*2 之间的偶数。
    ow, oh = img_1.size
    if ow >= oh:
        img_1 = __scale_height(img_1, target_size)
        img_2 = __scale_height(img_2, target_size)
    else:
        img_1 = __scale_width(img_1, target_size)
        img_2 = __scale_width(img_2, target_size)

    if random.random() < 0.5:  # 水平翻转（Horizontal Flip）操作
        img_1 = TF.hflip(img_1)
        img_2 = TF.hflip(img_2)

    if random.random() < 0.5:
        angle = random.choice([90, 180, 270])
        img_1 = TF.rotate(img_1, angle)
        img_2 = TF.rotate(img_2, angle)

    i, j, h, w = get_params(
        img_1, (img_size, img_size)
    )  # 在两幅图像上进行裁剪，以获得尺寸为 (img_size, img_size) 的区域。裁剪区域的位置是随机选择的。
    img_1 = TF.crop(img_1, i, j, h, w)

    if unaligned_transforms:  # 如果设置了 unaligned_transforms 为 True，则会在一幅图像上进行额外的随机平移变换，以使得两幅图像不完全对齐。
        # print('random shift')
        i_shift = random.randint(-10, 10)
        j_shift = random.randint(-10, 10)
        i += i_shift
        j += j_shift

    img_2 = TF.crop(img_2, i, j, h, w)

    return img_1, img_2


def triplet_data_transforms(img_1, img_2, img_3, unaligned_transforms=False):
    """
    用于对一组三个图像进行数据增强和预处理操作。
    """

    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    target_size = int(random.randint(img_size, img_size * 2) / 2.0) * 2

    ow, oh = img_1.size
    if ow >= oh:
        img_1 = __scale_height(img_1, target_size)
        img_2 = __scale_height(img_2, target_size)
        img_3 = __scale_height(img_3, target_size)
    else:
        img_1 = __scale_width(img_1, target_size)
        img_2 = __scale_width(img_2, target_size)
        img_3 = __scale_width(img_3, target_size)

    # 水平翻转（Horizontal Flip）操作
    if random.random() < 0.5:
        img_1 = TF.hflip(img_1)
        img_2 = TF.hflip(img_2)
        img_3 = TF.hflip(img_3)

    # 旋转操作
    if random.random() < 0.5:
        angle = random.choice([90, 180, 270])
        img_1 = TF.rotate(img_1, angle)
        img_2 = TF.rotate(img_2, angle)
        img_3 = TF.rotate(img_3, angle)

    i, j, h, w = get_params(img_1, (img_size, img_size))
    img_1 = TF.crop(img_1, i, j, h, w)

    if unaligned_transforms:
        i_shift = random.randint(-10, 10)
        j_shift = random.randint(-10, 10)
        i += i_shift
        j += j_shift

    img_2 = TF.crop(img_2, i, j, h, w)
    img_3 = TF.crop(img_3, i, j, h, w)

    return img_1, img_2, img_3


class ReflectionSynthesis(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.0
        R_ = np.asarray(R_, np.float32) / 255.0

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode="same")

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        T, R = a * T_, b * R_
        I = T + R - T * R

        # if random.random() < 0.7:
        #     I = T + R - T * R
        # else:
        #     I = T + R
        #     if np.max(I) > 1:   # 如果 I 中有超出 1 的值，则执行以下步骤：
        #         m = I[I > 1]    # 会选取超出范围的值，存储在 m 中
        #         m = (np.mean(m) - 1) * 1.3  # 计算了超出范围的值的平均值与 1 的差值，并乘以 1.3。这一步似乎是为了生成一个调整因子，以便修复超出范围的值。
        #         I = np.clip(T + np.clip(R - m, 0, 1), 0, 1) #  R - m减去上面计算的调整因子 m。确保修正后的图像值在 0 到 1 之间。是重新叠加了经过修正的 R 到 T 上。 最终将整个图像 I 的值截取到 0 到 1 的范围内。

        return T_, R_, I, a, b, T, R


class ReflectionSynthesis_shift(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.0
        R_ = np.asarray(R_, np.float32) / 255.0

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)

        # Generate random shift
        shift_x = np.random.randint(-5, 6)
        shift_y = np.random.randint(-5, 6)

        # Create transformation matrix
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        R__ = deepcopy(R_)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode="same")
        R_ = cv2.addWeighted(R_, 0.5, R__, 0.5, 0)

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        T, R = a * T_, b * R_

        if random.random() < 0.7:
            I = T + R - T * R
        else:
            I = T + R
            if np.max(I) > 1:  # 如果 I 中有超出 1 的值，则执行以下步骤：
                m = I[I > 1]  # 会选取超出范围的值，存储在 m 中
                m = (
                    (np.mean(m) - 1) * 1.3
                )  # 计算了超出范围的值的平均值与 1 的差值，并乘以 1.3。这一步似乎是为了生成一个调整因子，以便修复超出范围的值。
                I = np.clip(
                    T + np.clip(R - m, 0, 1), 0, 1
                )  #  R - m减去上面计算的调整因子 m。确保修正后的图像值在 0 到 1 之间。是重新叠加了经过修正的 R 到 T 上。 最终将整个图像 I 的值截取到 0 到 1 的范围内。

        return T_, R_, I


class ReflectionSynthesis_vanilla(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.6, 0.9]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.0
        R_ = np.asarray(R_, np.float32) / 255.0

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode="same")

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])

        T, R = a * T_, (1 - a) * R_
        I = np.clip(T + R, 0, 1)

        return T_, R_, I


class DataLoader(torch.utils.data.DataLoader):
    def __init__(self, dataset, batch_size, shuffle, *args, **kwargs):
        super(DataLoader, self).__init__(dataset, batch_size, shuffle, *args, **kwargs)
        self.shuffle = shuffle

    def reset(self):
        if self.shuffle:
            print("Reset Dataset...")
            self.dataset.reset()


class DSRDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, enable_transforms=True, repeat=1):
        super(DSRDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.enable_transforms = enable_transforms
        self.repeat = repeat
        sortkey = lambda key: os.path.split(key)[-1]
        self.paths = sorted(make_dataset(datadir, fns), key=sortkey)
        print(datadir, len(self.paths))
        # if size is not None:
        #     if size >= len(self.paths):
        #         size == len(self.paths)
        #     self.paths = np.random.choice(self.paths, size)
        self.syn_model = ReflectionSynthesis()
        self.reset(shuffle=True)

    def reset(self, shuffle=True):
        """
        前一半做B，后一半做R
        """
        sample_size = min(len(self.paths), self.size * 2)
        paths_limit = np.random.choice(self.paths, sample_size)
        # print(len(self.paths), self.size, len(paths_limit))
        if shuffle:
            random.shuffle(paths_limit)
        num_paths = len(paths_limit) // 2
        self.B_paths = paths_limit[0:num_paths]
        self.R_paths = paths_limit[num_paths : 2 * num_paths]

    def data_synthesis(self, t_img, r_img):
        if self.enable_transforms:
            t_img, r_img = paired_data_transforms(t_img, r_img)

        t_img, r_img, m_img, a, b, fake_T, fake_R = self.syn_model(t_img, r_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)
        fake_T = TF.to_tensor(fake_T)
        fake_R = TF.to_tensor(fake_R)
        a = torch.tensor(a, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)

        return B, R, M, a, b, fake_T, fake_R

    def __getitem__(self, index):
        index_B = index % len(self.B_paths)
        index_R = index % len(self.R_paths)

        B_path = self.B_paths[index_B]
        R_path = self.R_paths[index_R]

        t_img = Image.open(B_path).convert("RGB")
        r_img = Image.open(R_path).convert("RGB")

        B, R, M, a, b, fake_T, fake_R = self.data_synthesis(t_img, r_img)
        fn = os.path.basename(B_path)
        return {
            "input": M,
            "target_t": B,
            "target_r": R,
            "fn": fn,
            "real": False,
            "scalar_a": a,
            "scalar_b": b,
            "fake_t": fake_T,
            "fake_r": fake_R,
        }

    def __len__(self):
        # if self.size is not None:
        #     return min(max(len(self.B_paths), len(self.R_paths)), self.size)
        # else:
        #     return max(len(self.B_paths), len(self.R_paths))
        assert len(self.B_paths) == len(self.R_paths)
        return len(self.B_paths)


class SyntheticDataset(BaseDataset):
    def __init__(
        self, t_datadir, r_datadir, size=1e10, enable_transforms=True, repeat=1
    ):
        super(SyntheticDataset, self).__init__()
        self.size = size
        self.t_datadir = t_datadir
        self.B_paths = sorted(os.listdir(t_datadir), key=natural_sort_key)
        self.r_datadir = r_datadir
        self.R_paths = sorted(os.listdir(r_datadir), key=natural_sort_key)
        self.B_paths = [os.path.join(t_datadir, path) for path in self.B_paths]
        self.R_paths = [os.path.join(r_datadir, path) for path in self.R_paths]
        print(f"B size: {len(self.B_paths)}, R size: {len(self.R_paths)}")
        self.sample_size = min(len(self.B_paths), len(self.R_paths), self.size)

        self.enable_transforms = enable_transforms
        self.repeat = repeat

        self.syn_model = ReflectionSynthesis()
        self.reset(shuffle=True)

    def reset(self, shuffle=True):
        if shuffle:
            random.shuffle(self.B_paths)
            random.shuffle(self.R_paths)
        self.B_paths = self.B_paths[: self.sample_size]
        self.R_paths = self.R_paths[: self.sample_size]

    def data_synthesis(self, t_img, r_img):
        if self.enable_transforms:
            t_img, r_img = paired_data_transforms(t_img, r_img)

        t_img, r_img, m_img, a, b, fake_T, fake_R = self.syn_model(t_img, r_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)
        fake_T = TF.to_tensor(fake_T)
        fake_R = TF.to_tensor(fake_R)
        a = torch.tensor(a, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)

        return B, R, M, a, b, fake_T, fake_R

    def __getitem__(self, index):
        index_B = index % len(self.B_paths)
        index_R = index % len(self.R_paths)

        B_path = self.B_paths[index_B]
        R_path = self.R_paths[index_R]

        t_img = Image.open(B_path).convert("RGB")
        r_img = Image.open(R_path).convert("RGB")

        B, R, M, a, b, fake_T, fake_R = self.data_synthesis(t_img, r_img)
        fn = os.path.basename(B_path)
        return {
            "input": M,
            "target_t": B,
            "target_r": R,
            "fn": fn,
            "real": False,
            "scalar_a": a,
            "scalar_b": b,
            "fake_t": fake_T,
            "fake_r": fake_R,
        }

    def __len__(self):
        # if self.size is not None:
        #     return min(max(len(self.B_paths), len(self.R_paths)), self.size)
        # else:
        #     return max(len(self.B_paths), len(self.R_paths))
        assert len(self.B_paths) == len(self.R_paths)
        return len(self.B_paths)


def scale_width(img, target_width):
    ow, oh = img.size
    if ow == target_width:
        return img
    w = target_width
    h = int(target_width * oh / ow)
    h = math.ceil(h / 2.0) * 2  # round up to even
    return img.resize((w, h), Image.BICUBIC)


class DSITRealTrainDataset(BaseDataset):
    def __init__(
        self,
        datadir,
        fns=None,
        size=None,
        enable_transforms=False,
        center_crop=False,
        refmix_rate=0.0,
    ):
        super(DSITRealTrainDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = fns or os.listdir(join(datadir, "blended"))
        self.enable_transforms = enable_transforms
        self.center_crop = center_crop
        self.refmix_rate = refmix_rate

        if size is not None:
            self.fns = self.fns[:size]

    def __getitem__(self, index):
        fn = self.fns[index]

        t_img = Image.open(join(self.datadir, "transmission_layer", fn)).convert("RGB")
        m_img = Image.open(join(self.datadir, "blended", fn)).convert("RGB")

        if self.enable_transforms:
            t_img, m_img = paired_data_transforms(t_img, m_img)

        if self.center_crop:
            size = min(t_img.size)
            t_img = TF.center_crop(t_img, size)
            m_img = TF.center_crop(m_img, size)
            t_img = scale_width(t_img, img_size)
            m_img = scale_width(m_img, img_size)

        T = TF.to_tensor(t_img)
        I = TF.to_tensor(m_img)

        a = np.random.uniform(0, 1)
        if a <= self.refmix_rate:
            b = np.random.uniform(0.1, 0.9)
            I = torch.clip(b * I + (1 - b) * T, 0.0, 1.0)

        R = torch.clip(I - T, 0.0, 1.0)

        dic = {"input": I, "target_t": T, "target_r": R, "fn": fn, "real": True}
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class DSRTestDataset(BaseDataset):
    def __init__(
        self,
        datadir,
        fns=None,
        size=None,
        enable_transforms=False,
        unaligned_transforms=False,
        round_factor=1,
        flag=None,
        if_align=False,
    ):
        super(DSRTestDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = sorted(
            fns or os.listdir(join(datadir, "blended")), key=natural_sort_key
        )
        self.enable_transforms = enable_transforms
        self.unaligned_transforms = unaligned_transforms
        self.round_factor = round_factor
        self.flag = flag
        self.if_align = if_align

        if size is not None:
            if size >= len(self.fns):
                size = len(self.fns)
            self.fns = self.fns[:size]
        # if size is not None:
        #     self.fns = self.fns[::max(len(self.fns)//size, 1)]
        # print("self.fns", len(self.fns))

    def align(self, x1, x2):
        h, w = x1.height, x1.width
        h, w = h // 32 * 32, w // 32 * 32
        x1 = x1.resize((w, h))
        x2 = x2.resize((w, h))
        return x1, x2

    def __getitem__(self, index):
        fn = self.fns[index]

        m_img = Image.open(join(self.datadir, "blended", fn)).convert("RGB")
        t_img = Image.open(join(self.datadir, "transmission_layer", fn)).convert("RGB")
        R = None
        if not os.path.exists(join(self.datadir, "reflection_layer", fn)):
            if self.if_align:
                t_img, m_img = self.align(t_img, m_img)

            if self.enable_transforms:
                t_img, m_img = paired_data_transforms(
                    t_img, m_img, self.unaligned_transforms
                )

            B = TF.to_tensor(t_img)
            M = TF.to_tensor(m_img)
            R = M - B
        else:
            r_img = Image.open(join(self.datadir, "reflection_layer", fn)).convert(
                "RGB"
            )
            if self.if_align:
                t_img, m_img = self.align(t_img, m_img)
                t_img, r_img = self.align(t_img, r_img)

            if self.enable_transforms:
                t_img, m_img, r_img = triplet_data_transforms(
                    t_img, m_img, r_img, self.unaligned_transforms
                )

            B = TF.to_tensor(t_img)
            M = TF.to_tensor(m_img)
            R = TF.to_tensor(r_img)

        dic = {
            "input": M,
            "target_t": B,
            "fn": fn,
            "real": True,
            "target_r": R,
            "scalar_a": torch.tensor(1.0, dtype=torch.float32),
            "scalar_b": torch.tensor(1.0, dtype=torch.float32),
            "fake_t": B,
            "fake_r": R,
        }

        if self.flag is not None:
            dic.update(self.flag)
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class SIRTestDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, if_align=False):
        super(SIRTestDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = sorted(
            fns or os.listdir(join(datadir, "blended")), key=natural_sort_key
        )
        self.if_align = if_align

        if size is not None:
            self.fns = self.fns[:size]

    def align(self, x1, x2, x3):
        h, w = x1.height, x1.width
        h, w = h // 32 * 32, w // 32 * 32
        x1 = x1.resize((w, h))
        x2 = x2.resize((w, h))
        x3 = x3.resize((w, h))
        return x1, x2, x3

    def __getitem__(self, index):
        fn = self.fns[index]

        t_img = Image.open(join(self.datadir, "transmission_layer", fn)).convert("RGB")
        r_img = Image.open(join(self.datadir, "reflection_layer", fn)).convert("RGB")
        m_img = Image.open(join(self.datadir, "blended", fn)).convert("RGB")

        if self.if_align:
            t_img, r_img, m_img = self.align(t_img, r_img, m_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)

        dic = {
            "input": M,
            "target_t": B,
            "fn": fn,
            "real": True,
            "target_r": R,
            "scalar_a": torch.tensor(1.0),
            "scalar_b": torch.tensor(1.0),
            "fake_t": B,
            "fake_r": R,
        }
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class RealDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None):
        super(RealDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = sorted(fns or os.listdir(join(datadir)), key=natural_sort_key)

        if size is not None:
            self.fns = self.fns[:size]

    def align(self, x):
        h, w = x.height, x.width
        h, w = h // 32 * 32, w // 32 * 32
        x = x.resize((w, h))
        return x

    def __getitem__(self, index):
        fn = self.fns[index]
        B = -1
        m_img = Image.open(join(self.datadir, fn)).convert("RGB")
        M = to_tensor(self.align(m_img))
        data = {"input": M, "target_t": B, "fn": fn}
        return data

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class FusionDataset(BaseDataset):
    def __init__(self, datasets, fusion_ratios=None, size=None):
        self.datasets = datasets
        self.size = size or sum([len(dataset) for dataset in datasets])
        self.fusion_ratios = fusion_ratios or [1.0 / len(datasets)] * len(datasets)
        print(
            "[i] using a fusion dataset: %d %s imgs fused with ratio %s"
            % (self.size, [len(dataset) for dataset in datasets], self.fusion_ratios)
        )

    def reset(self):
        for dataset in self.datasets:
            dataset.reset()

    def __getitem__(self, index):
        residual = 1
        for i, ratio in enumerate(self.fusion_ratios):
            if random.random() < ratio / residual or i == len(self.fusion_ratios) - 1:
                dataset = self.datasets[i]
                return dataset[index % len(dataset)]
            residual -= ratio

    def __len__(self):
        return self.size


# class FusionDataset(BaseDataset):
#     def __init__(self, datasets, fusion_ratios=None):
#         self.datasets = datasets
#         self.size = sum([len(dataset) for dataset in datasets])
#         self.fusion_ratios = fusion_ratios or [1. / len(datasets)] * len(datasets)
#         print('[i] using a fusion dataset: %d %s imgs fused with ratio %s' % (
#             self.size, [len(dataset) for dataset in datasets], self.fusion_ratios))

#     def reset(self):
#         for dataset in self.datasets:
#             dataset.reset()

#     def __getitem__(self, index):
#         residual = 1
#         for i, ratio in enumerate(self.fusion_ratios):
#             if random.random() < ratio / residual or i == len(self.fusion_ratios) - 1:
#                 dataset = self.datasets[i]

#                 return dataset[index % len(dataset)]
#             residual -= ratio

#     def __len__(self):
#         return self.size


def read_fns(filename):
    with open(filename) as f:
        fns = f.readlines()
        fns = [fn.strip() for fn in fns]
    return fns


class ReflectionSynthesis_mask(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_, mask):
        T_ = np.asarray(T_, np.float32) / 255.0
        R_ = np.asarray(R_, np.float32) / 255.0
        mask = np.asarray(mask, np.float32) / 255.0

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode="same")

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        mask = np.sum(mask, axis=-1)
        mask = np.where(mask != 0, 1, 0)
        mask = mask[:, :, np.newaxis]
        inverse_mask = 1 - mask
        result = T_ * mask
        mean_values = np.mean(T_ * inverse_mask, axis=(0, 1))
        fill_values = inverse_mask * mean_values

        T_ = result + fill_values

        T, R = a * T_, b * R_

        if random.random() < 0.7:
            I = T + R - T * R
        else:
            I = T + R
            if np.max(I) > 1:  # 如果 I 中有超出 1 的值，则执行以下步骤：
                m = I[I > 1]  # 会选取超出范围的值，存储在 m 中
                m = (
                    (np.mean(m) - 1) * 1.3
                )  # 计算了超出范围的值的平均值与 1 的差值，并乘以 1.3。这一步似乎是为了生成一个调整因子，以便修复超出范围的值。
                I = np.clip(
                    T + np.clip(R - m, 0, 1), 0, 1
                )  #  R - m减去上面计算的调整因子 m。确保修正后的图像值在 0 到 1 之间。是重新叠加了经过修正的 R 到 T 上。 最终将整个图像 I 的值截取到 0 到 1 的范围内。

        return T_, R_, I, a, b


class DSRDataset_seg(BaseDataset):
    def __init__(
        self, datadir_jpg, datadir_mask, fns=None, size=None, enable_transforms=True
    ):
        super(DSRDataset_seg, self).__init__()
        self.size = size
        self.datadir_jpg = datadir_jpg
        self.enable_transforms = enable_transforms
        sortkey = lambda key: os.path.split(key)[-1]
        fns = sorted(fns, key=sortkey)
        self.paths_mask = make_dataset(datadir_mask, fns)
        self.paths_jpg = make_dataset(
            datadir_jpg, [f.replace(".png", ".jpg") for f in fns]
        )

        self.syn_model = ReflectionSynthesis_mask()
        self.reset(shuffle=True)

    def reset(self, shuffle=True):
        self.B_paths = self.paths_jpg
        self.R_paths = list(reversed(self.paths_jpg))
        self.Seg_paths = self.paths_mask

    def data_synthesis(self, t_img, r_img, seg_img):
        if self.enable_transforms:
            t_img, r_img, seg_img = triplet_data_transforms(t_img, r_img, seg_img)

        t_img, r_img, m_img, a, b = self.syn_model(t_img, r_img, seg_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)
        a = torch.tensor(a, dtype=torch.float32)
        b = torch.tensor(b, dtype=torch.float32)

        return B, R, M, a, b

    def __getitem__(self, index):
        index_B = index % len(self.B_paths)
        index_R = index % len(self.R_paths)
        index_Seg = index % len(self.Seg_paths)

        B_path = self.B_paths[index_B]
        R_path = self.R_paths[index_R]
        Seg_path = self.Seg_paths[index_Seg]

        t_img = Image.open(B_path).convert("RGB")
        r_img = Image.open(R_path).convert("RGB")
        seg_img = Image.open(Seg_path).convert("RGB")

        B, R, M, a, b = self.data_synthesis(t_img, r_img, seg_img)
        fn = os.path.basename(B_path)
        return {
            "input": M,
            "target_t": B,
            "target_r": R,
            "fn": fn,
            "real": False,
            "scalar_a": a,
            "scalar_b": b,
            "fake_t": B,
            "fake_r": R,
        }

    def __len__(self):
        if self.size is not None:
            return min(max(len(self.B_paths), len(self.R_paths)), self.size)
        else:
            return max(len(self.B_paths), len(self.R_paths))
