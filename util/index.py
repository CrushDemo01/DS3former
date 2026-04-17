# Metrics/Indexes
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from functools import partial
import numpy as np
import torch
from torch import nn
import sys
sys.path.append("./")
from models.base_block import SSIM
import torch.nn.functional as F
# from torcheval.metrics import PeakSignalNoiseRatio,


class Bandwise(object):
    def __init__(self, index_fn):
        self.index_fn = index_fn

    def __call__(self, X, Y):
        C = X.shape[-1]
        bwindex = []
        for ch in range(C):
            x = X[..., ch]
            y = Y[..., ch]
            index = self.index_fn(x, y)
            bwindex.append(index)
        return bwindex


cal_bwpsnr = Bandwise(partial(compare_psnr, data_range=255))
cal_bwssim = Bandwise(partial(compare_ssim, data_range=255))


def compare_ncc(x, y):
    return np.mean((x - np.mean(x)) * (y - np.mean(y))) / (np.std(x) * np.std(y))


def ssq_error(correct, estimate):
    """Compute the sum-squared-error for an image, where the estimate is
    multiplied by a scalar which minimizes the error. Sums over all pixels
    where mask is True. If the inputs are color, each color channel can be
    rescaled independently."""
    assert correct.ndim == 2
    if np.sum(estimate ** 2) > 1e-5:
        alpha = np.sum(correct * estimate) / np.sum(estimate ** 2)
    else:
        alpha = 0.
    return np.sum((correct - alpha * estimate) ** 2)


def local_error(correct, estimate, window_size, window_shift):
    """Returns the sum of the local sum-squared-errors, where the estimate may
    be rescaled within each local region to minimize the error. The windows are
    window_size x window_size, and they are spaced by window_shift."""
    M, N, C = correct.shape
    ssq = total = 0.
    for c in range(C):
        for i in range(0, M - window_size + 1, window_shift):
            for j in range(0, N - window_size + 1, window_shift):
                correct_curr = correct[i:i + window_size, j:j + window_size, c]
                estimate_curr = estimate[i:i + window_size, j:j + window_size, c]
                ssq += ssq_error(correct_curr, estimate_curr)
                total += np.sum(correct_curr ** 2)
    # assert np.isnan(ssq/total)
    return ssq / total


def quality_assess(X, Y, labels=''):
    # Y: correct; X: estimate
    psnr = np.mean(cal_bwpsnr(Y, X))
    ssim = np.mean(cal_bwssim(Y, X))
    # lmse = local_error(Y, X, 20, 10)
    # ncc = compare_ncc(Y, X)
    return {labels+'PSNR': psnr, labels+'SSIM': ssim}
    # if labels == '':
    #     return {'PSNR': psnr, 'SSIM': ssim, 'LMSE': lmse, 'NCC': ncc}
    # else: 
    #     return {labels+'PSNR': psnr, labels+'SSIM': ssim}

def quality_assess_torch(X, Y, labels=''):
    # Y: correct; X: estimate
    psnr = np.mean(cal_bwpsnr(Y, X))
    ssim = np.mean(cal_bwssim(Y, X))
    # lmse = local_error(Y, X, 20, 10)
    # ncc = compare_ncc(Y, X)
    return {labels+'PSNR': psnr, labels+'SSIM': ssim}

def meanPSNR(X, Y):
    return np.mean(cal_bwpsnr(Y, X))


class PSNR_1to255(nn.Module):
    def __init__(self):
        super(PSNR_1to255, self).__init__()
        # self.metric = PeakSignalNoiseRatio(255)
    def forward(self, img1, img2):
        # 将 img1 和 img2 限制在 [0, 1] 范围内，并转换为 0-255 范围
        img1 = torch.clamp(img1, 0, 1) * 255.0
        img2 = torch.clamp(img2, 0, 1) * 255.0
        mse_loss = F.mse_loss(img1, img2)
        if mse_loss == 0:
            return torch.tensor(float('inf'))
        mpsnr = 20 * torch.log10(255. / torch.sqrt(mse_loss))
        return mpsnr.mean()


"""
>>> from torcheval.metrics import PeakSignalNoiseRatio
>>> metric = PeakSignalNoiseRatio()
>>> input = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
>>> target = input * 0.9
>>> metric.update(input, target)
>>> metric.compute()
"""
if __name__ == '__main__':
    # 测试 PSNR_1to255
    img1 = torch.randn(1, 3, 256, 256)
    img2 = torch.randn(1, 3, 256, 256)
    ssim = metrics.SSIM(data_range=1.0, win_size=11, win_sigma=1.5, k1=0.01, k2=0.03, eps=1e-8, reduction='mean')
    print(ssim(img1, img2))
    