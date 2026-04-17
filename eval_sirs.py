import os
from os.path import join

import torch
import torch.backends.cudnn as cudnn

import data.sirs_dataset_dual as datasets
from engine import Engine
from options import SIRSOptions
from tools import mutils

opt = SIRSOptions().parse()

opt.isTrain = False
cudnn.benchmark = True
opt.no_log = True
opt.verbose = False

datadir = os.path.join(opt.base_dir, "test")

eval_dataset_real = datasets.DSRTestDataset(
    join(datadir, f"real20_420"), if_align=opt.if_align
)
eval_dataset_nature = datasets.DSRTestDataset(
    join(datadir, "Nature"), if_align=opt.if_align
)
eval_dataset_postcard = datasets.DSRTestDataset(
    join(datadir, "SIR2/PostcardDataset"), if_align=opt.if_align
)
eval_dataset_solid = datasets.DSRTestDataset(
    join(datadir, "SIR2/SolidObjectDataset"), if_align=opt.if_align
)
eval_dataset_wild = datasets.DSRTestDataset(
    join(datadir, "SIR2/WildSceneDataset"), if_align=opt.if_align
)

eval_dataloader_real = datasets.DataLoader(
    eval_dataset_real, batch_size=1, shuffle=False, num_workers=opt.nThreads
)
eval_dataloader_nature = datasets.DataLoader(
    eval_dataset_nature, batch_size=1, shuffle=False, num_workers=opt.nThreads
)
eval_dataloader_solid = datasets.DataLoader(
    eval_dataset_solid, batch_size=1, shuffle=False, num_workers=opt.nThreads
)
eval_dataloader_postcard = datasets.DataLoader(
    eval_dataset_postcard, batch_size=1, shuffle=False, num_workers=opt.nThreads
)
eval_dataloader_wild = datasets.DataLoader(
    eval_dataset_wild, batch_size=1, shuffle=False, num_workers=opt.nThreads
)

engine = Engine(opt)

result_dir = os.path.join("./checkpoints", opt.name, mutils.get_formatted_time())
epoch = torch.load(opt.weight_path)["epoch"]

res1 = engine.eval(
    eval_dataloader_real, dataset_name="eval_real", savedir=join(result_dir, "real20")
)
print(res1)

res2 = engine.eval(
    eval_dataloader_solid,
    dataset_name="eval_solidobject",
    savedir=join(result_dir, "solidobject"),
)
print(res2)
res3 = engine.eval(
    eval_dataloader_postcard,
    dataset_name="eval_postcard",
    savedir=join(result_dir, "postcard"),
)
print(res3)
res4 = engine.eval(
    eval_dataloader_wild, dataset_name="eval_wild", savedir=join(result_dir, "wild")
)
print(res4)

res5 = {}

if opt.test_nature:
    res5 = engine.eval(
        eval_dataloader_nature,
        dataset_name="eval_nature",
        savedir=join(result_dir, "nature"),
        suffix="nature",
    )
    print(res5)

print(f"{opt.name}")

print("%.2f" % res1["PSNR"])
print("%.3f" % res1["SSIM"])

print("%.2f" % res2["PSNR"])
print("%.3f" % res2["SSIM"])

print("%.2f" % res3["PSNR"])
print("%.3f" % res3["SSIM"])

print("%.2f" % res4["PSNR"])
print("%.3f" % res4["SSIM"])

if opt.test_nature:
    print("%.2f" % res5["PSNR"])
    print("%.3f" % res5["SSIM"])
