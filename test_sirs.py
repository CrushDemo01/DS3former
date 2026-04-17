import os
from os.path import join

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

test_dataset = datasets.RealDataset(opt.test_dir)

test_dataloader = datasets.DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=opt.nThreads
)

engine = Engine(opt)

result_dir = os.path.join("./checkpoints", opt.name, mutils.get_formatted_time())

res = engine.test(test_dataloader, savedir=join(result_dir, "test"))
print(res)
