import os
import random

import numpy as np
import torch
import argparse

from util import util
from tools import mutils


class SIRSOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser(
            formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        self.initialize()

    def initialize(self):
        # experiment specifics
        self.parser.add_argument(
            "--arch",
            type=str,
            default="DS3former",
            help="chooses which architecture to use.",
        )
        self.parser.add_argument(
            "--inet",
            type=str,
            default=None,
            help="network factory key, defaults to --arch when omitted.",
        )
        self.parser.add_argument(
            "--gpu_ids",
            type=str,
            default="0",
            help="gpu ids: e.g. 0 or 0,1,2. use -1 for CPU",
        )
        self.parser.add_argument(
            "--weight_path", type=str, default=None, help="checkpoint to use."
        )
        self.parser.add_argument(
            "--backbone_weight_path",
            type=str,
            default="./weights/swin_large_o365_finetune.pth",
            help="backbone checkpoint to use.",
        )
        self.parser.add_argument(
            "--name",
            type=str,
            default=None,
            help="name of the experiment. It decides where to store samples and models",
        )
        self.parser.add_argument(
            "--model",
            type=str,
            default="sota_loss_sirs_new_loss_rr",
            help="chooses which model to use.",
        )
        self.parser.add_argument(
            "--loss", type=str, default="losses", help="chooses which loss to use."
        )
        self.parser.add_argument(
            "--checkpoints_dir",
            type=str,
            default="./checkpoints",
            help="models are saved here",
        )
        self.parser.add_argument(
            "--base_dir",
            type=str,
            default="./datasets",
            help="base directory for datasets",
        )
        self.parser.add_argument(
            "--resume", "-r", action="store_true", help="resume from checkpoint"
        )
        self.parser.add_argument(
            "--resume_epoch",
            type=int,
            default=None,
            help="checkpoint to use. (default: latest",
        )

        # training settings
        self.parser.add_argument(
            "--seed", type=int, default=2024, help="random seed to use. Default=0"
        )
        self.parser.add_argument(
            "--nThreads", default=8, type=int, help="# threads for loading data"
        )
        self.parser.add_argument(
            "--max_dataset_size",
            type=int,
            default=None,
            help="Maximum number of samples allowed per dataset.",
        )
        self.parser.add_argument(
            "--nEpochs", "-n", type=int, default=60, help="# of epochs to run"
        )
        self.parser.add_argument("--img_size", type=int, default=384)
        self.parser.add_argument(
            "--lr", type=float, default=1e-4, help="initial learning rate for adam"
        )
        self.parser.add_argument(
            "--wd", type=float, default=0, help="weight decay for adam"
        )
        self.parser.add_argument(
            "--init_type",
            type=str,
            default="edsr",
            help="network initialization [edsr|normal|xavier|kaiming|orthogonal]",
        )

        # testing settings
        self.parser.add_argument(
            "--test_nature",
            action="store_true",
            help="involving nature dataset for testing or not",
        )
        self.parser.add_argument("--test_dir", type=str, default="./data/test")

        # logging
        self.parser.add_argument(
            "--no-log", action="store_true", help="disable tf logger?"
        )
        self.parser.add_argument(
            "--no-verbose", action="store_true", help="disable verbose info?"
        )
        self.parser.add_argument(
            "--save_epoch_freq",
            type=int,
            default=1,
            help="frequency of saving checkpoints at the end of epochs",
        )

        # for debugging
        self.parser.add_argument(
            "--debug_eval",
            action="store_true",
            help="if specified, do not flip the images for data augmentation",
        )
        self.parser.add_argument("--selected", type=str, nargs="+")

        # data augmentation
        self.parser.add_argument(
            "--batchSize", "-b", type=int, default=1, help="input batch size"
        )
        self.parser.add_argument(
            "--loadSize",
            type=str,
            default="224,336,448",
            help="scale images to multiple size",
        )
        self.parser.add_argument(
            "--fineSize", type=str, default="224,224", help="then crop to this size"
        )
        self.parser.add_argument(
            "--no_flip",
            action="store_true",
            help="if specified, do not flip the images for data augmentation",
        )
        self.parser.add_argument(
            "--resize_or_crop",
            type=str,
            default="resize_and_crop",
            help="scaling and cropping of images at load time [resize_and_crop|crop|scale_width|scale_width_and_crop]",
        )
        self.parser.add_argument(
            "--lambda_vgg", type=float, default=0.01, help="weight for vgg loss"
        )
        # DS3Former specific
        self.parser.add_argument(
            "--if_align", action="store_true", default=True, help="if align 4x"
        )
        self.parser.add_argument(
            "--SynTrain_set",
            type=str,
            default="all",
            help="Number of synthesized training sets",
        )

    def parse(self):
        self.opt = self.parser.parse_args()
        self.opt.isTrain = True

        if self.opt.inet is None:
            self.opt.inet = self.opt.arch

        if self.opt.seed == 0:
            seed = random.randrange(2**12 - 1)
            self.opt.seed = seed

        torch.backends.cudnn.deterministic = True
        torch.manual_seed(self.opt.seed)
        np.random.seed(self.opt.seed)
        random.seed(self.opt.seed)

        str_ids = self.opt.gpu_ids.split(",")
        self.opt.gpu_ids = []
        for str_id in str_ids:
            gid = int(str_id)
            if gid >= 0:
                self.opt.gpu_ids.append(gid)
        if torch.cuda.is_available():
            if self.opt.gpu_ids:
                torch.cuda.set_device(self.opt.gpu_ids[0])
        else:
            self.opt.gpu_ids = []

        args = vars(self.opt)

        print("------------ Options -------------")
        for k, v in sorted(args.items()):
            print("%s: %s" % (str(k), str(v)))
        print("-------------- End ----------------")

        # save to the disk
        self.opt.name = self.opt.name or "_".join([self.opt.model])
        self.opt.savedir = os.path.join(
            self.opt.checkpoints_dir, self.opt.name, mutils.get_formatted_time()
        )
        expr_dir = self.opt.savedir
        util.mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, "opt.txt")
        with open(file_name, "wt") as opt_file:
            opt_file.write("------------ Options -------------\n")
            for k, v in sorted(args.items()):
                opt_file.write("%s: %s\n" % (str(k), str(v)))
            opt_file.write("-------------- End ----------------\n")

        return self.opt
