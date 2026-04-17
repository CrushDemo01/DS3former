import os
from os.path import join

import data.sirs_dataset_dual as datasets
import util.util as util
from data.image_folder import read_fns
from engine import Engine
from options import SIRSOptions
from tools import mutils

opt = SIRSOptions().parse()
print(opt)

opt.isTrain = True

datasets.img_size = opt.img_size

datadir = os.path.join(opt.base_dir)
datadir_syn = join(datadir, "train/VOCdevkit/VOC2012/PNGImages")
datadir_real = join(datadir, "train/real")
datadir_nature = join(datadir, "train/nature")

if opt.SynTrain_set.lower() == "1k":
    train_dataset = datasets.DSRDataset(
        datadir_syn,
        read_fns(
            os.path.join(datadir, "train/VOCdevkit/top1k_VOC2012_224_train_png.txt")
        ),
        size=opt.max_dataset_size,
        enable_transforms=True,
    )
    train_dataset_fusion = train_dataset
elif opt.SynTrain_set.lower() == "all":
    train_dataset = datasets.DSRDataset(
        datadir_syn,
        read_fns(os.path.join(datadir, "train/VOCdevkit/VOC2012_224_train_png.txt")),
        size=opt.max_dataset_size,
        enable_transforms=True,
    )
    train_dataset_real = datasets.DSRTestDataset(
        datadir_real, enable_transforms=True, if_align=opt.if_align
    )
    train_dataset_nature = datasets.DSRTestDataset(
        datadir_nature, enable_transforms=True, if_align=opt.if_align
    )
    train_dataset_fusion = datasets.FusionDataset(
        [train_dataset, train_dataset_real, train_dataset_nature], [0.6, 0.2, 0.2]
    )
else:
    train_dataset_fusion = datasets.DSRDataset(
        datadir_syn,
        read_fns(os.path.join(datadir, "train/VOCdevkit/VOC2012_224_train_png.txt")),
        size=int(opt.SynTrain_set),
        enable_transforms=True,
    )

loader_kwargs = {"num_workers": opt.nThreads}
if opt.nThreads > 0:
    loader_kwargs["prefetch_factor"] = 2

train_dataloader_fusion = datasets.DataLoader(
    train_dataset_fusion,
    batch_size=opt.batchSize,
    shuffle=True,
    **loader_kwargs,
)

eval_dataset_real = datasets.DSRTestDataset(
    join(datadir, "test/real20_420"), size=opt.max_dataset_size, if_align=opt.if_align
)
eval_dataset_solidobject = datasets.DSRTestDataset(
    join(datadir, "test/SIR2/SolidObjectDataset"),
    size=opt.max_dataset_size,
    if_align=opt.if_align,
)
eval_dataset_postcard = datasets.DSRTestDataset(
    join(datadir, "test/SIR2/PostcardDataset"),
    size=opt.max_dataset_size,
    if_align=opt.if_align,
)
eval_dataset_wild = datasets.DSRTestDataset(
    join(datadir, "test/SIR2/WildSceneDataset"),
    size=opt.max_dataset_size,
    if_align=opt.if_align,
)

eval_dataloader_real = datasets.DataLoader(
    eval_dataset_real, batch_size=1, shuffle=False, **loader_kwargs
)
eval_dataloader_solidobject = datasets.DataLoader(
    eval_dataset_solidobject,
    batch_size=1,
    shuffle=False,
    **loader_kwargs,
)
eval_dataloader_postcard = datasets.DataLoader(
    eval_dataset_postcard,
    batch_size=1,
    shuffle=False,
    **loader_kwargs,
)
eval_dataloader_wild = datasets.DataLoader(
    eval_dataset_wild, batch_size=1, shuffle=False, **loader_kwargs
)

has_nature_eval = os.path.isdir(join(datadir, "test/Nature"))
if has_nature_eval:
    eval_dataset_nature = datasets.DSRTestDataset(
        join(datadir, "test/Nature"), size=opt.max_dataset_size, if_align=opt.if_align
    )
    eval_dataloader_nature = datasets.DataLoader(
        eval_dataset_nature, batch_size=1, shuffle=False, **loader_kwargs
    )

engine = Engine(opt)
result_dir = os.path.join(
    f"./checkpoints/{opt.name}/results", mutils.get_formatted_time()
)


def set_learning_rate(lr):
    for optimizer in engine.model.optimizers:
        print("[i] set learning rate to {}".format(lr))
        util.set_opt_param(optimizer, "lr", lr)


def run_eval(save_dir):
    engine.eval(
        eval_dataloader_real,
        dataset_name="testdata_real20",
        savedir=save_dir,
        suffix="real20",
        max_save_size=10,
    )
    engine.eval(
        eval_dataloader_solidobject,
        dataset_name="testdata_solidobject",
        savedir=save_dir,
        suffix="solidobject",
        max_save_size=10,
    )
    engine.eval(
        eval_dataloader_postcard,
        dataset_name="testdata_postcard",
        savedir=save_dir,
        suffix="postcard",
        max_save_size=10,
    )
    engine.eval(
        eval_dataloader_wild,
        dataset_name="testdata_wild",
        savedir=save_dir,
        suffix="wild",
        max_save_size=10,
    )
    if has_nature_eval:
        engine.eval(
            eval_dataloader_nature,
            dataset_name="testdata_nature",
            savedir=save_dir,
            suffix="nature",
            max_save_size=10,
        )


if opt.resume or opt.debug_eval:
    save_dir = os.path.join(result_dir, "%03d" % engine.epoch)
    os.makedirs(save_dir, exist_ok=True)
    engine.save_model()
    run_eval(save_dir)

set_learning_rate(opt.lr)
while engine.epoch < opt.nEpochs:
    print("random_seed:", opt.seed)
    engine.train(train_dataloader_fusion)

    save_dir = os.path.join(result_dir, "%03d" % engine.epoch)
    os.makedirs(save_dir, exist_ok=True)
    run_eval(save_dir)
