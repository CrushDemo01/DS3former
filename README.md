# DS3former: Dual-Stream Semantic Separation Transformer for Single Image Reflection Separation

Minimal open-source training/evaluation code for DS3Former-style single-image reflection removal.

This repository intentionally contains only code and necessary text files.
It does **not** include datasets, pretrained backbones, or trained checkpoints.

## Paper

**DS3former: Dual-Stream Semantic Separation Transformer for Single Image Reflection Separation**  
Wenbin Yin\*, Junkang Zhang\*, Faming Fang, Guixu Zhang  
*IEEE Transactions on Multimedia*, 2026, pp. 1-10  
DOI: [10.1109/TMM.2026.3654343](https://doi.org/10.1109/TMM.2026.3654343)
\* Equal contribution (co-first authors)

## Citation

```bibtex
@ARTICLE{11353473,
  author={Yin, Wenbin and Zhang, Junkang and Fang, Faming and Zhang, Guixu},
  journal={IEEE Transactions on Multimedia},
  title={DS3former: Dual-Stream Semantic Separation Transformer for Single Image Reflection Separation},
  year={2026},
  volume={},
  number={},
  pages={1-10},
  note={Wenbin Yin and Junkang Zhang contributed equally (co-first authors)},
  keywords={Reflection;Semantics;Feature extraction;Decoding;Transformers;Image reconstruction;Convolution;Attention mechanisms;Streaming media;Spatial resolution;Single Image Reflection Separation;Dual- Branch Architecture;Bidirectional Semantic Attention;Fast Fourier Convolution;Pre-trained Model},
  doi={10.1109/TMM.2026.3654343}
}
```

## 1. Environment

- Python 3.9+ recommended
- Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. External Files You Need

1. Dataset root (`--base_dir`), expected layout:

```text
[base_dir]/
  train/
    VOCdevkit/
      VOC2012/
        PNGImages/
      VOC2012_224_train_png.txt
      top1k_VOC2012_224_train_png.txt
    real/
    nature/
  test/
    real20_420/
    SIR2/
      SolidObjectDataset/
      PostcardDataset/
      WildSceneDataset/
    Nature/   # optional, used when --test_nature
```

2. Swin backbone weight file (`--backbone_weight_path`), default:

```text
./weights/swin_large_o365_finetune.pth
```

3. (Evaluation/Test) model checkpoint (`--weight_path`).

## 3. Training

Setting I (w/o nature in training):

```bash
python train_sirs_setting1.py \
  --name ds3former_setting1_train \
  --arch DS3former \
  --model sota_loss_sirs_new_loss_rr \
  --loss losses \
  --base_dir [YOUR_DATA_DIR] \
  --backbone_weight_path ./weights/swin_large_o365_finetune.pth \
  --batchSize 1 \
  --nThreads 8
```

Setting II (w/ nature in training):

```bash
python train_sirs_setting2.py \
  --name ds3former_setting2_train \
  --arch DS3former \
  --model sota_loss_sirs_new_loss_rr \
  --loss losses \
  --base_dir [YOUR_DATA_DIR] \
  --backbone_weight_path ./weights/swin_large_o365_finetune.pth \
  --batchSize 1 \
  --nThreads 8
```

## 4. Evaluation

```bash
python eval_sirs.py \
  --name ds3former_eval \
  --arch DS3former \
  --model sota_loss_sirs_new_loss_rr \
  --loss losses \
  --base_dir [YOUR_DATA_DIR] \
  --backbone_weight_path ./weights/swin_large_o365_finetune.pth \
  --weight_path [YOUR_CHECKPOINT].pt
```

## 5. Test on Custom Images

```bash
python test_sirs.py \
  --name ds3former_test \
  --arch DS3former \
  --model sota_loss_sirs_new_loss_rr \
  --loss losses \
  --test_dir [YOUR_TEST_DIR] \
  --backbone_weight_path ./weights/swin_large_o365_finetune.pth \
  --weight_path [YOUR_CHECKPOINT].pt
```

## 6. Notes

- Results and logs are written under `./checkpoints/[name]/[timestamp]/`.
- `--gpu_ids -1` runs on CPU.
- This minimal release does not ship any large files by design.
