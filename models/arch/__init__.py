from models.arch.DS3former import DS3former as DS3formerNet


def DS3former(opt=None):
    backbone_weight_path = None if opt is None else opt.backbone_weight_path
    return DS3formerNet(
        num_blocks=[2, 3, 3, 4],
        num_heads=[1, 2, 4, 8],
        channels=[32, 64, 128, 256],
        expansion_factor=2,
        backbone_weight_path=backbone_weight_path,
    )
