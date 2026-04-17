import importlib

import models.losses as losses
from models.arch import *


def make_model(name: str):
    base = importlib.import_module("models." + name)
    model = getattr(base, "sota_loss_sirs_pt_rr")
    return model
