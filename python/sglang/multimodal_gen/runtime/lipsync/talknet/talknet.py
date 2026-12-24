"""TalkNet ASD wrapper (inference only).

Vendored from https://github.com/MRzzm/TalkNet-ASD (talkNet.py), trimmed to
what active-speaker scoring needs: the network and the AV loss head.
Adaptations for this repo:
- no hardcoded .cuda(): everything is placed on ``device``;
- ``loadParameters`` uses map_location and weights_only=False (torch 2.6
  flipped the default); training-only heads (lossA/lossV) are ignored quietly.
"""
import torch
import torch.nn as nn

from .loss import lossAV
from .talknet_model import talkNetModel


class talkNet(nn.Module):
    def __init__(self, device="cuda"):
        super(talkNet, self).__init__()
        self.device = device
        self.model = talkNetModel().to(device)
        self.lossAV = lossAV().to(device)

    def loadParameters(self, path):
        selfState = self.state_dict()
        loadedState = torch.load(path, map_location=self.device, weights_only=False)
        for origName, param in loadedState.items():
            name = origName
            if name not in selfState:
                name = name.replace("module.", "")
                if name not in selfState:
                    continue  # training-only parameters (optimizer, lossA/lossV)
            if selfState[name].size() != param.size():
                continue
            selfState[name].copy_(param)
