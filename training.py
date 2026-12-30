"""Training operations for both studies. Use the pinned local snapshot only."""

import copy
import os
import torch
from transformers import AutoModelForCausalLM

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load_model():
    return AutoModelForCausalLM.from_pretrained(
        os.environ["STUDY_MODEL_DIR"],
        local_files_only=True,
        attn_implementation="eager",
        torch_dtype=torch.float64,
    ).eval()


def optimizer(net):
    assert all(w.requires_grad for w in net.parameters())
    return torch.optim.AdamW(net.parameters(), lr=0.0, weight_decay=0.01, foreach=False)


def backup(net, opt):
    return copy.deepcopy((net.state_dict(), opt.state_dict()))


def restore(net, opt, start):
    net.load_state_dict(start[0])
    opt.load_state_dict(copy.deepcopy(start[1]))
    opt.zero_grad(set_to_none=True)
