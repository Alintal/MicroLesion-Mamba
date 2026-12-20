"""用训练集的两幅真实超声图做接口和梯度检查，与正式训练分进程运行。"""
import torch
from torch.utils.data import Subset
import local_experiment as e

e.seed_everything(17)
prep = e.PreprocessConfig(**e.read_json(e.MAN/"preprocessing.json")["preprocessing"])
ds = Subset(e.dataset("train", prep, True), [0, 1])
x = torch.stack([case["image"] for case in ds]).cuda()
model = e.EncoderClassifier("gated").cuda()
model(x).sum().backward()
for stage, mixer in model.mixers.items():
    for part in (mixer.spatial_mamba, mixer.channel_mamba, mixer.branch_gate):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
                   for p in part.parameters()), stage
model.zero_grad(set_to_none=True)
model.eval().requires_grad_(False)
plain = e.EncoderClassifier("plain").cuda().eval().requires_grad_(False)
with torch.no_grad():
    z, u2, u3, g3 = model.local_inputs(x)
    torch.testing.assert_close(z, model(x))
    assert [list(t.shape) for t in (z,u2,u3,g3)] == [[2,1],[2,1024,128],[2,256,256],[2,256,256]]
d = e.cache(model, ds, True, plain)
decoder = e.LocalMorphology(128,256,dynamic=True).cuda()
s = decoder.locate(*e.localization_inputs(d,slice(None)))
assert s.shape == (2,1,64,64)
s.square().mean().backward()
for p in (decoder.bank, decoder.router[-1].weight):
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0
assert all(p.grad is None for p in model.parameters())
data = e.readout_inputs(decoder.eval(), d, True)
assert data["descriptors"].shape == (2,14) and torch.isfinite(data["descriptors"]).all()
assert e.cnn.Readout().cuda()(data["x"]).shape == (2,1)
print("PASS real training images", d["images"], "E4/E5 dual-branch gradients, matching global logits, frozen carrier, four-kernel router, 64x64 mask and both readouts",flush=True)
