"""Exercise both backbones and the shared-mask comparison on two real BUS-BRA training images."""
import time
import torch
from torch.utils.data import Subset
import local_experiment as e

e.seed_everything(17)
prep=e.PreprocessConfig(**e.read_json(e.MAN/"preprocessing.json")["preprocessing"])
ds=Subset(e.dataset("train",prep,True),[0,1])
x=torch.stack([item["image"] for item in ds]).cuda()
plain=e.EncoderClassifier("plain").cuda()
e.seed_everything(17)
gated=e.EncoderClassifier("gated").cuda()
for key,value in plain.backbone.state_dict().items():
    torch.testing.assert_close(value,gated.backbone.state_dict()[key],atol=0,rtol=0)
plain.eval()
with torch.no_grad():
    # A plain pass through the wrapper's stage loop must reproduce the author's forward.
    torch.testing.assert_close(plain(x),plain._encode(x,False)[0])
for name,model in (("plain",plain),("gated",gated)):
    model.train()
    start=time.monotonic()
    z=model(x)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor([[0.],[1.]],device=x.device))
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(),name
    for mixer in model.mixers.values():
        for part in (mixer.spatial_mamba,mixer.channel_mamba,mixer.branch_gate):
            assert any(p.grad is not None and p.grad.abs().max()>0 for p in part.parameters())
    model.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    print(name,"forward/backward passed",round(time.monotonic()-start,2),"seconds",flush=True)

with torch.no_grad():
    z,u2,u3,g3=gated.local_inputs(x)
    torch.testing.assert_close(z,gated(x))
    assert [tuple(t.shape) for t in (z,u2,u3,g3)]==[(2,1),(2,1024,26),(2,256,53),(2,256,53)]
d=e.cache(gated,ds,True,plain)
decoder=e.LocalMorphology(26,53,dynamic=True).cuda()
s=decoder.locate(*e.localization_inputs(d,slice(None)))
assert s.shape==(2,1,64,64)
s.square().mean().backward()
for p in (decoder.bank,decoder.router[-1].weight):
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0
assert all(p.grad is None for p in gated.parameters())
outputs=e.readout_inputs(decoder.eval(),d,True)
assert outputs["descriptors"].shape==(2,14)
with torch.no_grad():
    q=decoder.locate(*e.localization_inputs(d,slice(None))).sigmoid()
    gray,valid=d["gray"].cuda(),d["valid"].cuda()
    torch.testing.assert_close(e.LocalMorphology.describe(q,gray,valid),outputs["descriptors"].cuda())
    torch.testing.assert_close(outputs["x"][:,1:2],e.cnn.region(q,valid),atol=0,rtol=0)
    assert torch.isfinite(e.cnn.Readout().cuda()(outputs["x"])).all()
print("PASS batch=2 seed17: upstream parity, shared initialization, gradients, frozen taps, shared mask and 14 features",flush=True)
