"""复用论文 seed17 的训练入口、超参数和数据审计，在独立目录装配两组编码器。"""
import json
import shutil
from pathlib import Path

job = Path(__file__).resolve().parent
source = job.parent / "medmambaMAE"
morph = job.parent / "ch4-evidence.Yyjx3H55/morph"
dst = job / "encoder_source"
dst.mkdir(exist_ok=False)
for folder in ("models", "utils"):
    shutil.copytree(source / folder, dst / folder, ignore=shutil.ignore_patterns("__pycache__"))
for file in ("train.py", "evaluate.py", "datasets.py", "engine.py"):
    shutil.copy2(source / file, dst / file)
for file in ("mamba_block.py", "selective_ssm.py", "local_morphology.py"):
    shutil.copy2(morph / "models" / file, dst / "models" / file)
shutil.copy2(job / "network.py", dst / "network.py")


def replace(file, old, new):
    path = dst / file
    content = path.read_text()
    if content.count(old) != 1:
        raise ValueError(f"Unexpected original implementation in {path}: {old}")
    path.write_text(content.replace(old, new))


replace("train.py", "from models import LesionMambaClassifier", "from network import EncoderClassifier\nimport time")
replace("train.py", 'LesionMambaClassifier(cfg["model"])', 'EncoderClassifier(cfg["model"]["architecture"])')
replace("train.py", "sampler.set_epoch(epoch)", "started = time.monotonic()\n        sampler.set_epoch(epoch)")
replace("train.py", "event = dict(epoch=epoch,", "event = dict(seconds=time.monotonic()-started, epoch=epoch,")
replace("utils/checkpoint.py", "from models.classifier import LesionMambaClassifier", "from network import EncoderClassifier")
replace("utils/checkpoint.py", '"architecture": "lesion_mamba_resnet18"', '"architecture": payload["config"]["model"]["architecture"]')
replace("utils/checkpoint.py", 'checkpoint.get("architecture") != "lesion_mamba_resnet18"',
        'checkpoint.get("architecture") not in ("plain", "gated") or checkpoint["architecture"] != checkpoint["config"]["model"]["architecture"]')
replace("utils/checkpoint.py", "LesionMambaClassifier(model_config)", 'EncoderClassifier(model_config["architecture"])')
replace("utils/config.py", 'cfg["model"] = asdict(ModelConfig(**cfg.get("model", {})))',
        'assert cfg["model"] in [dict(architecture=name, input_size=256) for name in ("plain", "gated")]')
config = json.loads((source / "runs/A3_parallel_gated_seed17/config.json").read_text())
assert config["training"]["seed"] == 17 and config["training"]["epochs"] == 150
for name in ("plain", "gated"):
    config.update(model=dict(architecture=name, input_size=256), output_dir=str(job/name))
    (job / f"{name}.json").write_text(json.dumps(config, indent=2))
