"""Jalankan di setiap folder. Tidak memerlukan data atau bobot unduhan."""
import io
import torch
from torch import nn
from backbone import ARCH
from model import SimCLRModel, NTXentLoss
from finetune_model import BackboneWithCBAM, load_finetuned_state
from finetune_train import configure_phase2
from gradcam import GradCAM


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(42)
    x = torch.randn(2, 3, 64, 64)
    ssl = SimCLRModel().eval()
    with torch.no_grad():
        z = ssl(x)
        z2 = ssl(torch.randn_like(x))
    assert z.shape == (2, 128)
    assert torch.isfinite(NTXentLoss(temperature=0.3)(z, z2))
    model = BackboneWithCBAM().eval()
    model.backbone.load_encoder_state(ssl.backbone.net.state_dict())
    with torch.no_grad():
        features = model.backbone.forward_features(x)
        logits = model(x)
    assert features.shape[1] == model.backbone.out_channels
    assert logits.shape == (2, 2)

    stages = model.backbone.stage_parameters()
    ids = [id(p) for group in stages.values() for p in group]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in model.backbone.parameters()}
    for strategy in ("frozen", "partial", "full"):
        optimizer, freeze_bn, _ = configure_phase2(model, strategy)
        expected = set()
        if strategy == "partial":
            expected = {id(p) for p in stages["late"]}
        elif strategy == "full":
            expected = set(ids)
        actual = {id(p) for p in model.backbone.parameters() if p.requires_grad}
        assert actual == expected, strategy
        optimized = [id(p) for group in optimizer.param_groups for p in group["params"]]
        assert len(optimized) == len(set(optimized)), strategy
        assert set(optimized) == {id(p) for p in model.parameters() if p.requires_grad}
        assert freeze_bn == (strategy != "full")

    model.eval()
    saved = io.BytesIO()
    torch.save(model.state_dict(), saved)
    saved.seek(0)
    load_finetuned_state(model, torch.load(saved, map_location="cpu", weights_only=True))
    captures = []
    handle = model.backbone.gradcam_target.register_forward_hook(
        lambda module, inputs, output: captures.append(output))
    model.zero_grad(set_to_none=True)
    model(x[:1])[0, 0].backward()
    handle.remove()
    assert len(captures) == 1 and captures[0].ndim == 4
    configure_phase2(model, "frozen")
    cam = GradCAM(model, model.backbone.gradcam_target)
    try:
        with torch.no_grad():
            heatmap, _, _ = cam.generate(x[:1])
        assert heatmap.shape == (64, 64)
    finally:
        cam.close()
    print(f"OK {ARCH} | fitur {tuple(features.shape)} | logits {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
