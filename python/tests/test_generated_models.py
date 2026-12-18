"""Generated PyTorch models compute what the TrainLoss pass computes.

The fixtures come from `packages/models/test/codegen.test.ts`: for each network, the
generated code, the weights the app used, an input and the app's output for it. This test
builds each model from its code, loads the weights and compares outputs.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
safetensors_torch = pytest.importorskip("safetensors.torch")

FIXTURES = Path(__file__).parent / "fixtures" / "generated"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))


def load_module(case: str) -> types.ModuleType:
    module = types.ModuleType(f"generated_{case}")
    source = (FIXTURES / f"{case}.py").read_text(encoding="utf-8")
    exec(compile(source, str(FIXTURES / f"{case}.py"), "exec"), module.__dict__)
    return module


@pytest.mark.parametrize("case", sorted(MANIFEST))
def test_generated_model_matches_the_app(case: str) -> None:
    entry = MANIFEST[case]
    module = load_module(case)
    model = getattr(module, entry["className"])()

    count = sum(p.numel() for p in model.parameters())
    assert count == entry["parameters"]

    state = safetensors_torch.load_file(str(FIXTURES / f"{case}.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected
    # Only batch norm running statistics are absent: the app normalizes with the
    # statistics of the example itself, as a model in training mode does.
    assert all(
        key.endswith(("running_mean", "running_var", "num_batches_tracked")) for key in missing
    )
    if entry["ablationCode"]:
        exec(entry["ablationCode"], {"torch": torch, "model": model})

    if entry["batchNorm"]:
        model.train()
    else:
        model.eval()
    with torch.no_grad():
        if entry["tokens"]:
            out = model(*[torch.tensor([ids]) for ids in entry["tokens"]])[0]
        else:
            x = torch.from_numpy(np.load(FIXTURES / f"{case}.input.npy"))[None]
            out = model(x)[0]
        if entry["activation"] == "softmax":
            out = out.softmax(-1)

    expected = torch.from_numpy(np.load(FIXTURES / f"{case}.expected.npy"))
    assert out.shape == expected.shape
    torch.testing.assert_close(out.float(), expected, rtol=2e-3, atol=2e-4)
