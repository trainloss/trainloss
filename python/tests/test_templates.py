"""Checks the training templates in templates/ against the transformers implementation."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"
TINY = {
    "vocab_size": 97,
    "hidden_size": 64,
    "intermediate_size": 160,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
}
TEXT = "The quick brown fox jumps over the lazy dog. " * 40


@pytest.fixture(scope="module")
def model_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "template_model", TEMPLATES / "pretrain" / "model.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["template_model"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tied", [True, False])
def test_checkpoint_matches_transformers(
    tmp_path: Path, model_module: ModuleType, tied: bool
) -> None:
    torch.manual_seed(0)
    config = model_module.ModelConfig(
        **TINY, tie_word_embeddings=tied, bos_token_id=1, eos_token_id=2
    )
    model = model_module.CausalLM(config)
    with torch.no_grad():
        # Norm weights start at one; other values show whether both apply them alike.
        for parameter in model.parameters():
            if parameter.dim() == 1:
                parameter.uniform_(0.5, 1.5)
    model.save(tmp_path, torch.float32)
    reference = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).float().eval()
    model.eval()

    ids = torch.randint(0, config.vocab_size, (2, 48))
    with torch.no_grad():
        ours, loss = model(ids[:, :-1], ids[:, 1:])
        theirs = reference(ids, labels=ids)
    torch.testing.assert_close(ours, theirs.logits[:, :-1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(loss, theirs.loss, atol=1e-5, rtol=1e-5)

    loaded = model_module.CausalLM.load(tmp_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids)[0], model(ids)[0])


def make_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=120, special_tokens=["<unk>", "<s>", "</s>"])
    tokenizer.train_from_iterator([TEXT], trainer)
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    )
    fast.save_pretrained(folder)


def run(script: str, *args: str, cwd: Path) -> str:
    result = subprocess.run(
        [sys.executable, script, *args], cwd=cwd, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def read_metrics(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


TRAIN_ARGS = [
    "--hidden_size", "32", "--intermediate_size", "64", "--num_hidden_layers", "2",
    "--num_attention_heads", "4", "--num_key_value_heads", "2",
    "--max_position_embeddings", "64", "--block_size", "32", "--micro_batch_size", "4",
    "--grad_accum_steps", "2", "--learning_rate", "3e-3", "--min_lr", "3e-4",
    "--warmup_steps", "5", "--log_interval", "5", "--eval_interval", "20",
    "--eval_batches", "2", "--save_interval", "20",
]  # fmt: skip


def test_pretrain_template_learns_and_resumes(tmp_path: Path) -> None:
    project = tmp_path / "project"
    shutil.copytree(TEMPLATES / "pretrain", project)
    make_tokenizer(tmp_path / "tokenizer")
    (project / "corpus").mkdir()
    for index in range(4):
        (project / "corpus" / f"{index}.txt").write_text(TEXT, encoding="utf-8")

    run("prepare.py", "corpus", "--tokenizer", str(tmp_path / "tokenizer"), cwd=project)
    meta = json.loads((project / "data" / "meta.json").read_text("utf-8"))
    assert meta["dtype"] == "uint16" and meta["train_tokens"] > 0 and meta["val_tokens"] > 0

    run("train.py", "--name", "tiny", "--max_steps", "60", *TRAIN_ARGS, cwd=project)
    metrics = read_metrics(project / "runs" / "tiny" / "metrics.jsonl")
    losses = [row["loss"] for row in metrics if "loss" in row]
    assert [row["step"] for row in metrics if "eval/loss" in row] == [20, 40, 60]
    # Repeated text is easy to fit; the loss has to fall well below its starting value.
    assert losses[-1] < 0.5 * losses[0]

    run("train.py", "--name", "tiny", "--max_steps", "70", "--resume", *TRAIN_ARGS, cwd=project)
    steps = [row["step"] for row in read_metrics(project / "runs" / "tiny" / "metrics.jsonl")]
    assert steps[-3:] == [65, 70, 70]

    checkpoint = project / "out" / "tiny"
    model = transformers.AutoModelForCausalLM.from_pretrained(checkpoint)
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
    ids = tokenizer("The quick brown", return_tensors="pt").input_ids
    assert model(ids).logits.shape[-1] == meta["vocab_size"]


def test_finetune_template_writes_trainer_state(tmp_path: Path, model_module: ModuleType) -> None:
    pytest.importorskip("accelerate")
    project = tmp_path / "project"
    shutil.copytree(TEMPLATES / "finetune", project)
    base = tmp_path / "base"
    make_tokenizer(base)
    tokenizer = transformers.AutoTokenizer.from_pretrained(base)
    config = model_module.ModelConfig(
        **{**TINY, "vocab_size": len(tokenizer)},
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    model_module.CausalLM(config).save(base, torch.float32)
    (project / "notes.jsonl").write_text(
        "\n".join(json.dumps({"text": TEXT}) for _ in range(6)), encoding="utf-8"
    )

    run(
        "train.py", "notes.jsonl", "--model", str(base), "--name", "ft", "--block_size", "32",
        "--batch_size", "2", "--grad_accum_steps", "1", "--max_steps", "4", "--warmup_steps", "1",
        "--log_steps", "1", "--eval_steps", "2", "--save_steps", "2", "--val_fraction", "0.2",
        cwd=project,
    )  # fmt: skip
    state = json.loads((project / "out" / "ft" / "trainer_state.json").read_text("utf-8"))
    assert state["global_step"] == 4
    assert any("eval_loss" in row for row in state["log_history"])
    assert (project / "out" / "ft" / "final" / "config.json").is_file()
    assert (project / "out" / "ft" / "checkpoint-4").is_dir()
