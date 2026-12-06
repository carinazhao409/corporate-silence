
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from train_neural import Classifier, tokens, encode
from inference import Predictor


def test_tokenization():
    assert tokens("Revenue increased by 12%.") == [
        "revenue", "increased", "by", "12", "%", "."
    ]


def test_unknown_token():
    vocab = {"<pad>": 0, "<unk>": 1, "revenue": 2}
    assert encode("revenue growth", vocab, 128) == [2, 1]


def test_sequence_truncation():
    vocab = {"<pad>": 0, "<unk>": 1, "revenue": 2}
    result = encode("revenue " * 200, vocab, 128)
    assert len(result) == 128


@pytest.mark.parametrize(
    "context,attention",
    [(False, False), (True, False), (True, True)]
)
def test_model_output_shape(context, attention):
    model = Classifier(
        size=100,
        context=context,
        attention=attention
    )

    question = torch.tensor([[2, 3, 4, 0]])
    answer = torch.tensor([[5, 6, 7, 8]])

    output = model(question, answer)

    assert output.shape == (1, 3)
    assert torch.isfinite(output).all()


def test_attention_backward():
    model = Classifier(
        size=100,
        context=True,
        attention=True
    )

    question = torch.tensor([[2, 3, 0]])
    answer = torch.tensor([[4, 5, 6, 0]])

    output = model(question, answer)
    loss = torch.nn.CrossEntropyLoss()(
        output, torch.tensor([1])
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert model.embedding.weight.grad is not None


@pytest.mark.parametrize(
    "experiment",
    ["E03", "E04", "E05", "E06", "E07", "E08"]
)
def test_checkpoint_inference(experiment):
    checkpoint = Path("checkpoints") / f"{experiment}.pt"

    if not checkpoint.exists():
        pytest.skip(f"{experiment} checkpoint unavailable")

    model = Predictor(experiment)

    sample = pd.DataFrame({
        "question": [
            "Why did margins decline?",
            "What was revenue growth?"
        ],
        "answer": [
            "Raw material costs increased.",
            "Revenue increased by 12%."
        ]
    })

    scores = model.predict(sample)

    assert scores.shape == (2, 3)
    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert (scores <= 1).all()
    assert np.allclose(scores.sum(axis=1), 1, atol=1e-5)
