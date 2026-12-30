# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.16.0", "numpy==2.6.0"]
# ///
"""Generate a poem with NerudAI's original 2019 weights.

    uv run generate.py "My heart"
"""

import argparse
import pickle
import re
from pathlib import Path

import torch
from torch import nn

APP = Path(__file__).parent / "app"


class LanguageModel(nn.Module):
    """AWD-LSTM as fastai 1.0 built it, without the dropout used in training."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        vocab_size, embedding_size = state["0.encoder.weight"].shape
        self.encoder = nn.Embedding(vocab_size, embedding_size)
        self.rnns = nn.ModuleList()
        self.decoder = nn.Linear(embedding_size, vocab_size)
        weights = {
            "encoder.weight": state["0.encoder.weight"],
            "decoder.weight": state["1.decoder.weight"],
            "decoder.bias": state["1.decoder.bias"],
        }
        for i in range(3):
            old = f"0.rnns.{i}"
            hidden_size = state[f"{old}.weight_hh_l0_raw"].shape[1]
            input_size = state[f"{old}.module.weight_ih_l0"].shape[1]
            self.rnns.append(nn.LSTM(input_size, hidden_size, batch_first=True))
            weights[f"rnns.{i}.weight_hh_l0"] = state[f"{old}.weight_hh_l0_raw"]
            for name in ("weight_ih_l0", "bias_ih_l0", "bias_hh_l0"):
                weights[f"rnns.{i}.{name}"] = state[f"{old}.module.{name}"]
        self.load_state_dict(weights)

    def forward(self, ids, hidden):
        x, new_hidden = self.encoder(ids), []
        for rnn, h in zip(self.rnns, hidden, strict=True):
            x, h = rnn(x, h)
            new_hidden.append(h)
        return self.decoder(x), new_hidden


def tokenize(text: str, vocab: dict[str, int]) -> list[str]:
    tokens = ["xxbos"]
    for word in re.findall(r"\w+|[^\w\s]", text):
        if len(word) > 1 and word.istitle():
            tokens.append("xxmaj")
        tokens.append(word.lower())
    return [t if t in vocab else "xxunk" for t in tokens]


@torch.no_grad()
def generate(model, words, text, length, temperature, min_p):
    vocab = {word: i for i, word in enumerate(words)}
    ids = torch.tensor([[vocab[t] for t in tokenize(text, vocab)]])
    hidden, output = [None] * 3, []
    for _ in range(length):
        logits, hidden = model(ids, hidden)
        probs = logits[0, -1].softmax(-1)
        probs[vocab["xxunk"]] = 0
        probs[probs < min_p] = 0
        next_id = torch.multinomial(probs ** (1 / temperature), 1)
        output.append(words[next_id])
        ids = next_id[None]
    return output


def to_text(start: str, tokens: list[str]) -> str:
    text, change_case = start, None
    for token in tokens:
        if token == "xxbos":
            text += "\n"
        elif token == "xxmaj":
            change_case = str.capitalize
        elif token == "xxup":
            change_case = str.upper
        elif token in {".", "?", "!", ";", ":", ","} or token.startswith("'"):
            text += token
        elif token not in {"(", ")", '"'}:
            text += ("" if text.endswith("\n") else " ") + (change_case(token) if change_case else token)
            change_case = None
    return text


def main():
    parser = argparse.ArgumentParser(description="Generate a poem with NerudAI.")
    parser.add_argument("start", help="the first few words of the poem")
    parser.add_argument("--length", type=int, default=25, help="number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.5, help="higher is more surprising")
    parser.add_argument("--seed", type=int, help="get the same poem every time")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    # PyTorch's LSTM crashes on some Apple Silicon Macs when oneDNN is on.
    torch.backends.mkldnn.enabled = False

    words = pickle.loads((APP / "static/data_lm/itos.pkl").read_bytes())
    # The file predates PyTorch 1.6, so it can't be loaded with weights_only=True.
    checkpoint = torch.load(APP / "models/neruda_finetuned.pth", map_location="cpu", weights_only=False)
    model = LanguageModel(checkpoint["model"]).eval()

    tokens = generate(model, words, args.start, args.length, args.temperature, min_p=0.001)
    print(to_text(args.start, tokens))


if __name__ == "__main__":
    main()
