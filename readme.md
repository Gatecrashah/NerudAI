# NerudAI

A small language model that writes poems in the style of Pablo Neruda. You type the first few words, and it continues the poem.

I built it as a hobby project in January 2019.

> **Archived.** I don't expect the web app to run today, because the Python packages weren't pinned to specific versions. The trained model still works, and you can run it with `generate.py`.

## Example

Starting from "My heart":

> My heart looks for her. she went on a ship and she was more than a cat.  
> the sea and the sea

It has a small vocabulary of 1,123 words and symbols, and it sometimes repeats lines from the poems it was trained on.

## Try it

You need [uv](https://docs.astral.sh/uv/). The first run downloads PyTorch.

```sh
git clone https://github.com/Gatecrashah/NerudAI.git
cd NerudAI
uv run generate.py "My heart"
```

Add `--length 40` for a longer poem, `--temperature 0.8` for a stranger one, or `--seed 1` to get the same poem every time.

The model and web app are from 2019. I added `generate.py` in December 2026, with help from Claude, so the original model can run on current PyTorch.

## How it works

1. **Model.** A three-layer AWD-LSTM with 21 million parameters, built with [fastai](https://github.com/fastai/fastai) and PyTorch. It reads a text one word at a time and predicts the next word.
2. **Training.** The model was pre-trained on WikiText-103, a large set of Wikipedia articles, so it already knew general English. I then fine-tuned it on a small set of Neruda's poems.
3. **App.** A Starlette server loads the model and generates 25 tokens (words and punctuation marks) from the words you type.
4. **Deployment.** The app was packaged with Docker and ran on AWS EC2 through Elastic Beanstalk.

## What's in the repo

- `generate.py`: runs the model from the command line
- `app/server.py`: loads the model, generates the text and cleans it up for display
- `app/view` and `app/static`: the web page
- `app/models/neruda_finetuned.pth`: the fine-tuned model weights
- `Dockerfile`: the container used for deployment

## Credits

The web app is adapted from the [fast.ai v3 starter app](https://github.com/render-examples/fastai-v3), which was made for image classification. I changed it to take text and generate poems.
