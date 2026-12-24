# GPT From Scratch

A small decoder-only Transformer in PyTorch that learns to write Shakespeare one character at a time. Attention, multi-head attention and the Transformer block are written by hand, following *Attention Is All You Need*.

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

## Architecture

```mermaid
flowchart TD
    A[Characters] --> B[Token embedding + position embedding]
    B --> C["Transformer block, repeated 4 times:<br/>LayerNorm → masked multi-head attention → add residual<br/>LayerNorm → feed-forward → add residual"]
    C --> D[LayerNorm]
    D --> E[Linear layer: one score for each of 65 characters]
    E --> F[Sample the next character and add it to the context]
```

The causal mask means each position can only look at earlier characters. That is what makes the model able to generate text.

| Setting | Value |
|---|---|
| Parameters | 110,657 |
| Layers / heads | 4 / 4 |
| Embedding size | 64 |
| Context length | 32 characters |
| Vocabulary | 65 characters |
| Batch size | 16 |
| Optimizer | AdamW, learning rate 1e-3 |
| Training steps | 5,000 |

## Results

| | Train loss | Validation loss |
|---|---:|---:|
| Step 0 | 4.326 | 4.326 |
| Step 4,999 | 1.816 | 1.945 |

![Training and validation loss over 5,000 steps](docs/images/loss.png)

A sample from the trained model:

```text
QUEEN Eliky; notize to dones, cownters he dimpilfor:

KING EDWARD II:
Ay, when these;
in him cidge be to pace! leopl:
```

It has learned the layout of a play, speaker names and the rhythm of the lines. The words are often invented, which is expected from a 0.11M-parameter character model.

## Run it

```bash
git clone https://github.com/RED-Mushaf-Ali-Mir/Generative-Pre-trained-Transformer-.git
cd Generative-Pre-trained-Transformer-
pip install torch jupyter
jupyter notebook notebooks/GenerativelyPretrainedTransformer.ipynb
```

The first cell downloads Tiny Shakespeare (about 1.1 MB). A copy is also in `data/Shakespere.txt`. The notebook uses a GPU if there is one.

## Differences from the paper

- Attention scores are scaled by the embedding size (64), not the head size (16).
- The feed-forward layer keeps the width at 64 instead of expanding it four times.
- Positions use learned embeddings instead of sine and cosine.
- LayerNorm comes before each sub-layer (pre-norm).

## Credits

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- Andrej Karpathy, *Neural Networks: Zero to Hero*, and the Tiny Shakespeare dataset

I wrote about building it here: [Building a decoder-only Transformer, one attention head at a time](https://red-mushaf-ali-mir.github.io/posts/transformer.html).

## Author

**Mushaf Ali Mir** · [GitHub](https://github.com/RED-Mushaf-Ali-Mir) · [Portfolio](https://red-mushaf-ali-mir.github.io)
