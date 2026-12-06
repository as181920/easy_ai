# 11 · Transformer: residuals, positions, and normalization

A minimal teaching experiment is implemented and runnable. Prerequisite: 10_attention; review 06 for residuals. Next chapter: [12_gpt](../12_gpt/README.md).

Reuse MultiHead from 10, the residual concept from 06, and the trainer from 02. Combine embedding/position, attention, FFN, and LayerNorm into a network.

EncoderBlock supports bidirectional pre-/post-LN; the causal Block uses pre-LN. EncoderDecoder combines a bidirectional encoder, a causal decoder, and cross-attention. The FFN is a position-wise shared `D→2D/4D→D` projection with GELU.

```ruby
x = x + attention.call(layer_norm1.call(x))
x = x + feed_forward.call(layer_norm2.call(x))
```

LayerNorm computes statistics over features at each sample/position. BatchNorm usually aggregates across batch/spatial dimensions and maintains running buffers. The current LayerNorm does not switch running statistics between train/eval modes, whereas dropout does switch behavior. Normalization does not require weights to have a fixed distribution.

Four-symbol reversal experiment: the Encoder directly predicts reversed positions, comparing learned positions, no positions, no residuals, no normalization, and post-LN. The full EncoderDecoder is trained separately with teacher forcing and evaluated with free-running generation. A bidirectional encoder without positions is permutation-equivariant and cannot infer index order without positional information; tests verify the permutation relationship.

Sinusoidal supplies positional-formula data, while learned positions are used in the default networks. RoPE/ViT/relative positions are further reading, not fully implemented variants in this experiment. On a shallow network and small task, removing residuals or normalization may still work well. These ablations do not imply that larger models do not need them.

Sources: [Transformer](https://arxiv.org/abs/1706.03762), [LayerNorm](https://arxiv.org/abs/1607.06450).

## Data, training, and independent inference

Run commands from the repository root and install dependencies with `bundle install`. Training and model inference default to `auto`: prefer CUDA and fall back to CPU when unavailable. You can also select `--device cpu` explicitly. These experiments use small synthetic datasets and require no model downloads. Limiting threads reduces CPU overhead for tiny tensors:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bundle exec ruby learning/11_transformer/data.rb
bundle exec ruby learning/11_transformer/train.rb --steps 60
bundle exec ruby learning/11_transformer/predict.rb
bundle exec rake test:learning
```

Use `--seed` to change the random seed and `--output` to separate experiment directories. Training also accepts `--device cpu/cuda/auto`. The default output is `runs/learning/11_transformer/default/`; rerunning overwrites artifacts with the same names. `data.rb` exports samples from the data recipe for inspection. The training entry point calls the generators directly and does not depend on that JSON file. Experiment-specific shifts and masks are documented in the experiment source and the actual `data.json`.

For inference, `--model PATH` selects a saved model. `--input PATH` accepts a JSON file containing `{"input": ...}`; the default is a small example with the required shape. Seq2seq/EncoderDecoder perform free-running generation, GPT uses top-1 generation, and other models return scores or reconstructions. RL actor-critic models return policy logits and a value estimate.

## Results and correctness

The [recorded run](results.json) includes the seed, step count, environment, and metrics. The figure below comes from that run; it is not a test acceptance threshold.

![Chapter experiment results](images/encoder-decoder-loss.svg)

[Experiment code](../lib/easy_ai_learning/transformer/experiment.rb) connects the steps; shared data generators are in [course/data.rb](../lib/easy_ai_learning/course/data.rb). Core checks are in the [tests](../test/course/attention_test.rb), with additional gradient comparisons in [derivatives_test.rb](../test/course/derivatives_test.rb). Tests check deterministic formulas, shapes, masks, gradients, state, and parameter updates. They do not train toward a required accuracy or weight distribution.

Artifacts include the actual data, JSON inference state, history, diagnostics, and SVG figures. Full local parameters and histories remain under the ignored `runs/` directory; the repository contains only compact result summaries and figures. The non-neural experiments in 00/07 and the interactive training in 15 use task-specific records rather than forcing every result into a classification-loss format.

## Lab: draw two real model structures in Ruby

Run the examples from the repository root with Graphviz (`dot`) on your PATH.

### Follow a tensor through inference

Read both figures **from bottom to top**. Each arrow carries a tensor into the operation at its tip. At an **Add**, follow both incoming arrows. One carries the sublayer result and the other carries the original input around the sublayer. A frame marked **× N** shows one block; its output becomes the input to the next block.

**Easy AI Decision v09.** Start at the state tokens. The encoder produces a sequence of state vectors. Follow its two outgoing arrows: the interaction block reads the full sequence as keys and values, while masked mean pooling reduces it to a single state vector `s`. On the candidate path, the same encoder processes each question paired with one candidate. Its vectors supply the queries. After interaction and pooling, `q` and `s` meet in the matching head. The model emits one logit per candidate; the predictor converts valid logits into probabilities.

![Decision v09 inference, showing the shared encoder, two state-memory paths, residual connections and scoring head](images/easy-ai-v09-forward.svg)

**Qwen3-4B Q4_K_M.** Follow a token embedding through one of the 36 decoder blocks. The first RMSNorm feeds three projections. Q and K each pass through a per-head RMSNorm and rotary position encoding; V goes directly to attention. Above the first residual addition, follow both feed-forward branches to their elementwise product. After the last block, the vocabulary projection reuses the embedding weights. When generating, the logits at the final input position score the next token. [Qwen3 reference implementation](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)

![Qwen3 inference from token IDs through causal attention, gated feed-forward branches and residual additions to next-token logits](images/qwen3-4b-q4km-forward.svg)

Generate either flow figure as SVG for zooming or PNG for slides by choosing the filename extension. The Decision command also works without a checkpoint, using the default separate encoder and linear scoring head. For Qwen3, use the GGUF download below.

```bash
mkdir -p tmp
bundle exec ruby learning/11_transformer/draw_layers.rb --flow easy_ai tmp/v09-forward.svg \
  runs/decision/expression-retention-v09/arms/no_replay-1337/choice
ruby learning/11_transformer/draw_layers.rb --flow qwen3 tmp/qwen3.png
```

The arrows are specified from the inference code. The Ruby renderer fills in dimensions and selects paths using the Decision configuration or the Qwen3 GGUF header. The diagrams group operations and omit batch reshapes. [Ruby renderer](model_structure/forward.rb) · [Decision wiring](model_structure/decision.dot.erb) · [Qwen3 wiring](model_structure/qwen3.dot.erb)

### Inspect registered modules and stored tensors

In the following trees, each line connects a parent to one of its children.

**Easy AI Decision.** The Ruby example walks the live Torch.rb module's `named_children` and displays three levels. The saved illustration uses the v09 checkpoint (6,627,841 parameters). Without a checkpoint, the first command constructs the repository's default ChoiceModel so the lab also works on a fresh checkout.

```bash
mkdir -p tmp
bundle exec ruby learning/11_transformer/draw_layers.rb easy_ai tmp/decision.svg
# Reproduce the published v09 figure if you have the local experiment:
bundle exec ruby learning/11_transformer/draw_layers.rb easy_ai tmp/v09-layers.svg \
  runs/decision/expression-retention-v09/arms/no_replay-1337/choice
```

![Registered modules in Easy AI Decision v09](images/easy-ai-v09-layers.svg)

**Quantized Qwen3.** Use the official [Qwen3-4B-GGUF Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b). The reader takes the block count, attention head counts, tensor names, storage dimensions and element types from the little-endian GGUF v3 header. It skips the tokenizer arrays and stops after the tensor directory, leaving the weight payload on disk. Q4_K_M is a mixed quantization recipe. Compare the individual Q4_K, Q6_K and F32 tensors in block 0. The other 35 blocks are folded for readability and can use different tensor types.

```bash
# Once, if the file is missing (about 2.5 GB):
mkdir -p data/distillation/downloads
curl -fL --retry 3 -o data/distillation/downloads/Qwen3-4B-Q4_K_M.gguf \
  https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
echo '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5  data/distillation/downloads/Qwen3-4B-Q4_K_M.gguf' | sha256sum -c -

ruby learning/11_transformer/draw_layers.rb qwen3 tmp/qwen3.svg
# An optional third argument selects a GGUF at another path.
```

![Quantized Qwen3 global tensors and the first decoder block](images/qwen3-4b-q4km-layers.svg)

Read the [drawing entry point](draw_layers.rb), [tree construction](model_structure/diagram.rb) and [GGUF header reader](model_structure/gguf.rb). The [core tests](../test/course/model_structure_test.rb) use a tiny offline binary fixture, a live ChoiceModel and Graphviz. Run them with `bundle exec ruby learning/test/course/model_structure_test.rb`.
