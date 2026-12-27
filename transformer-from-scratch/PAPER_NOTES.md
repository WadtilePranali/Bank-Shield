# Attention Is All You Need — Small Reproduction Notes

## 1. Attention Mathematics Implemented

1. **Scaled Dot-Product Attention (Section 3.2.1):**
   $$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
   - If independent components of $q, k \in \mathbb{R}^{d_k}$ have mean $0$ and variance $1$, their dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$. Dividing by $\sqrt{d_k}$ restores variance $1$ so large dot products do not push softmax into tiny-gradient saturation regions.
   - Mask $M$ sets disallowed entries (source/target `<PAD>` tokens and future positions $j > i$ in decoder self-attention) to $-\infty$ prior to softmax so their attention weights become strictly $0$.

2. **Multi-Head Projections (Section 3.2.2):**
   - Inputs are projected linearly into $h = 4$ subspaces ($d_k = d_{model} / h = 16$), attended in parallel, concatenated back to $d_{model} = 64$, and linearly mixed through $W^O$.

3. **Sinusoidal Positional Encoding & Embedding Scaling (Sections 3.4–3.5):**
   - Embeddings are multiplied by $\sqrt{d_{model}}$ so their magnitude matches the fixed sinusoidal waves $PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{model}})$ and $PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{model}})$.

## 2. What Was Reproduced Faithfully

- Full **Encoder-Decoder** stack built solely from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, and raw matrix ops (zero calls to `nn.Transformer` or `nn.MultiheadAttention`).
- **Post-LN residuals**: $\mathrm{LayerNorm}(x + \mathrm{Dropout}(\mathrm{Sublayer}(x)))$ in every encoder/decoder block.
- Bidirectional encoder self-attention (padding-masked), autoregressive causal decoder self-attention (padding + lower-triangular lookahead mask), and encoder-decoder cross-attention.
- Position-wise ReLU feed-forward networks $\max(0, x W_1 + b_1) W_2 + b_2$ and Xavier parameter initialization.

## 3. What Differs from Vaswani et al. (2017)

| Dimension | Paper Base Model | BankShield Reproduction | Why |
|---|---|---|---|
| Dimensions | $d_{model}=512, d_{ff}=2048, N=6, h=8$ (~65M params) | $d_{model}=64, d_{ff}=128, N=2, h=4$ | Fast reproducible CPU training & inspection |
| Optimizer / Schedule | Adam ($\beta_2=0.98$) + inverse-sqrt Noam decay | AdamW ($\beta_2=0.98$) + linear warmup + cosine decay | Smooth convergence over 24 epochs on small batches |
| Regularization | Label smoothing ($\epsilon_{ls}=0.1$) + dropout $0.1$ | Standard cross-entropy + dropout $0.1$ + grad clip `1.0` | Sharp probability calibration on exact token matches |
| Decoding | Beam search ($B=4$, length penalty) | Autoregressive greedy decoding | Deterministic 1-to-1 output on sequence reversal |
| Weight Tying | Shared embedding / pre-softmax weights | Separate embeddings + `lm_head` | Explicit gradient separation for educational clarity |
| Task & Data | WMT'14 En-De / En-Fr BPE translation | Variable-length synthetic token reversal | Self-contained, deterministic test of cross-attention alignment |
