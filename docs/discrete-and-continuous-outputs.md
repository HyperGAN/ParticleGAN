# Discrete and continuous outputs in norm-less ParticleGAN

When training normalization-free generators and critics (no `LayerNorm`, `RMSNorm`, or `BatchNorm`) under ParticleGAN's gradient-penalized adversarial recipes, output-head geometry and critic activation growth directly control stability.

| Component | Recommended | Avoid | Why |
| --- | --- | --- | --- |
| Discrete generator head | Unbounded `nn.Linear` targeting finite vertices ($`\{0, 1\}^K`$, $`\{-1, +1\}^K`$, or $`\{-1, +1\}^b`$) | `softmax`, `tanh`, `sigmoid`, logit softcaps $`c \tanh(z / c)`$ | Exact vertices sit at $`\pm\infty`$ under squashing maps, driving unbounded logit growth until gradients vanish ($`\mathrm{sech}^2 \to 0`$). |
| Continuous generator head | Unbounded `nn.Linear` targeting finite coordinates ($`[0, 1]`$, $`[-1, 1]`$, or native units) | `tanh`, `sigmoid`, or `clamp` inside `G` during training | Finite targets let `D` reject overshoots ($`+1.0 \to +1.5`$) directly; clamping/squashing kills boundary gradients. |
| Decoding & range bounds | `argmax`, bit threshold, or `clamp` at inference/evaluation only | Non-differentiable or saturating transforms inside training `G` | Keeps `G`'s output Jacobian constant ($`\partial y / \partial h = W`$) throughout training. |
| Norm-less critic (`D`) activations | Strict linear-growth ($`O(\lVert h \rVert)`$): `GELU`, `LeakyReLU`, sigmoid-gated MoE | `SwiGLU`, unnormalized Hadamard/bilinear products $`a \odot b`$ | Unnormalized quadratic products turn $`\lVert \nabla_x D \rVert_2^2`$ into an $`O(\lVert h \rVert^4)`$ cliff that drives `GELU` units dead. |
| Norm-less critic (`D`) losses | Penalized adversarial loss (or detached/separate auxiliary heads) | Mixing unpenalized (`penalty = 0`) auxiliary losses on a shared penalized trunk | Unpenalized heads inflate trunk scale unchecked against R1/R2 penalty resistance. |
| Variable-length transformer sequences | Plain unmasked attention (`scaled_dot_product_attention`) + learned `<PAD>` embeddings | Per-sample `attn_mask` wrappers inside training attention | Keeps models vanilla and on FlashAttention SDPA fast paths; apply sequence masks only at eval-time decoding if needed. |

## 1. Why `softmax`, `tanh`, and logit softcaps fail on norm-less generators

Exact discrete targets — one-hot categorical vectors $`y \in \{0, 1\}^K`$, binary hypercube corners $`y \in \{-1, +1\}^b`$, or sparse indicator vectors — place **100% of real data mass on the boundary vertices** of the simplex or hypercube.

Bounded squashing heads cannot attain those vertices at finite pre-activations:

- **`softmax(z)`** maps $`\mathbb{R}^K`$ strictly into the open simplex $`(0, 1)^K`$. An exact one-hot vertex $`e_i \in \{0, 1\}^K`$ is approached only as the logit margin $`z_i - \max_{j \neq i} z_j \to +\infty`$. Its Jacobian entries $`\partial p_i / \partial z_j = p_i(\delta_{ij} - p_j)`$ vanish as $`p_i \to 1`$ and $`p_{j \neq i} \to 0`$.
- **`tanh(z)`** (and `sigmoid(z)` for $`\{0, 1\}`$) maps strictly into the open interval $`(-1, +1)`$ (or $`(0, 1)`$). Exact endpoints $`\{-1, +1\}`$ live only at $`z \to \pm\infty`$, where the slope collapses exponentially:

$$
\frac{d}{dz}\tanh(z) = \mathrm{sech}^2(z) = 1 - \tanh^2(z) \xrightarrow{\lvert z \rvert \to \infty} 0.
$$

- **Logit softcaps** $`\tilde{z} = c \tanh(z / c)`$ reproduce the same trap. Feeding $`\tilde{z}`$ into `softmax` strictly bounds the maximum attainable probability below $`1`$, creating a permanent gap to exact $`\{0, 1\}`$ real targets; targeting $`\{-c, +c\}`$ directly inherits the same boundary-at-infinity behavior as `tanh`.

**How norm-less `G` collapses:** because the critic $`D`$ can always separate $`p_i = 0.99`$ from an exact real vertex $`1.0`$ (or $`\tanh(z) = 0.99`$ from $`+1.0`$), the adversarial gradient monotonically rewards pushing pre-activation logits larger. Without feature normalization layers to rescale activations, a norm-free generator grows activations without bound until `softmax`/`tanh` enters the flat saturation tail ($`\mathrm{sech}^2 \to 0`$, underflowing to zero gradient in FP32/BF16) and the head freezes dead.

**Contrast with natural RGB images:** natural images scaled to $`[-1, 1]`$ concentrate their pixel density strictly inside the open interior $`(-1, +1)`$ (midtones, smooth gradients, textures) rather than exclusively on the corners $`\{-1, +1\}^d`$. Pushing pre-activations toward $`\pm\infty`$ immediately produces clipped, oversaturated pixels that $`D`$ rejects as fake, giving `tanh` a restoring gradient back into the interior. Exact discrete vertices — and continuous targets with substantial mass on endpoints such as $`0`$ or $`1`$ — have no such interior restoring force.

## 2. The ByteGAN / ParticleGAN solution: unbounded `nn.Linear` heads

Instead of constraining `G` with squashing activations, emit **unbounded `nn.Linear` outputs** directly in $`\mathbb{R}^d`$ targeting finite real coordinates:

- **Discrete categorical heads:** encode real targets as finite one-hot vectors $`\{0, 1\}^K`$ or signed vectors $`\{-1, +1\}^K`$; during inference/evaluation, decode with `argmax(dim=-1)`.
- **Discrete binary / codebook heads (ByteGAN):** encode $`2^b`$ symbols as binary hypercube corners $`\{-1, +1\}^b`$ (or $`\{0, 1\}^b`$); during inference/evaluation, decode with threshold `values >= 0.0` (or `>= 0.5`).
- **Continuous heads:** target finite real coordinates directly (e.g., $`[0, 1]`$ or $`[-1, 1]`$); leave outputs unclamped during training and apply `clamp(min, max)` **only at inference/evaluation time** if downstream consumers require hard bounds.

Because every target coordinate (such as $`-1.0`$, $`0.0`$, or $`+1.0`$) is a **finite interior point of $`\mathbb{R}^d`$**:

1. **Two-sided critic anchoring at $`O(1)`$:** undershooting ($`+1.0 \to +0.6`$) looks fake to $`D`$, and **overshooting ($`+1.0 \to +1.5`$) is immediately fake to $`D`$** as well. Unbounded activation growth is punished rather than rewarded, keeping norm-less `G` naturally anchored at $`O(1)`$.
2. **Non-saturating gradients everywhere:** for $`y = W h + b`$, the head Jacobian $`\partial y / \partial h = W`$ is independent of output magnitude — there is no vanishing-gradient dead zone even if early updates briefly overshoot the target interval.

```python
import torch
from torch import nn


class UnboundedMixedHead(nn.Module):
    """Unbounded linear outputs during training; decode/clamp at eval only."""

    def __init__(self, hidden_dim: int, num_classes: int, cont_dim: int) -> None:
        super().__init__()
        self.disc_head = nn.Linear(hidden_dim, num_classes)  # targets {0, 1}^K or {-1, +1}^K
        self.cont_head = nn.Linear(hidden_dim, cont_dim)     # targets [0, 1]^c or [-1, 1]^c

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Training: raw unbounded linear coordinates (no softmax, tanh, softcap, or clamp).
        return self.disc_head(h), self.cont_head(h)

    @torch.no_grad()
    def decode(self, disc_raw: torch.Tensor, cont_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Inference / evaluation only.
        class_id = disc_raw.argmax(dim=-1)
        cont_clamped = cont_raw.clamp(-1.0, 1.0)
        return class_id, cont_clamped
```

### Reference implementation in this repository

The ByteGAN benchmarks in [`benchmarks/toy_audit/api_bytegan.py`](../benchmarks/toy_audit/api_bytegan.py) and [`lib/toy_models.py`](../lib/toy_models.py) demonstrate this pattern end to end:

- **Target encoding:** all 256 `uint8` bytes live at the finite 8-bit hypercube corners $`\{-1, +1\}^8`$ (`BYTE_CORNERS`, `sample_byte_target`).
- **Norm-less linear generator:** `SimpleMLPGenerator` in [`lib/toy_models.py`](../lib/toy_models.py) stacks `nn.Linear` + `nn.LeakyReLU(0.2)` layers and terminates with an **unbounded `nn.Linear(in_dim, out_dim)`** — no normalization layers and no `tanh` or `softmax`.
- **Eval-only decoding and amplitude verification:** `decode_bytes` snaps raw $`\mathbb{R}^8`$ outputs via threshold (`values >= 0.0`), while `score_bytegan_hypercube8` checks crisp corner convergence (`rms_bit_error <= 0.12`, `bit_tol = 0.25`) and explicitly rejects amplitude explosion (`hypercube8_exploded_amplitude_negative` tests `5.0 * BYTE_CORNERS`).
- **Recorded Forge results:** on the single-seed (`seed = 0`) NVIDIA L4 Forge suite, `unified-v20` passes all 5 terminal checks on both [`bytegan_hypercube8`](../reports/forge/experiments/bytegan_hypercube8.md) and [`bytegan_bigan_dictionary`](../reports/forge/experiments/bytegan_bigan_dictionary.md) with unbounded linear outputs.

> [!NOTE]
> For the legacy `bispf_optimized` recipe's explicit `input_domain="categorical"` critic-penalty flag (whose small 4-category walkthrough uses a softmax generator), see [`docs/bispf-input-domains.md`](bispf-input-domains.md). For norm-less generators under modern ParticleGAN recipes (such as `unified_v20`), prefer unbounded `nn.Linear` output heads targeting finite coordinates in $`\mathbb{R}^d`$.

## 3. Companion rules for norm-less critics (`D`) under R1/R2 gradient penalty

Making `G` unbounded and norm-free is only half the contract; a norm-less critic `D` trained under R1/R2 (or Born–Infeld / mixed-derivative) input-gradient penalties must satisfy two structural rules.

### Maintain strict linear-growth ($`O(\lVert h \rVert)`$) activations throughout `D`

Fix a unit-scale input $`x`$ and consider a norm-less critic trunk producing features $`h(x)`$ of scale $`s = \lVert h \rVert`$ with $`\nabla_x h(x) = O(s)`$:

- **Linear-growth blocks (`GELU`, `LeakyReLU`, `ReLU`, sigmoid-gated MoE):**
  A standard `GELU` / `LeakyReLU` MLP block satisfies $`f(h) = O(s)`$ and $`\nabla_x f(h) = O(s)`$. Likewise, a **sigmoid-gated MoE** layer $`\sum_e \sigma(g_e(h)) \cdot E_e(h)`$ (or softmax-routed MoE over linear-growth experts $`E_e`$) keeps routing gates bounded in $`(0, 1)`$ — with $`\sigma'(g_e(h))`$ decaying exponentially outside the narrow $`\lvert g_e(h) \rvert = O(1)`$ switching band — preserving $`O(s)`$ output and gradient growth across feature space. The R1/R2 squared gradient penalty scales smoothly as:

$$
\lVert \nabla_x D_{\mathrm{linear}}(x) \rVert_2^2 = O(\lVert h \rVert^2).
$$

- **Quadratic feature products (`SwiGLU`, unnormalized Hadamard/bilinear products $`a(h) \odot b(h)`$):**
  When two unnormalized $`O(s)`$ feature branches multiply — as in `SwiGLU` ($`\mathrm{SiLU}(W_1 h) \odot (W_2 h)`$) or any bilinear/Hadamard product $`a(h) \odot b(h)`$ — the forward output scales quadratically as $`O(s^2)`$, and by the product rule $`\nabla_x(a \odot b) = (\nabla_x a) \odot b + a \odot (\nabla_x b) = O(s^2)`$. The R1/R2 squared gradient norm therefore becomes a quartic cliff:

$$
\lVert \nabla_x D_{\mathrm{quad}}(x) \rVert_2^2 = O(\lVert h \rVert^4),
$$

and stacking $`L`$ unnormalized quadratic blocks compounds this to $`O(\lVert h \rVert^{2^{L+1}})`$. When an update hits that $`O(\lVert h \rVert^4)`$ penalty cliff, the penalty backward pass slams weights and biases strongly negative to crush $`\lVert \nabla_x D \rVert_2^2`$, pushing `GELU` units deep into their negative tail ($`\mathrm{GELU}(u) \approx 0, \mathrm{GELU}'(u) \approx 0`$) until they become 100% dead and critic gradients vanish.

**Rule:** keep every layer in a norm-less critic strictly $`O(\lVert h \rVert)`$ (`GELU`, `LeakyReLU`, `Linear`, sigmoid-gated or softmax-routed MoE with linear-growth experts). Avoid `SwiGLU` and any unnormalized quadratic/Hadamard product `a * b`.

### Do not pair unpenalized (`penalty = 0`) auxiliary critic losses with penalized adversarial losses

If a norm-less critic trunk is shared between an R1/R2-penalized adversarial head and an unpenalized (`penalty = 0`) auxiliary objective (for example, an auxiliary classifier, regressor, or contrastive head trained through `D`'s trunk with zero gradient penalty):

- The unpenalized loss can freely inflate trunk norms and sharpen feature boundaries to reduce auxiliary loss, while the R1/R2 penalty resists input-gradient growth on the same trunk.
- This conflict either triggers recurring gradient-penalty spikes or forces the adversarial readout weights to collapse toward zero to satisfy the penalty while the unpenalized head dominates trunk scale, starving `G` of adversarial signal.

**Rule:** keep `D` purely adversarial, detach auxiliary heads (or isolate them in separate modules), or ensure any loss backpropagating into `D`'s shared trunk is governed by compatible gradient regularization.

## 4. Variable-length sequences in norm-less transformers

When norm-less transformer generators or critics operate on variable-length padded sequences, prefer **plain unmasked attention with learned `<PAD>` embeddings** over custom `MaskedAttention` layers or per-sample boolean/additive attention masks:

- Replace padded token positions with a trainable `<PAD>` embedding vector and call plain `torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None)` (or your vanilla unmasked attention block).
- **Keeps architectures vanilla and fast:** unmasked SDPA stays directly on FlashAttention fast paths, avoids fallbacks to slower `MATH` attention kernels or `-inf` all-masked-row `NaN` edge cases, and works cleanly with ParticleGAN's forward-mode AD (`fwAD`) critic penalty pass-through.
- **Clean gradients without norms:** learned `<PAD>` embeddings receive well-behaved gradients in both `G` and `D`, allowing attention heads to distinguish and ignore padded slots without normalization layers stabilizing masked softmax rows.
- **Mask only at eval decoding if needed:** when a task selects discrete positions (such as span or token `argmax` over valid non-pad slots), apply the sequence validity mask **only at inference/evaluation decoding time**, never inside training attention or training output heads.

## 5. Quick checklist

1. **Generator heads:** plain `nn.Linear` targeting finite real coordinates ($`\{0, 1\}`$, $`\{-1, +1\}`$, $`[0, 1]`$, $`[-1, 1]`$) — zero `softmax`, `tanh`, `sigmoid`, `clamp`, or logit softcap during training.
2. **Decoding / clamping:** `argmax`, threshold, and `clamp` run only at inference/evaluation.
3. **Critic activations:** strict $`O(\lVert h \rVert)`$ growth throughout `D` (`GELU`, `LeakyReLU`, sigmoid-gated MoE) — zero `SwiGLU`, zero unnormalized Hadamard/bilinear products `a * b`.
4. **Critic objectives:** no unpenalized (`penalty = 0`) auxiliary losses sharing a penalized critic trunk.
5. **Variable-length transformers:** plain unmasked SDPA with learned `<PAD>` embeddings; valid-position masks at eval decoding only.

See also: [README](../README.md) · [API reference](api.md#reference-index) · [BISPF input domains](bispf-input-domains.md) · [`benchmarks/toy_audit/api_bytegan.py`](../benchmarks/toy_audit/api_bytegan.py) · [`lib/toy_models.py`](../lib/toy_models.py)
