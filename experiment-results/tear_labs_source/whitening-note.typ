#set page(
  paper: "us-letter",
  margin: (x: 0.48in, top: 0.36in, bottom: 0.34in),
)
#set text(font: "New Computer Modern", size: 8.2pt, fill: rgb("#111827"))
#set par(justify: true, leading: 0.47em, spacing: 0.46em)
#show math.equation: set text(font: "New Computer Modern Math", size: 8.2pt)

#show heading.where(level: 1): it => {
  v(0.55em, weak: true)
  text(size: 9.6pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  v(0.28em, weak: true)
}

#let box_note(title, bg, stroke_col, body) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 2pt + stroke_col, rest: 0.45pt + rgb("#cbd5e1")),
  inset: (x: 7pt, y: 4.5pt),
  radius: 2pt,
  breakable: false,
)[
  #text(weight: "bold", fill: stroke_col)[#title.] #body
]

// Ryan O'Donnell lecture-note header box
#block(
  width: 100%,
  stroke: (top: 1.4pt + rgb("#0f172a"), bottom: 0.8pt + rgb("#0f172a")),
  inset: (top: 5pt, bottom: 5pt),
)[
  #grid(
    columns: (1fr, auto),
    align: (left, right),
    text(size: 7.8pt, tracking: 0.04em, fill: rgb("#475569"))[*TEAR LABS RESEARCH NOTE* #h(0.5em) $dot.c$ #h(0.5em) Modded-NanoGPT Track 3],
    text(size: 7.8pt, fill: rgb("#475569"))[124M GPT-2 $dot.c$ FineWeb-10B],
  )
  #v(1.5pt)
  #align(center)[
    #text(size: 12.6pt, weight: "bold")[Whitening Activation Space in Transformers: Loss vs. Metric] \
    #v(1pt)
    #text(size: 8.1pt, style: "italic", fill: rgb("#334155"))[Why Von Neumann entropy in the loss loses to Muon, while the same covariance matrix inside Muon beats PR \#323 by 75–100 steps.]
  ]
]

#v(1pt)

= 1. Setup & The Two-Phase Geometry of LM Activations
Suppose a transformer layer outputs token activations $H in RR^(N times D)$ ($N = B T = "524,288" >> D = 768$). Row-normalize to unit vectors $hat(z)_i = h_i \/ norm(h_i)_2$ (or center first: $tilde(z)_i = (h_i - macron(h))\/norm(h_i - macron(h))_2$). By the dual trick, the $N times N$ Gram matrix $frac(1, N) hat(Z) hat(Z)^top$ and the $D times D$ feature density matrix $rho = frac(1, N) hat(Z)^top hat(Z) in RR^(D times D)$ ($op("tr")(rho) = 1$) share the *exact same* nonzero eigenvalues ${lambda_i}_(i=1)^D$. Its Von Neumann entropy and *effective rank* are
$ S(rho) = -sum_(i=1)^D lambda_i log(lambda_i + epsilon) in [0, log D], #h(2em) r_"eff" := exp(S(rho)) in [1, D]. $

#box_note("Empirical Fact (Two-Phase Rank Curve)", rgb("#f8fafc"), rgb("#334155"))[
  On 124M FineWeb-10B, all 12 layers *collapse* together at steps 5–20 ($r_"eff": 331 -> 3.2$ on Muon; $-> 1.0$ on AdamW), expand to $r_"eff" approx 139$ by step 200, and then *naturally compress* back down to $11$–$44$ during cooldown to match Zipfian logits and attention sinks.
]

= 2. Attempt 1: Whitening the _Objective_ (VN Auxiliary Loss)
Following Naked VN, add $-lambda(t) S(rho)$ to cross-entropy: $cal(L) = cal(L)_"CE" - lambda(t) S(rho)$, whose Hellmann–Feynman gradient is $partial S \/ partial rho = -(log rho + I)$ (smooth even at eigenvalue crossings; or use the matmul-only Rényi-2 proxy $H_2(rho) = -log norm(rho)_F^2$). Centering ($h_i - macron(h)$) is essential so VN does not fight the attention-sink mean vector.

*Why it splits AdamW vs. Muon.* On AdamW (trapped at $r_"eff" approx 1.0$–$2.1$ through step 100), VN breaks collapse and cuts val loss by *$-0.355$* (`4.621` $->$ `4.267`, 1k steps). On Muon, VN wins early ($-0.045$ to $-0.091$ at steps 50–125) *but loses late* (`3.2805` vs. `3.2776`, $+0.0029$ at step 3,250, even when decayed to $0$ by step 650). The reason is elementary: $nabla cal(L) = 0 ==> nabla cal(L)_"CE" = lambda nabla S(rho) != 0$. Modifying the loss shifts the optimum away from the naturally compressed CE basin.

#v(-1pt)
#align(center, image("whitening-fig.svg", width: 97%))
#v(-2pt)

= 3. Attempt 2: Whitening the _Metric_ (Bilateral K-FAC-Muon)
*Wait—doesn't Muon's Newton–Schulz already whiten gradients?* Not along the activation axis! For a linear layer $y = W x$ ($W in RR^(d_"out" times d_"in")$), the gradient $G = EE[delta_y x^top]$ is skewed and cross-correlated by input covariance $A = EE[x x^top]$, and any step $Delta W$ perturbs output activations by $Delta y = Delta W x$, whose energy along input eigen-direction $v_i$ scales with $sigma_i^2$. The Kronecker-factored Fisher block is $F_W approx S times.o A$. Rather than changing $cal(L)_"CE"$, we whiten $G$ on *both sides* inside Muon before momentum and Newton–Schulz:

#box_note("Algorithm (Bilateral K-FAC-Muon)", rgb("#eff6ff"), rgb("#1d4ed8"))[
  Every $R = 32$ steps, maintain smooth EMAs ($alpha = 0.05$, damping $gamma = 0.2$, 4-block-diagonal `768×768` for `3072` MLP axes):
  $ A_t <- (1 - alpha) A_(t-1) + alpha dot 1/N X^top X, #h(1.2em) P_R = (A_t + gamma (op("tr")(A_t))/d I)^(-1/4) #h(1.4em) "(forward hook on inputs " X ")" $
  $ hat(G)_t = G_t / (norm(G_t)_F + epsilon), #h(0.8em) L_t <- (1 - alpha) L_(t-1) + alpha dot hat(G)_t hat(G)_t^top, #h(0.8em) P_L = (L_t + gamma (op("tr")(L_t))/d I)^(-1/4) #h(1.0em) "(unit-trace density matrix)" $
  Precondition $tilde(G)_t = P_L G_t P_R$, then run standard Track 3 Muon (Nesterov $mu = 0.95$, 12-step Newton–Schulz $op("NS")_(12)$, aspect scaling) with per-module LRs ($0.8 times$ `qkv`, $1.0 times$ `attn.proj`, $1.2 times$ `mlp.fc/proj`).
]

*Three mathematical keys:* (i) *Zero objective bias:* $P_L, P_R succ 0 ==> P_L G P_R = 0 <==> G = 0$, preserving the exact CE minimum through cooldown. (ii) *Scale invariance from Naked VN:* normalizing $hat(G)_t$ gives $op("tr")(L_t) = 1$, so damping $gamma = 0.2$ never drifts as gradients shrink. (iii) *Quarter-root balance:* since $op("NS")$ already applies polar flattening, $(-1/4, -1/4)$ beats $(-1/2, -1/2)$, and smooth $(alpha=0.05, gamma=0.2)$ beats noisy $(alpha=0.10, gamma=0.1)$.

= 4. Track 3 Experiments (vs. Konstantin Mishchenko PR \#323) & Next Ideas
#grid(
  columns: (1.35fr, 1fr),
  gutter: 9pt,
  [
    #set text(size: 7.75pt)
    #table(
      columns: (auto, auto, auto, auto),
      align: (left, right, right, right),
      inset: (x: 4.2pt, y: 2.8pt),
      stroke: (x, y) => if y == 0 { (top: 1pt + rgb("#0f172a"), bottom: 0.7pt + rgb("#0f172a")) } else if y == 7 { (bottom: 1pt + rgb("#0f172a")) } else if y == 6 { (top: 0.4pt + rgb("#94a3b8")) } else { none },
      [*Arm* (524K tok/step, 10.48M val)], [*3200*], [*Final*], [*vs \#323*],
      [PR \#323 baseline (3250 steps)], [3.2798], [3.27761], [—],
      [\+ VN aux loss (centered, decay20)], [3.2828], [3.28053], [+0.0029],
      [\+ Per-module LR only (`0.8/1.0/1.2×`)], [3.2773], [3.27492], [−0.0027],
      [\+ Right $A^(-1/2)$ only (`r=32, d=0.2`)], [3.2788], [3.27659], [−0.0010],
      [\+ Bilateral $L^(-1/4) G A^(-1/4)$ only], [3.2780], [3.27583], [−0.0018],
      [*\+ Bilateral + Per-mod LR (3250)*], [*3.2753*], [*3.27293*], [*−0.0047*],
      [*Direct 3,175 steps* ($n=2$ mean)], [—], [*3.27664*], [*−75 steps*],
    )
    #v(2pt)
    #text(size: 7.5pt, fill: rgb("#334155"))[
      Bilateral whitening and per-module LR stack *105% additively* ($-0.0018 - 0.0027 = -0.0045$ vs. $-0.0047$, $approx -104$ steps). At *3,175 steps* (seeds 1337, 42: `3.27675`, `3.27652`), it clears Track 3's formal $p < 0.001$ bar: $(3.28 - 3.27664)sqrt(2) = 0.00476 >= 0.004$ and pairwise vs. PR \#323 ($0.00697 >= 0.004$).
    ]
  ],
  [
    #box_note("Remark (Sharpest Open Ideas)", rgb("#f8fafc"), rgb("#475569"))[
      #set text(size: 7.6pt)
      #set par(leading: 0.62em, spacing: 0.52em)
      *1. Dual-metric NS:* map back via $P_L op("NS")(P_L M P_R) P_R$ (exact activation-space spectral trust region).

      *2. True K-FAC left factor:* backward-hook $S = frac(1,N) delta_Y^top delta_Y$ instead of batch-averaged $G G^top$.

      *3. Graft $A^(-1/4)$ onto WR \#46 (2,690):* replace noisy $G^top G$ in SOAP-Muon with 524K-token $X^top X\/N$.

      *4. Whiten `lm_head`:* right-precondition AdamW on `lm_head` by $A_"final"^(-1/4)$ ($r_"eff" approx 28$).

      *5. Track 1 fast root:* 5-step coupled NS for $A^(-1/4)$ in bf16 ($< 0.5\%$ wall-clock overhead).
    ]
  ],
)
