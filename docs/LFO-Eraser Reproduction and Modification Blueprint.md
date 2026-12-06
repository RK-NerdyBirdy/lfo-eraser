# LFO-Eraser Reproduction and Modification Blueprint

Base paper: Zhang, Lu and Sang, IEEE TMM 28 (2026) · Dec 5, 2026

## Read this first

The project is defensible, but its core fix is narrower and cleaner than planned: replace one single-sample residual inside Eq. 17 with its cell mean. Reproducing the paper exactly is not possible, so every missing setting below is a declared assumption.

### Corrections to the plan

| Planned claim | Audit finding | What to write instead |
| --- | --- | --- |
| x's own term (1/k) log M(x) is the leak | The term is needed to balance the classes. Only its within-cell residual leaks (2.1) | Replace it with its cell mean; do not just delete it |
| Within-group correlation of patch and model logits proves leakage | It is 1 by construction on distilled targets. On test data its size depends on separability, and the slope can even turn negative (2.1) | Make the residual slope κ the primary test; report the correlation beside it |
| Switching reverse KL to a cross-entropy group classifier is a second fix | A reverse-KL patch trained on centroid targets has the same population optimum (2.3) | The target change is the fix; the classifier is an estimator choice |
| abs(Φ(d₁/2) − Φ(d₀/2)) is an irreducible Equalized-Odds gap | It is the gap at the group-balanced-accuracy optimum. Moving thresholds can shrink it (2.5) | It cannot be reduced without losing average group accuracy |
| k = 10 is strictly required for Wilcoxon p < 0.05 | Any k ≥ 6 can reach it; k = 5 cannot | Keep k = 10 for multiple-comparison headroom |
| Joint centroids remove only B1 ⟂ B2 ∣ Y | Eq. 21 also needs a uniform p(y). Joint cells can be nearly empty (2.4) | State both assumptions and add shrinkage |
| The four listed controls are enough | None separates class-imbalance correction from group debiasing | Add a pooled, group-blind offset control |
| LFO-Eraser is a new kind of post-processing | With known b and binary y it is a per-group threshold. Related work covers [additive corrections without test attributes](https://arxiv.org/pdf/2312.02592) and [post-processing with imperfect group labels](https://proceedings.mlr.press/v108/awasthi20a.html) | Lead with the audit and the exact decomposition of Eraser |

### Defects found in the published paper

| Where | Problem | Consequence |
| --- | --- | --- |
| Table II COMPAS AdvDebias+Eraser; Table IV CARE Attractive; Table V DI Attractive; Table IX ViT-L/14 Eraser | Worst group accuracy exceeds average − EqualOdds/2 (bounds 58.02, 68.60, 68.43, 68.74; reported 58.32, 68.79, 69.35, 71.77). Impossible for four cells under Eq. 20 and an unweighted average | A typo or a different metric definition; do not tune to these rows |
| Table VI | 108.00 / 1.10 = 98×, not over 100×. The FLOPs also imply calibration ≈ 2% of training size, if both use one convention and 100 epochs | Conflicts with the stated 1/6 versus 5/6 split (20%) |
| Page 4282 guideline | Recommends about 10% of training data for calibration | A third calibration size |
| [arXiv v1](https://arxiv.org/html/2404.04814v1/) versus journal | v1 states a 60/20/20 split, yet its vanilla LSAC, COMPAS and CelebA Blonde numbers match the journal's | The split behind the tables is uncertain |
| Table V and Section V-E | Text says Eraser keeps better fairness on C-MNIST; ConDebias has 2.08, Eraser 2.50 | Cite the table, not the text |
| Section V-D | Calls 75.14 the worst group accuracy; it is the average (worst is 71.52) | Same |
| Fig. 9 | Vanilla bias rises with α; the text says smaller α means more bias | Define your own bias ratio |

## Part 1. Reproduction inventory

The journal PDF fixes the equations, splits, backbones, patch epochs and metrics, but gives no optimizer, learning rate, batch size, tabular architecture or preprocessing. [arXiv v4](https://arxiv.org/html/2404.04814v4) showed none in the portion read, and [v1](https://arxiv.org/html/2404.04814v1/) specifies none either. Every default below is a project assumption unless a source is linked; record each in a config file.

### 1A. Method and formulas

| Explicitly specified in the PDF | Missing or ambiguous → recommended default |
| --- | --- |
| **Setting (III-A).** Black-box M returns class probabilities. Calibration set D\_S = {x, y, b}, much smaller than D\_L; no bias labels at test | **Whether b is an input feature in tabular data.** The text says b is not directly fed in → exclude race from X; run a race-included sensitivity arm |
| **Theorem 1, Eqs. 4–10.** softmax(log M(x) − log p(y∣b)), assuming p(x∣y,b) is unchanged and fair p(y∣b) = 1/k | **How p(y∣b) relates to the distilled quantity** is asserted, not proved → test it with the prior-subtraction control (Part 3) |
| **Eqs. 13–15.** Feature averaging and a linear head | Justification does not cover Random Forest or XGBoost → apply the output-space formula anyway and say the linearity argument no longer holds |
| **Eq. 16** as printed: 1/k multiplies only log M(x) | **Typo:** the bracket must enclose the sum, as in Eq. 15 and Algorithm 1 → use 1/k over all k terms |
| **Eq. 17.** 1/k \[log M(x) + sum over i ≠ y of the mean of log M(x′) over S(i, b)\] | **Empty cells, log 0, set size** → full cell means over all of D\_S; clip as in 2.2; stop with an error on an empty cell |
| **Algorithm 1, line 5.** One contrast set J(x) of k − 1 samples | **Conflicts with Eq. 17.** Sampling and resampling unstated → Eq. 17 is the primary reproduction; fixed single J(x) is an ablation. Under reverse KL, redrawing J every epoch targets Eq. 17 in expectation |
| **Eq. 18.** G = argmin E over D\_S of KL(G(x) ‖ p(y∣x^b)) | **Gradient and target handling** → targets computed once, detached; reverse KL exactly as printed |
| **Algorithm 1, lines 8–10.** Loop over D\_S updating G | Reads as one pass, while V-F says 100 epochs → 100 epochs |
| **Eq. 19.** softmax(log M(x) − log G(x)) | **Decision rule** → argmax; no temperature, no strength parameter |
| **Eq. 20.** Mean over y of the absolute accuracy gap between two bias groups; also average and worst group accuracy | **Multi-class form with more than two bias values** is undefined → primary: bias-aligned versus bias-conflicting gap per class, averaged; also report mean pairwise gap over bias values. Disclose which is closer to Table I(e) |
| **Eq. 21.** Subtract log G\_BG and log G\_Co-obj | **BG bias and Co-obj bias** are undefined → Eq. 20 over that attribute, marginalising the other; also report the [UrbanCars gaps](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_A_Whac-a-Mole_Dilemma_Shortcuts_Come_in_Multiples_Where_Mitigating_One_CVPR_2023_paper.pdf) |

### 1B. Models and training

| Explicitly specified in the PDF | Missing or ambiguous → recommended default |
| --- | --- |
| **Split.** 5/6 of training data trains M; 1/6 is calibration | **Test split, stratification, seed count** behind the ± values → images: official test split where one exists, D\_L/D\_S stratified on (y, b), 3 seeds |
| **Backbones.** M: ResNet-34; ViT-B/32, B/16, L/14, H/14 (Table IX); ResNet-101 (Table VIII). Patch: ResNet-18 | **Pretraining, input size, head** → torchvision ImageNet-1k V1 weights for M and G, 224 px, new k-way head |
| **Epochs.** Patch: 100. V-F: full retraining runs 100 epochs | **Deployed-model schedule** → images: SGD, lr 1e-3, momentum 0.9, weight decay 1e-4, batch 128, 20 epochs, checkpoint by validation accuracy. Never pick settings by closeness to test results |
| **Patch objective** only | **Patch optimizer** → Adam, lr 1e-4 (images) or 1e-3 (tabular), batch 128, weight decay 1e-4, final-epoch weights |
| No augmentation described | M training: centre crop 178, resize 224, horizontal flip, ImageNet normalisation (CelebA). All D\_S queries and evaluation: deterministic, M in eval mode |
| **Tabular models:** nothing | M: MLP 64–32, ReLU, dropout 0.2, Adam lr 1e-3, weight decay 1e-4, batch 256, early stop (patience 10) inside D\_L. G: MLP with one 32-unit layer |
| **Vanilla:** cross-entropy, no debiasing | **Class weights or resampling** → none for reproduction |
| **AdvDebias:** adversarial fairness regulariser, ref. \[6\] | **Adversary and weight** → gradient reversal into a 2-layer MLP predicting b from the penultimate layer; weight in {0.1, 0.5, 1} chosen on validation |
| **ConDebias:** contrastive removal of bias information, refs. \[5\], \[44\] | **Which loss** → the bias-contrastive loss of [Hong and Yang](https://papers.nips.cc/paper_files/paper/2021/file/de8aa43e5d5fa8536cf23e54244476fa-Paper.pdf) plus cross-entropy |
| **Unfair:** multi-task prediction of y and b | **Sharing and weights** → shared backbone, two heads, equal loss weights; expose only the y head |

### 1C. Datasets

| Explicitly specified in the PDF | Missing or ambiguous → recommended default |
| --- | --- |
| **COMPAS.** Recidivism; race is the bias | **Filter, rows, features, race groups** → two-year file with the [ProPublica filter as coded in AIF360](https://aif360.readthedocs.io/en/v0.2.3/_modules/aif360/datasets/compas_dataset.html): `days_b_screening_arrest` in \[−30, 30\], `is_recid` ≠ −1, `c_charge_degree` ≠ O, `score_text` ≠ N/A (6,172 rows). Primary: African-American versus Caucasian (3,175 + 2,103 = 5,278, [survey](https://arxiv.org/pdf/2110.00530)). Sensitivity: Caucasian versus all others. Features: age, sex, three juvenile counts, priors\_count, charge degree. Label: two\_year\_recid. Drop COMPAS scores, jail dates, is\_recid |
| **LSAC.** Race; called law school admission prediction; cites the bar passage study | **Target and binarisation** → the [20,798-row version](https://arxiv.org/pdf/2110.00530): target pass\_bar (8.07:1), White 17,491 versus non-White 3,307. Features: all other non-race columns; sensitivity arm without law-school grades. State that admission is read as bar passage |
| **CelebA.** About 200k images; gender bias; BigNose, Blonde, Attractive | Official train/validation/test partition; split official train 5/6 and 1/6 |
| **UTKFace.** About 20k; target gender, bias ethnicity, biased training set | **Construction** → White versus non-White; 90% bias-aligned training data; balanced four-cell test set held out first. The 0.9 matches the [v1](https://arxiv.org/html/2404.04814v1/) label UTKFace(0.9) and [Hong and Yang](https://papers.nips.cc/paper_files/paper/2021/file/de8aa43e5d5fa8536cf23e54244476fa-Paper.pdf). Which gender aligns with which group is a free choice |
| **C-MNIST.** Ten digits, background colour | **Correlation and palette** → 0.995 ([v1](https://arxiv.org/html/2404.04814v1/) label); fixed 10-colour map; uniform colours at test. With a 10k D\_S, a conflicting (digit, colour) cell expects 0.56 images, so about 57% are empty and Eq. 17 is undefined for them |
| **ImageNet-B.** Ten WordNet superclasses, ten corruption types, 95% / 5% | **Class lists, severity, counts** are missing → do not claim reproduction; leave out of scope |
| **UrbanCars.** Two biases, two patches | **D\_S composition** → official generator with [0.95 correlations and balanced validation and test](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_A_Whac-a-Mole_Dilemma_Shortcuts_Come_in_Multiples_Where_Mitigating_One_CVPR_2023_paper.pdf); D\_S from training data (see 2.4) |

### 1D. Comparisons and analyses (Tables I–IX, Figs. 8–10)

| Explicitly specified in the PDF | Missing or ambiguous → recommended default |
| --- | --- |
| **Tables I–III.** Four deployed-model types, before and after Eraser | These are the reproduction targets. Report reported, reproduced and gap |
| **Tables IV, V, VIII.** Equalodds, CalEqualodds, FAAP, Repro, CARE, DFR, DI, GAN-DB, Poisoner | **Their settings** are not given → reimplement only Equalodds; quote others as reported, not reproduced |
| **Table VI.** FLOPs and memory on BigNose | **Counting convention and hardware** → measure your own time, memory and FLOPs |
| **Table VII.** LFW as out-of-distribution calibration | **LFW attribute source and sample size** → optional |
| **Fig. 8.** Calibration/training ratio 1/1000 to 1/5 | Use ratios 0.001, 0.01, 0.04, 0.1, 0.2; report the smallest cell count at each |
| **Fig. 9.** α from 0.3 to 0.9, BigNose and Blonde | **Direction of α** contradicts the text → define α as the bias-aligned fraction |
| **Fig. 10.** Softmax versus sigmoid | **Two-class vector from a sigmoid** → \[1 − p, p\] |
| **Figs. 6–7.** Grad-CAM and t-SNE | Layer, perplexity, seeds unstated → qualitative only |

## Part 2. Mathematical and algorithmic audit

Eq. 17's target equals a clean group centroid plus 1/k of the sample's own within-cell residual. LFO-Eraser removes that residual.

Notation: s(x) = log of the clipped M(x), a k-vector. For each calibration cell (y, b), μ(y,b) is the mean of s and c\_b = (1/k) ∑\_y μ(y,b). For k = 2: z = s₁ − s₀, m(y,b) is its cell mean, τ\_b = (m(0,b) + m(1,b))/2, Δ\_b = m(1,b) − m(0,b), and π\_b(x) = P(y = 1 ∣ x, b). The symbol ≐ means equal up to a constant shared by all classes.

### 2.1 Diagnosis of Eq. 17 (self-evidence leakage)

Because the sum skips class y\_x, the target logits split exactly, even with sample means:

```latex
\frac{1}{k}\Big[s(x)+\sum_{i\ne y_x}\mu_{i,b_x}\Big]=c_{b_x}+\frac{1}{k}\,\varepsilon(x),\qquad \varepsilon(x)=s(x)-\mu_{y_x,b_x}
```

```latex
k=2:\quad \mathrm{logit}\,t(x)=\tau_b+\tfrac12\big(z(x)-m_{y,b}\big)
```

The reverse KL of Eq. 18 is minimised by the normalised geometric mean, G⋆(x) ∝ exp E\[log t ∣ x\]. A test-time patch therefore learns:

```latex
\log G^{\star}(x)\doteq\underbrace{\sum_b P(b\mid x)\,c_b}_{\text{group offset}}+\underbrace{\frac1k\Big[s(x)-\sum_{y,b}P(y,b\mid x)\,\mu_{y,b}\Big]}_{\text{self-evidence leak}}
```

With b known, Eq. 19 then decides as follows, first for any k and then for k = 2:

```latex
\hat y=\arg\max_j\Big\{s_j-c_{b,j}+\frac{1}{k-1}\Big[\sum_y \pi_y(x)\,\mu_{y,b,j}-c_{b,j}\Big]\Big\}
```

```latex
\hat y=1\iff z(x)-\tau_b+\big(\pi_b(x)-\tfrac12\big)\Delta_b>0
```

**Under-correction (k = 2).** Assume a population-optimal patch, known b, Δ\_b > 0 and M calibrated within group (π\_b = σ(z)). The threshold z⋆ is the only root of z − τ\_b + (σ(z) − ½)Δ\_b = 0. It lies strictly between 0 (no correction) and τ\_b (full correction). For small τ\_b, z⋆ ≈ τ\_b / (1 + Δ\_b/4).

| Simulated equal-variance Gaussians | Group-balanced accuracy, no correction | Eraser optimum | Centroid |
| --- | --- | --- | --- |
| Δ = 8, τ = −1 (z⋆ = −0.335) | 0.9087 | 0.9157 | 0.9214 |
| Δ = 2, τ = −1 (z⋆ = −0.675) | 0.7108 | 0.7542 | 0.7601 |

Limits of the claim:

- A patch that can only represent b learns c\_b exactly and has no leak. LFO may then tie Eraser empirically.
- For k > 2 the leak weight is 1/(k − 1), so expect smaller effects on ten-class tasks. The single-threshold result does not carry over.
- This is not train/test data leakage. Call it self-evidence leakage in the distillation target.

**Diagnostic.** Your quantity is ρ(y,b) = Corr(logit G(x), logit M(x) ∣ Y = y, B = b). On the distilled targets it equals 1 with slope exactly 1/2, which makes it a unit test. On held-out data, under the assumptions above, the within-cell slope of G⋆ is:

```latex
\beta_{y,b}=\tfrac12\Big(1-\Delta_b\,\mathbb{E}\big[\pi_b(1-\pi_b)\mid y,b\big]\Big)
```

Simulation matches this formula (0.346 and 0.182 for the two cells at Δ = 8, τ = −1). It reaches zero or below when Δ\_b E\[π(1 − π)\] ≥ 1. The primary test is therefore the slope κ of the observed residual on the predicted leak:

```latex
r(x)=\mathrm{logit}\,G(x)-\sum_b q(b\mid x)\,\tau_b,\qquad p(x)=\tfrac12\Big[z(x)-\sum_b q(b\mid x)\big(m_{0,b}+\hat\pi_b(x)\,\Delta_b\big)\Big]
```

```latex
\kappa=\frac{\sum (r-\bar r_{y,b})(p-\bar p_{y,b})}{\sum (p-\bar p_{y,b})^2}
```

- π̂\_b is M's output Platt-calibrated within group on D\_S. κ = 1 means G learned the full leak; κ = 0 means it learned only the group.
- For k > 2, use mean-centred log-probability vectors, p = (1/k)\[centred s − expected centred μ\], and pool over components.
- Evaluate on test data. Report κ and ρ per cell and pooled, with 1,000-resample bootstrap intervals.
- The evidence is κ(Eq. 17 patch) − κ(centroid-target patch) > 0, with the same architecture, seed and loss.

### 2.2 P1: centroid offset (replaces Eq. 17)

```latex
c_{b,j}=\frac1k\sum_{y}\frac{1}{n_{y,b}}\sum_{x\in S_{y,b}}\log\tilde p_j(x),\qquad \tilde p_j=\frac{p_j+\alpha}{1+k\alpha}
```

Your binary form, ½(μ(0,b) + μ(1,b)), is correct. Classes get equal weight whatever their counts.

| Source of probabilities | α |
| --- | --- |
| float64 outputs (log-softmax, scikit-learn LR or MLP) | 1e-12 |
| float32 outputs only, including XGBoost | 1e-7 |
| Random Forest with T trees | 0.5 / T |

Use one α per backbone across all methods, and report sensitivity over {1e-12, 1e-7, 1e-4, 1e-2}. Stop on an empty cell, flag cells under 30, and report SE(τ\_b) = ½ √(v(0,b)/n(0,b) + v(1,b)/n(1,b)), where v is the cell variance of z.

Relation to Theorem 1: with equal-variance Gaussian logits and M calibrated on the same distribution, τ\_b equals the log prior odds log\[p(1∣b)/p(0∣b)\]. Outside those assumptions they differ, which control C-d measures.

### 2.3 P2 and P3: group classifier and strength (replace Eqs. 18–19)

```latex
q_\phi=\arg\min_\phi\; -\mathbb{E}_{(x,b)\in D_S}\log q_\phi(b\mid x),\qquad \hat c(x)=\sum_b q_\phi(b\mid x)\,c_b
```

```latex
P_\lambda(y=j\mid x)=\mathrm{softmax}_j\big(\log\tilde p(x)-\lambda\,\hat c(x)\big),\qquad \lambda\ge 0
```

| Property to state | Detail |
| --- | --- |
| λ = 0 and λ = 1 | Vanilla model; theoretical correction |
| Population equivalence | A reverse-KL patch trained on targets softmax(c\_b) is optimal at softmax(ĉ(x)) with the true posterior. The switch to cross-entropy changes finite-sample behaviour, calibration and interpretability |
| Aggregation identity | The group mean of Eq. 17 target logits is exactly c\_b. "Eq. 17 targets plus group lookup" is LFO itself |
| Expected offset is a choice | It differs from the posterior average ∑\_b q(b∣x) softmax(s − λc\_b). The two agree when q is near 0 or 1; ablate the difference |
| Flip bound, two groups | LFO can disagree with the known-b rule only if abs(z − λτ\_b) ≤ λ (1 − q(b true∣x)) abs(τ₁ − τ₀) |

- Group classifier: ResNet-18 with G's initialisation and 100 epochs for images; G's MLP, plus logistic regression, for tabular data.
- Calibrate q by temperature scaling on inner folds of D\_S. If q is trained with class weights w\_b, divide them back out and renormalise.
- On tabular data without race in X, report q's AUC first. Near 0.5, ĉ is almost constant and LFO collapses to a pooled offset.
- Primary λ = 1. Tuned arm: grid 0 to 2 in steps of 0.25; maximise inner-fold worst group accuracy while average group accuracy stays within 1 point of λ = 1; break ties toward 1. Give Eraser the identical rule.

### 2.4 P4: joint multi-bias offset (replaces Eq. 21)

```latex
c_{(b_1,b_2)}=\frac1k\sum_y \mathbb{E}\big[\log\tilde p(X)\mid y,b_1,b_2\big],\qquad P_\lambda=\mathrm{softmax}\Big(\log\tilde p(x)-\lambda\sum_{b_1,b_2}q(b_1,b_2\mid x)\,c_{(b_1,b_2)}\Big)
```

- With B1 ⟂ B2 ∣ Y, p(y∣b1,b2) ∝ p(y∣b1) p(y∣b2) / p(y). Eq. 21 drops the divisor, so it also assumes a uniform p(y).
- That independence concerns the data. Additive centroids also require M's offsets to add: I = c(1,1) − c(1,0) − c(0,1) + c(0,0) = 0. Report I with a bootstrap interval.
- A fair additive baseline is c(b1) + c(b2) − c\_pool, with c\_pool the mean group centroid.
- Sparsity is the main risk. UrbanCars' doubly uncommon cell is 0.25% of each class, so about 2 images if D\_S holds 670 per class.

Shrink toward an additive fit, using n = the smallest class count in the joint cell:

```latex
\tilde c_{(b_1,b_2)}=\frac{n\,c^{\text{joint}}_{(b_1,b_2)}+\nu\,c^{\text{add}}_{(b_1,b_2)}}{n+\nu}
```

Here c\_add averages, over classes, a per-class least-squares fit of s on the two main effects. Choose ν from {0, 5, 20, 80, ∞} on inner folds. A balanced validation split used as D\_S is a second, declared departure.

### 2.5 P5: Equalized-Odds prediction and its limits

Assumptions:

1. Binary y, known b, λ = 1.
2. z ∣ (y, b) is Gaussian with mean m(y,b) and variance σ\_b²: equal across classes, free to differ across groups.
3. Δ\_b > 0.
4. τ\_b is the population value, and calibration and test share p(z ∣ y, b).
5. The objective is group-balanced accuracy, the unweighted mean of the four cell recalls.

Then τ\_b is the optimal rule on (z, b), and with d\_b = Δ\_b / σ\_b:

```latex
\mathrm{TPR}_b=\mathrm{TNR}_b=\Phi(d_b/2),\qquad \mathrm{EO}=\big|\Phi(d_1/2)-\Phi(d_0/2)\big|,\qquad \mathrm{Worst}=\Phi(\min_b d_b/2)
```

The gap is not irreducible. Take d₁ > d₀, a\_b = d\_b/2, and shift the better group's threshold by uσ₁:

```latex
\mathrm{EO}(u)=\tfrac12\Big[\,\big|\Phi(a_1-u)-\Phi(a_0)\big|+\big|\Phi(a_1+u)-\Phi(a_0)\big|\,\Big],\qquad \min_u \mathrm{EO}(u)=\tfrac12\Big[\Phi(d_1-d_0/2)-\Phi(d_0/2)\Big]
```

For d₀ = 1 and d₁ = 3, EO falls from 0.242 to 0.151 for 4.5 points of average group accuracy. Randomised Equalized-Odds post-processing can reach 0 for 12.1 points. These results are for the Gaussian model.

| Empirical check (fit on D\_S, score on test) | Proposed pass rule |
| --- | --- |
| Variance ratio σ(1,b) / σ(0,b) | 0.8 to 1.25 |
| Kolmogorov–Smirnov distance of z from the fitted normal, with Q–Q plots | under 0.05 per cell |
| Predicted versus observed recall at τ\_b | within 3 points per cell |
| Predicted versus observed EO of known-b LFO, with bootstrap interval | within 3 points |
| Within-group AUC versus Φ(d\_b / √2) | within 0.02 |
| Test group-balanced accuracy at τ\_b versus at the best threshold chosen on D\_S | loss under 1 point |

Log predictions before scoring test data. Clipped tree-ensemble logits will probably fail these checks; report that. The result is conditional on the model, not a distribution-free certificate, and it does not cover estimated b.

## Part 3. Controls, baselines and ablations

All methods share one frozen M per fold or seed, so every difference is paired. Equation labels P1–P5 are Part 2; E1–E5 are the base-paper equations listed in the last section.

### Methods and controls

| ID | Method | Decision rule | Needs test b | What it settles |
| --- | --- | --- | --- | --- |
| A0 | Vanilla M | argmax log p̃ | No | Reference |
| C-g | Pooled offset (added control) | s − c\_pool, where c\_pool is the mean of c\_b | No | How much gain is only class-imbalance correction |
| A1 | Eraser, faithful | E2, E3, E4 | No | Base paper |
| C-a | Known-b offset | s − c\_b | Yes | Ceiling for the group classifier |
| A3 | LFO-Eraser | P1, P2, P3 | No | Proposed method |
| C-c | Per-group Equalized-Odds thresholds (Hardt method; benchmarking in Cruz and [Hardt](https://proceedings.iclr.cc/paper_files/paper/2024/file/93b4d708976a1d9b1250c400e7fda811-Paper-Conference.pdf); fairlearn `ThresholdOptimizer`, fit on D\_S) | Randomised group thresholds | Yes | Standard post-processing ceiling |
| C-c′ | C-c fed argmax q | Same | No | Fair comparison with A3 |
| C-t | Per-group balanced-accuracy thresholds chosen on D\_S | z > t\_b | Yes | Whether the midpoint τ\_b is near optimal |
| C-d | Empirical prior subtraction | s − log p̂(y ∣ b) from D\_S counts | Yes | Literal Theorem 1 |
| C-d′ | Prior subtraction with q | s − ∑\_b q(b∣x) log p̂(y ∣ b) | No | Whether centroids beat counting labels |

- C-c, C-c′ and C-t apply to binary tasks. Fix the C-c objective (balanced accuracy) in advance.
- If C-g matches A3 on worst group accuracy within 1 point, do not claim group debiasing for that dataset.

### Deployed models for tabular data

| M | Search space (inner cross-validation on D\_L) | Note |
| --- | --- | --- |
| Logistic Regression | C in {0.01, 0.1, 1, 10} | Linear head, so Eqs. 13–15 hold on the inputs |
| Random Forest | 500 trees; depth {6, 12, none}; min leaf {1, 5, 20} | Exact 0 and 1 outputs; α = 0.5 / T |
| XGBoost | depth {3, 5, 7}; rate {0.03, 0.1}; subsample {0.8, 1}; early stopping | Output-space use only |
| MLP | hidden {64–32, 128–64}; weight decay {1e-4, 1e-3} | Primary reproduction model |

G and q stay neural (or logistic regression for q) whatever M is. Run AdvDebias, ConDebias and Unfair variants only with neural M, to match Tables I–II.

### Factorial ablation

| Row | Offset target | Test-time estimator | λ | Equations | Compare with, to isolate |
| --- | --- | --- | --- | --- | --- |
| A0 | none | none | 0 | none | reference |
| A1 | Eq. 17 | reverse-KL patch | 1 | E2, E3, E4 | A0: base method |
| A1-J | fixed single J(x) | reverse-KL patch | 1 | Algorithm 1 | A1: contrast-set sampling |
| A2 | centroid softmax(c\_b) | reverse-KL patch | 1 | P1, E3, E4 | A1: removal of self-evidence leakage |
| A3 | centroid | cross-entropy q, expected offset | 1 | P1, P2, P3 | A2: estimator switch |
| A3-M | centroid | q, posterior-averaged probabilities | 1 | P2 variant | A3: where to average |
| A1-λ | Eq. 17 | reverse-KL patch | tuned | E2, E3, P3 | A1: tuning given to the base method |
| A4 | centroid | q, expected offset | tuned | P1, P2, P3 | A3: λ; A1-λ: tuned head-to-head |
| C-a | centroid | true b | 1 | P1 | A3: group-estimation error |

The fourth factorial cell, Eq. 17 targets with a group lookup, is identical to the centroid lookup. Run it as a unit test, not as a result. Optional: A1 with forward KL, to measure sensitivity to divergence order.

### Multi-bias ablation (UrbanCars)

| Row | Offsets | Estimator | Equations |
| --- | --- | --- | --- |
| M1 | two Eq. 17 targets, subtracted additively | two patches | E5 |
| M2 | c(b1) + c(b2) − c\_pool | two classifiers | P1, additive |
| M3 | joint c(b1,b2), no shrinkage | one four-way classifier | P4 with ν = 0 |
| M4 | joint, shrunk | one four-way classifier | P4 |
| M5 | joint, shrunk, true (b1, b2) | none | P4 ceiling |

### Metrics and analyses

| Requirement | Report |
| --- | --- |
| Paper metrics | average group accuracy, worst group accuracy, Eq. 20; true-positive and false-positive gaps separately |
| Review 3 comparison and error analysis | accuracy, balanced accuracy, macro-F1, ROC and precision–recall curves with areas, confusion matrix per group |
| Failure cases | samples where q picks the wrong group and z lies between the two offsets |
| Sensitivity plots | λ, α, calibration size, ν |
| Calibration | expected calibration error of M per group and of q |
| Cost | measured training time, inference latency, peak memory, parameters, against A1 |

## Part 4. Leakage-free protocol and statistics

Test data is scored once per frozen configuration; everything learned comes from D\_L (the deployed model) or D\_S (everything post hoc).

### Tabular: 10-fold cross-validation stratified on (y, b)

1. Split into 10 outer folds on the four (y, b) strata with a saved seed.
2. For each fold, split the other nine into D\_L (5/6) and D\_S (1/6), stratified the same way. COMPAS gives about 3,958 / 792 / 528 rows (D\_L / D\_S / test); LSAC about 15,598 / 3,120 / 2,080.
3. Tune M by inner 5-fold cross-validation inside D\_L, then freeze it.
4. Cross-fit inside D\_S (5 folds) to choose q's settings, temperature, λ and ν. Refit on all D\_S.
5. Score every method on the outer test fold.

| Operation | Fitted on | Rule |
| --- | --- | --- |
| COMPAS row filters | nothing | Fixed rules, applied before splitting; report duplicate feature rows across folds |
| Imputation, one-hot encoding, scaling | D\_L for M; D\_S training folds for q and G | A black-box user does not get M's pipeline |
| Outlier handling | same scope | Cap at 1.5 IQR fences; never drop D\_S or test rows |
| Feature selection | inner folds of D\_L | Compare filter (mutual information), wrapper (recursive elimination) and embedded (L1) selection; show the effect table |
| Class imbalance | D\_L only | None in the reproduction; class weights as a sensitivity arm |
| M hyperparameters and early stopping | D\_L | Never D\_S or test |
| Centroids, patch G, classifier q, temperature | D\_S | No gradient or statistic from test |
| λ, ν, thresholds, priors, Gaussian moments | D\_S cross-fit | Selection code receives D\_S arrays only |
| Exploratory analysis | full data for description | Modelling decisions come from D\_L |

### Statistical tests

| Number of paired folds or seeds | Smallest exact two-sided Wilcoxon p |
| --- | --- |
| 3 | 0.25 |
| 5 | 0.0625 |
| 6 | 0.03125 |
| 10 | 0.00195 |

- k = 5 cannot reach p < 0.05. k = 10 is chosen so that a few primary tests can survive Holm correction.
- Pre-register four primary tests: A3 versus A1 (λ = 1) on worst group accuracy and EO, MLP M, COMPAS and LSAC. Everything else is secondary.
- Report per-fold values, mean ± standard deviation, paired differences, zeros and ties.
- Folds share training data, so these p-values are optimistic. Add the Nadeau–Bengio corrected t-test, variance factor 1/10 + 1/9.

### CelebA Blonde gate on 20 December

Use seeds 0, 1 and 2, each controlling the D\_L/D\_S draw, initialisation and loader order. Split official train (162,770) into D\_L ≈ 135,642 and D\_S ≈ 27,128, stratified on (Blond\_Hair, Male). Select checkpoints and run the gate on official validation. Keep official test untouched until configurations are frozen. Cache M's probabilities once; all post-hoc methods then run cheaply. Thresholds below are proposals to freeze before the first run.

| Gate | Pass condition |
| --- | --- |
| G0 integrity | All Part 5 tests pass on every seed |
| G1 reproduction | Vanilla within 3 points average, 8 worst, 4 EO of the paper's 82.39 / 46.13 / 22.06. Report the gap for Eraser against 91.54 / 85.64 / 6.24 |
| G2 leak present | κ(A1) − κ(A2) > 0 with the bootstrap interval above 0, in 3 of 3 seeds |
| G3 group classifier | Balanced accuracy for gender at least 95% |
| G4 method | A3 beats A1 on worst group accuracy and EO in 3 of 3 seeds, losing at most 1 point of average group accuracy |
| G5 prediction | Predicted and observed EO of C-a differ by at most 3 points |

| Outcome | Decision on 20 December |
| --- | --- |
| G0–G4 pass | Go with LFO-Eraser |
| G2 passes, G4 fails | Go as an audit: the leak exists but barely changes decisions |
| G2 fails | Reframe: the trained patch behaves like a group lookup; lead with the equivalence, controls and prediction |
| G1 fails after one pre-declared diagnostic round | Continue, labelled as a non-reproduction with gap analysis |
| G3 fails | Fix q before judging G4 |
| G5 fails | Drop the word certificate |

Three seeds cannot give a significant Wilcoxon result. This gate is an engineering decision, not a statistical claim.

### Extensions

| Dataset | Protocol |
| --- | --- |
| UTKFace | Parse age, gender and race from file names, logging any that fail. Binarise White versus non-White. Hold out a balanced four-cell test set first (20% of the smallest cell, per cell), then 10% validation. Build the 90%-aligned pool, split it 5/6 and 1/6, redraw over 3 seeds |
| UrbanCars | Official splits, ResNet-34, D\_S = 1/6 of training. Print all eight group counts per seed before any modelling. Secondary arm: half the balanced validation set as D\_S, half for selection |
| Distribution shift (Review 3) | Keep D\_S fixed and re-weight test group proportions; report how EO, average accuracy and q calibration move |

## Part 5. Six silent bugs and their unit tests

Each of these runs without an error and still yields plausible numbers.

| Silent bug | Symptom | Unit test |
| --- | --- | --- |
| 1. KL order reversed. In [PyTorch](https://docs.pytorch.org/docs/2.15/generated/torch.nn.KLDivLoss.html), `F.kl_div(log_G, t)` computes KL(t ‖ G), not Eq. 18. The default `mean` reduction also averages over classes. Correct: `F.kl_div(log_t, log_G, log_target=True, reduction="batchmean")`, or write the sum G (log G − log t) by hand | Patch learns the arithmetic instead of the geometric mean | t = \[0.9, 0.1\], G = \[0.5, 0.5\]: loss must be 0.5108; the reversed order gives 0.3681. Gradient reaches G's weights and t is detached |
| 2. log 0, float32 saturation, or logits passed as probabilities | NaN, or centroids dominated by a few −27 values | p = \[1, 0\] gives finite output; inputs lie in \[0, 1\] and sum to 1; float32 value 1 − 1e-9 is handled; Random Forest uses α = 0.5 / T |
| 3. Eq. 17 built wrongly: 1/k on the first term only (printed Eq. 16), own class or wrong b in the contrast set, M in training mode, augmented queries | Weak or erratic correction | For every D\_S cell, the mean centred target logit equals the centred c\_b within 1e-6. Per sample, target minus c\_b equals ε / k. Two queries of M give identical outputs |
| 4. Imputer, encoder, scaler or selector fitted before splitting | Optimistic and unrepeatable results | Add 1e6 to all test and D\_S rows, refit: D\_L-fitted parameters are unchanged. Index sets are disjoint |
| 5. Test y or b reaching inference or selection (λ, thresholds, checkpoint), or race left among q's inputs | Oracle-like performance from non-oracle methods | Shuffle test y and b: predictions of every non-oracle method stay bit-identical. The predict function takes no y or b. Assert race columns are absent in the race-excluded arm |
| 6. Eq. 20 computed wrongly: absolute value of the mean gap, pooled accuracy per group, or flipped b coding (CelebA stores −1 and 1) | EO too small, wrong worst group | Cell accuracies (y0b0, y0b1, y1b0, y1b1) = (0.9, 0.7, 0.6, 0.8) must give EO 0.20, average 0.75, worst 0.60. The wrong absolute-of-mean form gives 0 |

Two further checks: Eq. 19 subtracts log G, not G; and every method in a fold must load the same cached M outputs.

## Review slides, timeline and sources

Review 1 allows exactly two slides with typeset equations, so use these labels.

### Slide 1: existing model

| Label | Base-paper equation | Limitation to state |
| --- | --- | --- |
| E1 | Theorem 1, Eq. 4: softmax(log φ\_j − log p(y = j ∣ b)) | p(y ∣ b) is not observable |
| E2 | Eq. 17: distilled target | Equals c\_b + ε(x)/k: self-evidence leaks into the target |
| E3 | Eq. 18: reverse-KL patch | Learns the leak whenever it can predict within-cell variation |
| E4 | Eq. 19: subtraction in log space | No strength control |
| E5 | Eq. 21: additive two-bias subtraction | Assumes B1 ⟂ B2 ∣ Y, uniform p(y) and additive offsets |

### Slide 2: proposed model

| Label | Replaces | New parameter or assumption | Ablation rows |
| --- | --- | --- | --- |
| P1 centroid c\_b | E2 | α; no empty cell | A1 vs A2 |
| P2 expected offset from q | E3 | calibrated q (temperature) | A2 vs A3, A3-M, C-a |
| P3 softmax(log p̃ − λĉ) | E4 | λ ≥ 0, default 1 | A4, A1-λ |
| P4 joint centroids and classifier | E5 | shrinkage ν | M1–M5 |
| P5 Gaussian EO prediction | new | equal-variance Gaussian logits | C-a, C-t |

### Complexity

N is the size of D\_S, E the epochs, C a forward-pass cost, k the classes and ∣B∣ the number of groups.

| Step | Eraser | LFO-Eraser |
| --- | --- | --- |
| Targets or centroids | O(N (C\_M + k)) | O(N (C\_M + k)) |
| Training | O(E N C\_G) | O(E N C\_q) |
| Inference per sample | O(C\_M + C\_G + k) | O(C\_M + C\_q + ∣B∣ k) |
| Two biases, inference | O(C\_M + 2 C\_G + k) | O(C\_M + C\_q + ∣B1∣ ∣B2∣ k) |
| Extra stored offsets | none | O(∣B∣ k) |

For one bias with q the same size as G, expect no meaningful cost saving.

### Timeline to the gate

1. 6–8 December: data pipelines and the six unit tests.
2. 7–11 December: vanilla CelebA Blonde, 3 seeds. Time seed 0 first to confirm the schedule fits your compute.
3. 11–14 December: A1, A2, A3 and the post-hoc controls.
4. 15–17 December: κ diagnostic and Gaussian checks.
5. 18–19 December: buffer and gate table.
6. Dec 20, 2026: decision.

Course dates from the rubrics: Review 1 on Jan 6, 2027, Review 2 on Feb 17, 2027 (reproduction table, EDA, first LFO code, GitHub with seeds), Review 3 on Mar 17, 2027 (tuning, tests, ablation, errors, cost).

### Sources

Base paper and Review 1–3 rubrics: the attached PDFs. Derivations, simulations and table arithmetic were checked for this blueprint; no training has been run.

Pages opened:

- [Eraser arXiv v1](https://arxiv.org/html/2404.04814v1/) and [v4](https://arxiv.org/html/2404.04814v4) (v4 only in part)
- [Hong and Yang, bias-contrastive learning, NeurIPS 2021](https://papers.nips.cc/paper_files/paper/2021/file/de8aa43e5d5fa8536cf23e54244476fa-Paper.pdf)
- [Li et al., UrbanCars, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Li_A_Whac-a-Mole_Dilemma_Shortcuts_Come_in_Multiples_Where_Mitigating_One_CVPR_2023_paper.pdf)
- [Le Quy et al., fairness dataset survey](https://arxiv.org/pdf/2110.00530) (in part)
- [PyTorch KLDivLoss documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.KLDivLoss.html)

Seen as search excerpts; read before citing:

- [AIF360 COMPAS preprocessing](https://aif360.readthedocs.io/en/v0.2.3/_modules/aif360/datasets/compas_dataset.html)
- [FRAPPÉ post-processing](https://arxiv.org/pdf/2312.02592)
- [Awasthi et al., imperfect group information, AISTATS 2020](https://proceedings.mlr.press/v108/awasthi20a.html)
- [Cruz and Hardt, Unprocessing, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/93b4d708976a1d9b1250c400e7fda811-Paper-Conference.pdf)
