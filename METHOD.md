# Family-aware learning and robust threshold selection

The training unit is a source family. The inference unit is a single passage. This distinction permits paired training without requiring a reference passage at prediction time.

## What the objective controls

**Within a family.** In [robust.py](robust.py), let $d_j$ be the soft margin violation for rewrite $j$. For temperature $\tau=0.18$, the smooth maximum and its derivative are

$$
D_\tau=\tau\log\left(\frac{1}{5}\sum_{j=1}^5 e^{d_j/\tau}\right),\qquad
\frac{\partial D_\tau}{\partial d_j}=\frac{e^{d_j/\tau}}{\sum_i e^{d_i/\tau}}.
$$

The derivative increases with the violation. A rewrite scored too close to its human source therefore receives a larger share of the pairwise gradient. The bounds $\max_j d_j-\tau\log 5\le D_\tau\le\max_j d_j$ follow by bounding the exponential sum between its largest term and five times that term.

**Across development conditions.** For a candidate $c$ and threshold $u$, let $M_{kr}$ denote hard macro-F1 in block $k$ at generated-to-human ratio $r$. The [selection script](select_model.py) maximizes

$$
J(c,u)=0.7\,\overline M+0.3\min_{k,r}M_{kr}-0.1(u-0.5)^2.
$$

Equivalently, the rule subtracts 30% of the gap between mean and worst-case performance from the mean, then applies a small threshold penalty. The eight conditions reuse the same four folds with two weightings. They are dependent diagnostics. The weights are learned on these development scores, so the selected development objective is optimistic as an estimate of generalization.

**What the ablation supports.** [ablate.py](ablate.py) refits the tail ensemble after dropping score groups and evaluates at a fixed 0.50 threshold. Removing structural scores reduced macro-F1 in all four languages, by 0.00327 to 0.00847. Removing the two custom pair scores left the recorded macro-F1 unchanged. The comparison applies to this refitted tail ensemble. It cannot attribute the full selected system's improvement to the pairwise term.

[Back to results and reproduction](README.md)

## Data and evaluation design

The only development data are the 20,000 official Task 2 training pairs. Grouping by exact human passage gives 4,000 families, each with one human passage and five generated variants. Each language has 1,000 families. All six members remain in one fold. Within each language, split.py starts with consecutive blocks of 200 families. An owner index links families that share at least five sampled normalized 40-character fragments at stride five. Connected families follow the representative's block. This heuristic does not guarantee disjoint authors, works or generators.

Four blocks (3,243 families) supply out-of-fold development scores. The fifth (757 families) provides an internal diagnostic. The router was revised after checking language routing errors, including on reserved language metadata. Reserved authorship labels were excluded from weight and threshold selection. The final models were refit on all training families. Test inputs were used for prediction and file integrity checks only.

## Fifteen component scores per language

1. Raw and normalized character 1-4 grams each supply three scores from a linear hinge classifier, signed human-generation difference ranking and document-frequency log odds. The normalized view retains letters and whitespace after lowercasing and NFC normalization.
2. Logistic regression, Extra Trees and histogram gradient boosting use 218 raw and normalized style measurements. The paired feature statistics in evidence/feature_evidence.csv are computed on development families.
3. Character 2-5 grams with boundary markers supply three logistic variants. For human logit h, generated logits g_j and softplus L(x) = log(1 + exp(x)), the point loss is L(h) + mean_j L(-g_j). The second variant adds the mean of d_j = L(1 + h - g_j). The third adds 0.18 log(mean_j exp(d_j / 0.18)), emphasizing difficult pairs. The summed objective adds 0.006 times the squared coefficient norm. robust.py uses analytical gradients and L-BFGS-B.
4. Three hinge models use character shapes, text stripped of nonspacing marks, and nine-character openings and endings of punctuation-delimited segments. All hashed views use 262,144 bins.

## Ensemble and selection

For each component probability, clip its logit to [-5,5]. Let s be the weighted sum plus intercept b. SLSQP constrains weights to be nonnegative and sum to one, with b in [-1,1]. For the smooth objective, use sigmoid(2s). Denote the soft true-positive and false-positive rates by t and f. For a generated-to-human ratio r, the soft macro-F1 is

$$F_r = \frac{rt}{r(1+t)+f}+\frac{1-f}{2-f+r(1-t)}.$$

Each block risk R combines the family-averaged point loss on ensemble logits with (1 - F_1) + 0.3(1 - F_5). The tail variant also adds 0.15 times the average over families of L(-min_j s_j) for generated members. The mean blend minimizes mean block risk. The tail blend minimizes

$$0.5\,\mathrm{mean}_k R_k + 0.025\log\sum_k \exp(R_k/0.05).$$

Both add 0.024 times the squared weight norm and 0.009 times the squared intercept. At inference, learned blends return sigmoid(s). Five candidates are the arithmetic mean of the component probabilities, the two learned blends, the average of the learned blends, and the average of all three primary alternatives.

For every candidate and threshold from 0.35 through 0.66 by 0.01, compute hard macro-F1 for each of four development blocks at both ratios. Maximize 0.7 times the average plus 0.3 times the minimum of these eight scores, less 0.1 times the squared threshold offset from 0.5. This uses no estimate of test prevalence.

| Language | Frozen candidate | Threshold |
|---|---|---:|
| Ancient Greek | Arithmetic mean | 0.51 |
| Old Arabic (Arabic in code) | Tail blend | 0.40 |
| Classical Chinese | Tail blend | 0.50 |
| Latin | Average of mean and tail blends | 0.50 |

## Inference and evidence

The training-derived router votes by letter within one passage. If no known letter votes, detect returns 0. Otherwise a score at or above the chosen threshold gives 1 (generated), and lower scores give 0 (human). Only fitted parameters are cached. The evaluation wrapper copies IDs separately. No paired text, external service, test-wide statistic or test-time update enters a prediction.

On 4,542 internal holdout passages, the selected system had 11 false positives and 13 false negatives, with pooled macro-F1 of 0.99050 compared with 0.97267 for the raw hinge baseline. These are internal results only. In the fixed-threshold tail ablation, removing structural scores lowered performance in all four languages. Removing the custom pair variants produced no measurable drop at reported precision. The experiments do not establish the effect of every component in isolation or guarantee robustness to new generators.
