# Methods: what the code does, step by step

Each bullet names the file and function that implements it, so every statement can be checked
against the code. Formulas use the code's own definitions. Numbers are the current runs
(Korean corpus 9,396 tokens; Buckeye 10,370 tokens).

## 0. Notation

- Categories: Korean labial stops **plain** (Seoul label `p0`), **fortis** (`pp`), **aspirated** (`ph`); English **/b/**, **/p/**.
  `config.py: PRESETS["korean"]["STOPS"]`, `PRESETS["buckeye"]["STOPS"]`.
- Layers $\ell = 0,\dots,12$ of a HuBERT-base model: $\ell = 0$ is the input to the first transformer layer, i.e. the CNN features after the feature projection plus the convolutional position embedding, layer-normalised; $\ell = 1..12$ are the transformer layers' outputs.
  `encoder.py: HubertEncoder.encode` (`output_hidden_states=True`; checked against `transformers.models.hubert.modeling_hubert.HubertEncoder.forward`).
- Cues: $c \in \{\text{VOT}, f_0, \text{closure}\}$, z-scored as $z_c$ (section 5).
- Pairs (reference, modelled); a pairwise model gives $P(\text{modelled} \mid \text{reference or modelled})$. The modelled category is the second one alphabetically, as in the paper's R code:
  - `for_pla` = (fortis, plain) → $P(\text{plain})$
  - `for_asp` = (aspirated, fortis) → $P(\text{fortis})$
  - `pla_asp` = (aspirated, plain) → $P(\text{plain})$
  - `voicing` = (b, p) → $P(\text{p})$
  `config.py: PAIRS`; `human_weights.py: TASKS` (identical).

## 1. Models and audio

- Korean model `team-lucid/hubert-base-korean`: used for L1 and for every L2 analysis. English model `facebook/hubert-base-ls960`: only in the `timit` preset (not part of this project).
  `config.py: PRESETS[...]["MODEL_NAME"]`.
- Audio is read with soundfile and mixed to mono, $x = \frac{1}{C}\sum_{ch} x_{ch}$. It is resampled to 16 kHz with `scipy.signal.resample_poly` (up/down factors $16000/g$ and $f_s/g$, $g = \gcd(f_s, 16000)$).
  `encoder.py: load_audio`.
- Waveform normalisation comes from the checkpoint's `preprocessor_config.json`. For the Korean model `do_normalize = false`, so the raw waveform is used.
  `encoder.py: _load_feature_extractor`.
- Each audio stretch (stimulus file, corpus utterance, or Buckeye speech chunk) is encoded on its own: batch of 1, no padding. Output: hidden states $H \in \mathbb{R}^{13 \times T \times 768}$.
  `encoder.py: HubertEncoder.encode`.
- Frame timing: the CNN has kernels (10, 3, 3, 3, 3, 2, 2) and strides (5, 2, 2, 2, 2, 2, 2) in samples. That gives a stride of 320 samples (20 ms) and a receptive field of 400 samples (25 ms).
  - Frame $k$ has centre $t_k = (320k + 200)/16000$ s, relative to the start of the encoded audio.
  - `encoder.py: CONV_STRIDE, CONV_RECEPTIVE_FIELD, frame_centers`.

## 2. The analysis unit and pooling

- Unit of a token = $[\,t_\text{start},\ t_\text{release end} + 0.040\,)$ s: the stop (closure + release; one label in Seoul and Buckeye) plus exactly 40 ms of the following vowel. Stimuli use the same window (section 5).
  `config.py: VOWEL_WINDOW_S = 0.040`; `corpus.py` (`end_s = release_end + VOWEL_WINDOW_S`); `stimuli.py: load_stimulus_table` (`window_end`).
- Frames in the unit: $K = \{k : t_\text{start} \le t_k < t_\text{end}\}$. If $K = \emptyset$, the single frame whose centre is nearest the unit's midpoint is used instead; this never happened for the corpus tokens (0.0%).
  `pooling.py: pool_segment, segment_frames`.
- Pooled vector (classifiers, cue weights): $v_\ell = \frac{1}{|K|}\sum_{k\in K} H_{\ell,k}$.
  `pooling.py: pool_segment`.
- Frame sequence (ABX): $(H_{\ell,k})_{k \in K}$, kept in time order and stored as float16. Median 6 frames per token.
  `pooling.py: segment_frames`; `frame_dataset.py: build_frame_dataset`.

## 3. Corpus tokens

### 3a. Seoul corpus (L1 classifiers, Korean ABX)
- Annotation is read from `phonemes.csv`; times are recording-relative. Two CSV layouts are accepted.
  `corpus.py: read_seoul_annotations`.
- Word position:
  - rich layout: the CSV's `word_position`;
  - reduced layout: the TextGrid tier `pWord.prono.`; a phone is `beg`/`single` if its start (rounded to 0.1 ms) equals a word start.
  `corpus.py: _WordBoundaries`.
- A token is kept if all of these hold (`corpus.py: find_seoul_tokens`):
  - the phone is `p0`, `pp` or `ph`;
  - the next annotated phone is a vowel or glide-vowel from `config.VOWELS` (17 labels);
  - that vowel lasts at least 40 ms (`REQUIRE_FULL_VOWEL_WINDOW`);
  - the stop is phrasal-word-initial (`word_position ∈ {beg, single}`; `WORD_INITIAL_ONLY = True`). The reason: the f0 contrast lives word-initially, and medial plain stops are voiced.
- Audio: the utterance is cut from the recording, $[\text{utterance\_start}, \text{utterance\_end}]$, and encoded whole. Token times are made utterance-relative, $t - \text{utterance\_start}$.
- Speaker = `s\d+` prefix of the recording id.
- Result: 9,396 tokens, 40 speakers (plain 7,532, aspirated 1,169, fortis 695).
  - Rejections: no following vowel 3,587; vowel < 40 ms 6,041; not word-initial 8,530.
  - The corpus is not filtered, equalised or reweighted (CLAUDE.md, settled).

### 3b. Buckeye corpus (L2 dose training/test, L2 ABX)
- Files: `<speaker>/<rec>/<rec>.{wav,phones,words}`. In each xlabel line `end colour label`, a segment starts at the previous end.
  `corpus.py: _read_xlabel`.
- Labels: `+1` is stripped and the text after `;` dropped; `*` in the raw label = transcriber flag.
  `corpus.py: _buckeye_label`.
- Non-speech labels are dropped: empty, `{…}`, `<…>`, all-upper-case (SIL, IVER, …) and EXCLUDE.
  `corpus.py: _buckeye_nonspeech`.
- A token is kept if all of these hold (`corpus.py: find_buckeye_tokens`):
  - label `b` or `p`, not flagged;
  - next phone an unflagged vowel (15 oral + 15 nasalised labels, `config.py: PRESETS["buckeye"]["VOWELS"]`), lasting at least 40 ms;
  - word-initial: the stop starts within 3 ms of a word start, AND that word's citation form starts with the same stop. This drops e.g. "'bout" for *about*.
  - the unit ends inside the audio (labels run past the wav end in 11 recordings: 4 tokens dropped).
- Chunking (each recording is about 10 min long, so it is cut into chunks; `corpus.py: _buckeye_chunks`):
  - speech runs are cut at non-speech stretches of at least 0.25 s;
  - runs longer than 20 s are split recursively at the inner pause nearest the middle, or else at the word start nearest the middle;
  - each chunk is encoded with 0.10 s padding on both sides (clipped to the file).
  - Token times are chunk-relative.
- Split: TEST = 8 held-out speakers (s01, s02, s03, s10, s12, s18, s22, s29; drawn once with numpy seed 0); TRAIN = the other 32.
  `config.py: TEST_SPEAKERS`; `corpus.py: find_tokens`.
- Result: 10,370 tokens (b 7,864, p 2,506).
  - TRAIN 7,942 tokens (b 6,109, p 1,833), 32 speakers; TEST 2,428 tokens, 8 speakers.
  - /b/ is dominated by function words ("but", "be" ≈ 45%); accepted, not filtered.

### 3c. Caching
- Encodings are cached under `cache/` with a hash of everything that changes which tokens are extracted or how they are pooled: corpus, model, stops, vowels, closure rule, word-initial switch, vowel window, Buckeye test speakers.
  `config.py: extraction_signature`; `dataset.py: build_dataset`; `frame_dataset.py`.

## 4. Stage 1: per-layer category classifiers (L1)

- Input: pooled vectors $v_\ell \in \mathbb{R}^{768}$ of all 9,396 Seoul tokens; labels in 3 classes.
  `run_pipeline.py`; `classify.py: train_layer_classifiers`.
- Model per layer (`classify.py: make_classifier`):
  - `StandardScaler` (fitted on the training data), then multinomial logistic regression (lbfgs, L2 penalty):
    $P(k \mid v) = \dfrac{\exp(\beta_k^\top \tilde v + \alpha_k)}{\sum_j \exp(\beta_j^\top \tilde v + \alpha_j)}$, where $\tilde v$ is the standardised vector.
  - Class weights `balanced`: $w_k = n/(K\,n_k)$, so plain ≫ fortis does not dominate the loss.
  - Regularisation $C \in \{10^{-3}, 10^{-2}, 10^{-1}, 1\}$, chosen by speaker-grouped 5-fold CV (`GroupKFold`, no speaker in both training and validation) on log-loss.
  - The model is then refitted on all tokens with the best $C$ (`LogisticRegressionCV`, `refit=True`, `max_iter=2000`).
- Stimulus decisions: $p_{ik}^{(\ell)} = P(k \mid v_\ell(\text{stimulus } i))$ for each of the 147 stimuli.
  `classify.py: predict_proba_by_layer`; written to `stimulus_decisions_by_layer.csv`.

### 4a. Accuracy gate ("is the layer interpretable?")
- Nested, speaker-held-out CV of the same procedure (`classify.py: evaluate_layers_cv`; `sanity_check.py`):
  - outer `GroupKFold(5)` over speakers;
  - in each outer fold the full `make_classifier` (inner CV for $C$) is fitted on the training speakers and predicts the held-out ones;
  - predictions are pooled over folds.
- Balanced accuracy $= \frac{1}{K}\sum_k \text{recall}_k$. The layer is interpretable if balanced accuracy $\ge 1/K + 0.20$, i.e. 0.533 for 3 classes and 0.70 for 2. This is a convention, not a test.
  `layer_quality.py: layer_quality`.
- Current Korean values: 0.84–0.90, so every layer passes.
- Reference lines, not gates:
  - vowel-only baseline: balanced accuracy of a one-hot logistic regression on the following vowel alone, with the same speaker CV (`classify.py: vowel_only_baseline`);
  - context probe: the phone after the vowel (top 10 labels) decoded from $v_\ell$ (`StandardScaler` + logistic regression with $C = 0.1$, `GroupKFold(5)`). It shows how much context outside the window leaks in (`sanity_check.py: context_probe`).

## 5. Stimuli and cue z-scores

- 147 stimuli per language = 7 VOT × 7 $f_0$ × 3 closure values:
  - Korean /pu/: VOT 0–84 ms (step 14), $f_0$ 215–334 Hz, closure 25/75/125 ms;
  - English /pa/: VOT −20–40 ms (step 10), $f_0$ 141–225 Hz, closure 40/80/120 ms.
  `stim_kor/metadata.csv`, `stim_eng/metadata.csv`.
- Window: `unit_start` (closure onset) to `unit_end` (voicing onset) + 40 ms. The whole file is encoded, then pooled as in section 2. Cue values are known by construction.
  `stimuli.py: load_stimulus_table, encode_stimuli`.
- Z-scores over the full set of 147 stimuli (before any pairwise subsetting), sample SD:
  $z_c = (x_c - \bar x_c)/s_c$, with $s_c = \sqrt{\frac{1}{n-1}\sum (x_c - \bar x_c)^2}$.
  - A cue whose range is 0 gets NaN and is left out of the GLMs.
  `stimuli.py: add_standardized_cues`.

## 6. Stage 2: cue weights (paper's individual-level analysis)

- One fit per layer and pair: each layer plays the role of one listener.
  `cue_weights.py: weights_by_layer, pairwise_glm`.
- Response for pair (A = reference, B = modelled) at stimulus $i$:
  - pair mass $m_i = p_{iA} + p_{iB}$;
  - response $y_i = \mathrm{clip}(p_{iB}/m_i,\ 10^{-6},\ 1 - 10^{-6})$;
  - stimuli with $m_i \le 10^{-6}$ are dropped.
- Model: $\operatorname{logit} q_i = \beta_0 + \beta_\text{VOT} z_{\text{VOT},i} + \beta_{f_0} z_{f_0,i} + \beta_\text{cl} z_{\text{cl},i}$. Main effects only, as in the paper.
- Fit: binomial GLM with fractional response and variance weights $m_i$ (statsmodels). It maximises $\sum_i m_i\,[\,y_i \log q_i + (1 - y_i)\log(1 - q_i)\,]$.
- Why this objective: the R analysis drops the trials answered with the third category, then fits a GLM. In expectation a fraction $m_i$ of stimulus $i$'s trials survive, and a share $p_{iB}/m_i$ of those are B. The weighted fractional log-likelihood above is the exact expected analogue.
- Reported per fit:
  - signed $\beta_c$ (the cue weights);
  - shares $\text{share}_c = |\beta_c| / \sum_{c'} |\beta_{c'}|$ over the estimated cues;
  - deviance explained $1 - D/D_0$;
  - convergence flag.
  - No standard errors: the responses are fractional, not trials.
- Group analysis, written alongside (`cue_weights.py: multinomial_glm`):
  - one multinomial logit over the 3 classes, reference = aspirated (first alphabetically, R's default);
  - $\eta_{ik} = \beta_{k0} + \sum_c \beta_{kc} z_{ci}$ for $k \in$ {fortis, plain}, $\eta_{i,\text{asp}} = 0$;
  - minimises the cross-entropy $-\sum_i \sum_k p_{ik}\log \operatorname{softmax}(\eta_i)_k$ with L-BFGS-B, after clipping $p_{ik} \ge 10^{-6}$ and renormalising;
  - deviance explained $= 1 - (L - H)/(L_0 - H)$, where $H = -\sum p \log p$ and $L_0$ uses the class marginals $\bar p_k$.

## 7. Human listeners

- Data: `perception_data.txt`, trial-level (`sub file vot f0 closure choice`).
  - `pu_*` = Korean task, choices `len`/`for`/`asp` → plain/fortis/aspirated; 24 listeners.
  - `pa_*` = English task, choice 0/1 → b/p; 23 listeners. That 1 means /p/ is ASSUMED: $P(1)$ rises with VOT and $f_0$.
  `human_weights.py: load_perception, TASKS`.
- Per listener and pair: keep the trials answered with either category of the pair, then fit a binomial GLM of $1[\text{choice} = \text{modelled}]$ on $z_\text{VOT}, z_{f_0}, z_\text{cl}$. The z-scores are taken over the task's unique stimuli, with the same definition as section 5.
  `human_weights.py: standardize, _fit`.
- Excluded from group summaries: fewer than 10 trials, one-sided answers, non-convergence, or any $|\beta| > 15$ (quasi-separation).
  `human_weights.py: usable_listeners`.
- Plotted as mean ± SD of the signed β (or |β|, or shares) over usable listeners. For |β| and shares, the transformation is applied per listener before averaging.
  `plot_cue_weights.py: _draw_human`.

## 8. L2 experience sweep ("dose"; Korean model on English)

- English tokens: the Buckeye TRAIN/TEST pooled vectors from the Korean model.
  `encode_english_tokens.py`.
- Per condition and layer: `StandardScaler` + logistic regression with fixed $C = 0.01$, L2, class weights balanced, `max_iter=3000`. Every condition uses the same $C$, so conditions differ only in data. There is no CV here.
  `run_l2_dose.py: fit_layers`.
- Conditions (`run_l2_dose.py: build_conditions, sample_tokens`):
  - **0 tokens** (anchor): trained on the Korean tokens, mapped plain → b and aspirated → p, fortis left out (8,701 tokens; `config.L2_VOICING_MAP`).
  - **N English tokens**, N ∈ {25, 100, 400, 1600}: 10 random draws each.
    - Draws are without replacement, from all 32 TRAIN speakers pooled.
    - Per class $n_k = \max(\operatorname{round}(N\,\pi_k),\ \min(2, \lfloor N/2 \rfloor))$, where $\pi_k$ is the class's share of the TRAIN tokens. The count is then trimmed or topped up to exactly N.
    - RNG seed = (0, condition id, draw).
  - **all**: the 7,942 TRAIN tokens, 1 fit.
- Outputs per fit:
  - $P_i(\text{p})$ on the 147 English stimuli;
  - English held-out balanced accuracy on the 8 TEST speakers.
- Cue weights: section 6 with $p_b = 1 - P(\text{p})$, so $m_i = 1$ (unweighted).
  `run_l2_dose.py: main`.
- Gate: a layer at a dose is drawn only if its mean held-out balanced accuracy over draws is at least 0.70. The 0-token anchor reaches at most 0.69, so it is hatched everywhere.
  `plot_dose.py`.
- Summaries:
  - lines = mean over draws of the per-draw (transformed) β; bands = ±1 SD over draws;
  - decision maps = $P(\text{p})$ averaged over draws and over closure.
  `plot_dose.py: aggregate, fig_maps`.

## 9. ABX category discrimination (no classifier)

- Tokens: every token of the categories in the pairs. Korean: all 9,396, all 3 classes. Buckeye: all 10,370 (TRAIN + TEST, all 40 speakers).
  `run_abx.py: main, analyse`.
- Frame normalisation per layer, over all frames $u$ of all those tokens (`abx.py: standardise_unit`):
  - $\tilde u_d = (u_d - \mu_d)/\sigma_d$, with population SD; $\sigma_d < 10^{-8} \Rightarrow 1$;
  - then $\hat u = \tilde u / \|\tilde u\|_2$.
  - Why: HuBERT vectors share a large common offset that would make every angle ≈ 0.
- Frame distance: $\delta(\hat u, \hat w) = \arccos(\hat u^\top \hat w)/\pi \in [0, 1]$, with the cosine clipped to $[-1, 1]$.
  `abx.py: _dtw_block`.
- Token distance (DTW), for token frames $a_{1..n}$ and $b_{1..m}$:
  - $C(0, 0) = 0$; $C(i, 0) = C(0, j) = \infty$;
  - $C(i, j) = \delta(a_i, b_j) + \min\{C(i-1, j),\ C(i-1, j-1),\ C(i, j-1)\}$;
  - the path length $L(i, j)$ follows the chosen predecessor, plus 1;
  - $D(a, b) = C(n, m)/L(n, m)$: the path that minimises the TOTAL cost, divided by its number of cells.
  - Symmetric. Duration differences are partly absorbed by the alignment.
  `abx.py: _dtw_block, dtw_distance_matrix`.
- ABX score of one X token (`abx.py: _x_scores`):
  - $s(x) = \frac{1}{|A_x|\,|B|}\sum_{a \in A_x}\sum_{b \in B}\big[\,1(D(a,x) < D(b,x)) + \tfrac12\,1(D(a,x) = D(b,x))\,\big]$;
  - $A$ = tokens of X's category from speaker $s$; $B$ = tokens of the other category from $s$; $A_x = A \setminus \{x\}$.
- Conditions (`abx.py: abx_cells`):
  - **within-speaker**: X ∈ A (same speaker); needs $|A| \ge 2$, $|B| \ge 1$;
  - **across-speaker**: X from every speaker $t \ne s$; needs $|A|, |B| \ge 1$;
  - **any vowel**: no vowel matching;
  - **same vowel**: A, B and X all followed by the same vowel $v$.
- Averaging (ZeroSpeech / Libri-light order, unweighted by token counts; `abx.py: speaker_scores, _direction_scores, summarise_cells`):
  - cell $(\text{dir}, s, t, v)$ = mean of $s(x)$ over its X tokens;
  - → mean over X-speakers $t$ → mean over vowels $v$ → mean over speakers $s$;
  - → mean of the two directions (X = category 1, X = category 2).
- Uncertainty (two-way speaker bootstrap, 1,000 draws, seed 0; `abx.py: summarise_cells`):
  - speakers are drawn with replacement; draw counts $w_s$;
  - the mean over $t$ is weighted by $w_t$, the mean over $s$ by $w_s$, and vowels stay unweighted;
  - the same draws are used for every layer, pair and condition;
  - band = 2.5–97.5 percentiles.
  - Flag "sparse" (hollow marker) if fewer than 5 speakers contribute in either direction.
- Graded measure (`abx.py: distance_gap`):
  - pairs (ordered, $i \ne j$) restricted to the condition (same / different speaker) and the matching (same vowel);
  - within-category mean $\bar d_W = \tfrac12(\bar d_{11} + \bar d_{22})$; between-category mean $\bar d_B$;
  - $\text{sd}_W = \sqrt{\tfrac12(\text{var}_{11} + \text{var}_{22})}$ (sample variances);
  - gap $= (\bar d_B - \bar d_W)/\text{sd}_W$; 0 = no separation.

## 10. Human-likeness of each layer

- Per layer (Korean: per pair; L2: per dose).
  `human_similarity.py`.
- **Response correlation** over the stimuli $j$:
  - human response $h_j = \dfrac{\sum_s n^{\text{mod}}_{sj}}{\sum_s n^{\text{pair}}_{sj}}$, i.e. all listeners' trials pooled. $n^{\text{pair}}$ counts trials answered with either category of the pair; for /b/–/p/ that is all trials.
  - model response $m_j = p_{j,\text{mod}}/(p_{j,\text{mod}} + p_{j,\text{ref}})$. For the dose, $P(\text{p})$ averaged over draws.
  - weighted Pearson $r = \dfrac{\sum_j w_j (h_j - \bar h_w)(m_j - \bar m_w)}{\sqrt{\sum_j w_j (h_j - \bar h_w)^2\,\sum_j w_j (m_j - \bar m_w)^2}}$, with $w_j = \sum_s n^{\text{pair}}_{sj}$. Stimuli with $w_j = 0$ are dropped (146 of 147 for plain–aspirated).
  `human_similarity.py: Humans.response, weighted_r`.
- **Cue-weight profile**: $\cos(\beta^{\text{layer}}, \bar\beta^{\text{human}})$ over the 3 cues.
  - $\beta^{\text{layer}}$ = section 6 (dose: mean over draws);
  - $\bar\beta^{\text{human}}$ = mean β over usable listeners, per cue over the listeners whose β is finite.
  - 1 = same cues in the same proportions and directions; the overall size is ignored.
  `human_similarity.py: Humans.mean_beta, cosine`.
- Band: listener bootstrap, 1,000 draws. Listener counts $w_s$ reweight the pooled counts and the β mean; the model side is held fixed; band = 2.5–97.5 percentiles.
  `human_similarity.py: similarity`.
- Listener ceiling (1,000 random splits into ⌊S/2⌋ and the rest; `human_similarity.py: ceilings`):
  - r: $\bar r_\text{half}$ (weights = combined counts), Spearman–Brown $\rho = 2\bar r_\text{half}/(1 + \bar r_\text{half})$, ceiling $= \sqrt{\rho}$. This is the r a model identical to the true listener mean would reach against the observed mean.
  - cosine: the mean split-half cosine, a conservative reference with no full-group correction.
- Gate: the same as the cue-weight plots (section 4a for Korean, section 8 for the dose). Layers below it are hatched and drawn as a faint dashed line.
  `plot_human_similarity.py`.

## 11. Where each output comes from

| output | script | job |
|---|---|---|
| `results_korean/cue_weights_by_layer*.csv/png`, `sanity/` | `run_pipeline.py`, `sanity_check.py`, `plot_cue_weights.py` | `sbatch slurm/run_pipeline.sbatch korean` |
| `results_korean_l2_dose/*` | `encode_english_tokens.py`, `run_l2_dose.py`, `plot_dose.py` | `sbatch slurm/run_pipeline.sbatch korean_l2_dose` |
| `results_human/*` | `human_weights.py` | inside the plot step (`slurm/plot_all.sh`) |
| `results_*/human_similarity_by_layer.*` | `human_similarity.py`, `plot_human_similarity.py` | inside the plot step |
| `results_korean/abx/*`, `results_buckeye_korean_model/abx/*` | `run_abx.py`, `plot_abx.py` | `sbatch slurm/abx.sbatch korean \| buckeye_korean_model` |

## 12. Known limits (stated, not fixed)

- The following-vowel confound and the plain ≫ fortis class skew in the Seoul corpus are accepted, not corrected. The vowel-only baseline (section 4a) shows how much the vowel alone predicts.
- That the English choice code 1 = /p/ is assumed. If it is reversed, every L2 human comparison flips sign.
- DTW path-averaging absorbs part of the duration (closure / VOT length) differences between tokens.
- The dose's fixed $C = 0.01$ is not tuned per condition.
- The 0-token anchor fails the English accuracy gate at every layer.
- Buckeye /b/ is dominated by two function words. The 8 held-out speakers were drawn without regard to sex or age (no metadata was used).
