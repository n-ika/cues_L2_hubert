# cues_L2_hubert: project notes for Claude

## What this is
Each HuBERT layer is treated as a "listener". We estimate its **cue weights** (VOT, f0,
closure) the way Schertz et al. (2015, J. Phonetics, PMC4669969) did for human listeners:
1. Per layer, train a logistic "category" classifier on corpus tokens (stage 1).
2. Per layer, fit a binomial GLM of the layer's decisions on the z-scored stimulus cues (stage 2).

Research question: how do Korean-trained HuBERT layers weight cues for Korean stops (L1) and
for English /b/-/p/ (L2), compared with human listeners?

## Experiments (see slurm/README.md for how to run them)
| name | model | classifiers trained on | stimuli |
|---|---|---|---|
| `korean` (L1) | `team-lucid/hubert-base-korean` | Seoul corpus | Korean /pu/ |
| `korean_l2_dose` (L2) | Korean model | N = 0: Korean tokens, categories mapped to b/p; N = 25, 100, 400, 1600, all: N English Buckeye /b/ /p/ tokens only | English /pa/ |
| `timit` | `facebook/hubert-base-ls960` | TIMIT | Beer/Pier (English model; NOT part of this project, kept for later) |

Category distance, no classifier (`run_abx.py`, `slurm/abx.sbatch`): ABX on frame sequences
(DTW, angular frame distance), within- and across-speaker, any / same following vowel,
two-way speaker bootstrap. `korean` (Seoul, Korean model) and `buckeye_korean_model` (all
Buckeye tokens, Korean model). The project's end products: human results, Korean L1
results, Korean L2 dose results (+ the two ABX runs). `korean_l2` (Korean classifiers on
English /pa/) was removed on purpose (2026-12-30).

Human-likeness by layer (`human_similarity.py`): per-stimulus response r (147 stimuli, human
pooled P(mod | pair), weighted by human pair trials; Korean per pair) and cosine of signed β
vectors vs the listeners' mean β; listener bootstrap 95% band; split-half ceiling
(Spearman-Brown, square-rooted, for r). L2: every dose, gate-failing layers hatched.

## Method decisions (settled; do not change without asking)
- **Cue weighting follows the paper.** Korean: three separate two-way binomial GLMs (for_pla,
  for_asp, pla_asp), no interactions. English: one binary GLM. Cues are z-scored (n-1 sd) over the
  whole stimulus set. A constant cue gives NaN z and is dropped. `share_<cue>` = |beta| / sum |beta|.
- **Do not filter, equalize or reweight the Korean corpus.** The following-vowel confound and the
  class skew (plain >> fortis) are accepted.
- Stimuli are correct as they are. Beer/Pier closure may be NaN. TIMIT treats closure + release
  as one unit. Leave TIMIT/Beer-Pier as is.
- **L2 contrast is English /b/ vs /p/.** Only the dose's 0-token anchor uses the Korean
  categories: `L2_VOICING_MAP` maps plain -> /b/, aspirated -> /p/, fortis left out
  (overridable with `--voiced/--voiceless` or `L2_VOICED/L2_VOICELESS`). All other doses are
  trained on English (Buckeye) tokens only; there is no Korean + English family any more.
- **Buckeye (L2 English corpus).** Word-initial /b/ /p/ (the word's citation form starts with
  the stop too) before a vowel >= 40 ms; transcriber-flagged (`*`) tokens dropped; one label
  per stop; recordings encoded in speech chunks cut at pauses. 8 held-out speakers
  (`TEST_SPEAKERS` in the buckeye preset) for the dose accuracy gate; ABX uses all 40.
  /b/ is dominated by function words (but, be: ~45%); accepted, not filtered.
- **Layers with poor classification accuracy are shown as non-interpretable.** This is the
  balanced-accuracy gate (`layer_quality.py`, `sanity_check.py`). Keep it.
- Pooling: mean of HuBERT frames (20 ms stride) whose centres fall in the unit; unit = stop
  (closure + release for TIMIT) + 40 ms of the following vowel.
- Stage-1 classifier: `StandardScaler` + `LogisticRegressionCV` (Cs 1e-3..1, speaker-grouped
  GroupKFold, neg_log_loss, class_weight balanced), refitted on all tokens.
- Stage-2 GLM: statsmodels fractional-response binomial, `var_weights = p_A + p_B`.
- Human data: `perception_data.txt` (tab-separated: sub file vot f0 closure choice). `pu_*` trials
  = Korean (len/for/asp = plain/fortis/aspirated); `pa_*` trials = English (0/1; 1 is ASSUMED to be /p/, never confirmed).

## Gotchas
- `config.py` reads env vars (`PIPELINE_PRESET`, `PIPELINE_WORD_INITIAL`) at **import
  time**. Set them before importing anything, including `encoder`.
- Encodings are cached in `cache/` under a hash of the extraction settings
  (`extraction_signature()` in config.py). Changing pooling or window settings makes a new cache
  file; the default hash must stay the same unless extraction really changes. The category
  names are part of the hash: Korean is 76a464021b since lenis was renamed plain
  (2026-12-30; was f8c555252a); Buckeye b644c68fa7.
- Korean categories are named plain / fortis / aspirated (pairs for_pla, for_asp, pla_asp).
  The human data file still codes plain as `len` (data, not renamed).
- `METHODS.md` describes every step with formulas and file/function references: keep it in
  step with the code when a method changes.
- HuBERT `output_hidden_states`: index 0 = transformer input (CNN features, projected, + conv. position embedding, LayerNorm), 1..12 = transformer layers.
- `*.wav`, `cache/`, `hf_cache/`, `logs/` are gitignored. `slurm/config.sh` holds the real cluster
  paths and the SBATCH partition/account lines. Keep them; do not overwrite with defaults.
- The cluster compute nodes are offline: models are prefetched (`slurm/prefetch_models.sh`) and
  jobs run with `HF_HUB_OFFLINE=1`.
- **On the cluster, never run python directly** (not even short CPU scripts on the login
  node): everything that computes goes through an sbatch script. Read-only shell commands are
  fine; any change there needs the user's go-ahead.

## Working style
- The user is a phonetics researcher, not a software engineer. Explain computations plainly and
  concisely, in words first.
- When the user asks a conceptual question or for clarification, answer it and wait for
  confirmation before writing code.
- Do not take irreversible or outward-facing steps (push, force-push, delete branches) without an
  explicit go-ahead.
- Check work by running it. Sandbox-style stub tests are no substitute for a real HuBERT run;
  here you can run the real thing.
