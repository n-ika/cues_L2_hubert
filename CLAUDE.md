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
| `korean_l2` (L2) | same Korean model + same classifiers | (reused) | English /pa/, analysed as /b/ vs /p/ |
| `korean_l2_dose` | Korean model | Korean tokens and/or N English TIMIT /b/ /p/ tokens (N = 0, 25, 100, 400, all) | English /pa/ |
| `timit` | `facebook/hubert-base-ls960` | TIMIT | Beer/Pier |

## Method decisions (settled; do not change without asking)
- **Cue weighting follows the paper.** Korean: three separate two-way binomial GLMs (for_len,
  for_asp, len_asp), no interactions. English: one binary GLM. Cues are z-scored (n-1 sd) over the
  whole stimulus set. A constant cue gives NaN z and is dropped. `share_<cue>` = |beta| / sum |beta|.
- **Do not filter, equalize or reweight the Korean corpus.** The following-vowel confound and the
  class skew (lenis >> fortis) are accepted.
- Stimuli are correct as they are. Beer/Pier closure may be NaN. TIMIT treats closure + release
  as one unit. Leave TIMIT/Beer-Pier as is.
- **L2 contrast is English /b/ vs /p/.** `L2_VOICING_MAP` maps lenis -> /b/, aspirated -> /p/;
  fortis is left out. P(p) = p_asp / (p_len + p_asp), weighted by pair mass. Overridable with
  `--voiced/--voiceless` or `L2_VOICED/L2_VOICELESS`.
- **Layers with poor classification accuracy are shown as non-interpretable.** This is the
  balanced-accuracy gate (`layer_quality.py`, `sanity_check.py`). Keep it.
- Pooling: mean of HuBERT frames (20 ms stride) whose centres fall in the unit; unit = stop
  (closure + release for TIMIT) + 40 ms of the following vowel.
- Stage-1 classifier: `StandardScaler` + `LogisticRegressionCV` (Cs 1e-3..1, speaker-grouped
  GroupKFold, neg_log_loss, class_weight balanced), refitted on all tokens.
- Stage-2 GLM: statsmodels fractional-response binomial, `var_weights = p_A + p_B`.
- Human data: `perception_data.txt` (tab-separated: sub file vot f0 closure choice). `pu_*` trials
  = Korean (len/for/asp); `pa_*` trials = English (0/1; 1 is ASSUMED to be /p/, never confirmed).

## Gotchas
- `config.py` reads env vars (`PIPELINE_PRESET`, and later `PIPELINE_VOWEL_WINDOW_MS`) at **import
  time**. Set them before importing anything, including `encoder`.
- Encodings are cached in `cache/` under a hash of the extraction settings
  (`extraction_signature()` in config.py). Changing pooling or window settings makes a new cache
  file; the default hash must stay the same unless extraction really changes.
- HuBERT `output_hidden_states`: index 0 = embedding stage, 1..12 = transformer layers.
- `*.wav`, `cache/`, `hf_cache/`, `logs/` are gitignored. `slurm/config.sh` holds the real cluster
  paths and the SBATCH partition/account lines. Keep them; do not overwrite with defaults.
- The cluster compute nodes are offline: models are prefetched (`slurm/prefetch_models.sh`) and
  jobs run with `HF_HUB_OFFLINE=1`.

## Working style
- The user is a phonetics researcher, not a software engineer. Explain computations plainly and
  concisely, in words first.
- When the user asks a conceptual question or for clarification, answer it and wait for
  confirmation before writing code.
- Do not take irreversible or outward-facing steps (push, force-push, delete branches) without an
  explicit go-ahead.
- Check work by running it. Sandbox-style stub tests are no substitute for a real HuBERT run;
  here you can run the real thing.
