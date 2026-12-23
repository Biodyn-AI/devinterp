# Data dictionary and study design

## Scope

All numerical records are first-party measurements from controlled simulations. The model weights, intermediate states, full Jacobians and individual output vectors can be regenerated from the code and external checkpoint. The archive stores run summaries and solver traces where recorded, both full singular-value spectra and all small-model fit results, including unsuccessful comparisons. JSON and CSV indices start at zero. The primary records are in study/. The same-host repeats in recheck/ are separate and do not increase the sample sizes.

All reported logarithms use the natural base. Cross-entropy is averaged over supervised positions. The pretrained model is the unmodified base checkpoint before the diagnostic update, apart from the designed rotations in the switch experiments. Each of the 30 blocks has three key-sharing groups with 32 rotary pairs apiece. The hidden scale is the positive factor on the squared query scale. The observer sees a reference that equalizes the query and key norms for each pair, with the query norm averaged in root mean square over its three shared heads. All future training batches are known and gradients are recomputed by each trajectory.

## Record families and scripts

| Records | What each row or object measures | Script |
|---|---|---|
| rotary/toy.csv | One fit per random seed, clipping condition, step size and observation noise level. Sixteen starting networks yield 128 rows. The three-block test uses a synthetic token sequence. | rotary/toy.py |
| trial0.json, trial1.json | Internal attention recovery from two different initial training texts. The step size is 0.0001. The source weights are compared with the balanced reference. | run.py |
| spectrum0.txt, spectrum1.txt | Descending singular values of the full output response matrix, one per line. Each 5,760-square matrix is evaluated at zero displacement and includes the step-size factor. | final.py |
| output0.json, output1.json | External vocabulary measurement from 64 three-token probes, with 90 log ratios per probe. These trials share texts, probe IDs and true trajectories with the respective attention runs. | inverse.py |
| float0.json to float7.json | Full float32 training, with the observer fitting in float64. Trials 0–5 use six English training texts at 0.001. Trials 6 and 7 repeat texts 0 and 1 at 0.0001 with new probe IDs. | fp32.py |
| switch0.json to switch3.json | Three prior SGD steps followed by one AdamW update, comparing 45 and 90 degree rotations with coordinate-wise and pair-shared second moments. | switch.py |
| range0.json to range3.json | Target-dependent loss gap between two sets of rotations selected by a 32-point angle grid per plane, on the four pre-switch states. | interval.py |
| horizon.json | Same two rotations as the first range trial, held fixed over longer AdamW training on the same batch. Four horizons by two rates give eight rows. | horizon.py |

## Interpretation of the columns

### Three-block decoders

See [the small-model README](study/rotary/README.md) for all 13 CSV fields. The forecast target is the change in final-position log odds on two fixed held-out prompts after four total updates, with the query learning rate doubled after the first update. Forecast errors are relative to the norm of the true four-step change. The optimizer is SGD, with and without global gradient clipping. The 16 seeds are 836410–836425.

### Pretrained model

The texts for the high-precision trials and subsequent SGD batches are in the strings function in smol.py. The texts for the float32 and switch trials are in the texts function in fp32.py. Each text is truncated to 12 tokens, producing 11 supervised next-token pairs. The probe sampling seed is 12071 plus the trial index for the double-precision trials and 314159 plus the trial index for the float32 trials. Output rows are selected using that same seed plus 5000.

- The RMS forecast error is the square root of the mean squared difference in final-position log probabilities over all vocabulary items and evaluation prompts. The high-precision trials use two evaluation prompts. The float32 and fixed-rotation trials use eight. Step four includes the diagnostic step followed by three further SGD steps.
- The attention records give the initial scale range (lambdas), the relative agreement of the two initial implementations (pre_rel), the gradient check (covariance), and numerical ranks and conditioning (design fields). Trial 0 also measures agreement with the standard Transformers implementation (hf32). short_design evaluates conditioning using exact updated layer inputs. It does not enter the estimator. Recovery reads 1,080 attention log ratios per group on eight length-ten sequences and reconstructs inputs recursively. The solver allows up to 60 evaluations per group. One group in each rounded run reached the cap, and both were retained.
- For trial and output, rms, median, max or maximum, and layer_max within an estimator refer to the magnitude of the initial log-scale error. The forecast arrays instead record output errors at steps 1, 2 and 4. The balanced entries in trial are also the comparator for output with the same index. The vocabulary estimator in output uses a regularization coefficient of 1e-24 on squared log scales for double, with three derivative refreshes, and 1e-12 for rounded, without refreshes. Both use a maximum of 20 proposals. The precision comparisons therefore include differences in fitting procedure.
- For float, balanced assumes unit scales, groups fits one scale per key-sharing group, and planes fits all 2,880. Their scale field is the RMS error in the original log scales. Output error is pre before training, one after the first step, four after the fourth step, and prompt_errors for the individual evaluation prompts at step four. change is the true four-step change and relative is four divided by change. changed_tokens counts prompts for which the true argmax changes. top_errors counts final argmax disagreements. The trace arrays in float and output show proposal index, damping, residual norm, step norm and acceptance. The initial damping is 1e-5. A gain above one means the per-plane estimate has lower forecast error than its comparator. Trial 7 loses to both comparators.
- For switch, prefix is the maximum over the initial model and three SGD steps of the RMS log-probability gap. Coordinate and shared denote ordinary and pair-shared second moments. dqk is the query/key contribution to the directional derivative of training loss, excluding decay. dgap and loss_gap are differences relative to the unrotated continuation. rms is the output gap after the switch, and reference_change is the RMS change in the unrotated model. All moments start at zero upon switching.
- In range, low and high each give the evaluation loss before the switch and after one step at 1e-5 and 1e-6 in that order. gap_rate is the predicted grid width per unit step, and ratios are realized gaps divided by predicted gaps. The initial evaluation gradient chooses the angles. The measured gap is targeted and gives an attainable lower bound on the full diameter. In horizon, eta is the AdamW step size, step is the number of AdamW updates, prediction is eta times step times the first grid width, and ratio is the realized gap divided by prediction. These latter tests target all supervised evaluation positions rather than the last token.

## Provenance and precision

The local design notes PLAN, FINAL_PLAN, FP32_PLAN, SWITCH_PLAN, RANGE_PLAN and HORIZON_PLAN document sequential experiments. The all-layer output study superseded an initial proposal to test only the final block. The experiment with the evaluation gradient followed the fixed-rotation controls. The 32-step comparison followed the one-step analysis. Their outcomes are exploratory.

The first-generation analysis used Python 3.11.9, NumPy 2.0.1, SciPy 1.14.0, PyTorch 2.5.0, Transformers 4.45.2, safetensors 0.4.5 and tokenizers 0.20.1 on an Apple Silicon CPU. The published plot used Matplotlib 3.10.8 in a separate environment with NumPy 1.26.4. The single environment in the provided requirements file retains the numerical analysis version of NumPy. Plot metadata and numeric rounding can vary by platform.

The replay records reproduce trial0 except wall time, all of output1 and range0, and the balanced and full fits of float0, float1 and float7 exactly on the same host. The 90-group fit showed up to 4% variation in its step-four error in those rechecks, with unchanged comparison directions. The scripts use one pretrained model. The number of runs cannot be interpreted as the number of independent pretrained models.

## Supplementary analyses

See [the supplementary experiment guide](extensions/README.md) for additional protocols and record formats. The Pythia-14M data are aggregated by outcome. The code reconstructs the underlying experiment from public inputs. The three protocols use different observations and cannot be pooled with the SmolLM2 results.
