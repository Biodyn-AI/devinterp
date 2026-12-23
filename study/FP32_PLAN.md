# Prospective arithmetic stress test
After the two idealized double trials. Six fresh short English training texts
at eta=.001 and repeat the first two here at eta=.0001. Use four entirely
float32 SGD steps, all weights train. Fit one step with the double reference
simulator. Only 64 x 90 last-position vocabulary odds, formed directly by
subtracting float32 logits. Regularize log scales toward zero with coefficient
(5e-5)^2, intended for a few e-6 of noise and typical log scale near .2.
Compare with the balanced reference, and a simpler model fitted to one
scalar shared across 32 planes in each of 90 groups, using the same penalty
per plane. Derivative at unit scales, no refresh, ≤20 iterations.
Always use the recovered initial model converted to float32 for the actual
forecast, with no supplied future states or gradients. Evaluate all vocabulary
log probabilities on eight separate text prefixes, last position. Compare
RMS errors, including relative to the actual total four-step change. Test
top-token changes. Same pretrained model, differing data, no cherry picking.
No registration beyond this local file. All earlier results retained.
