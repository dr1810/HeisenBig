# HeisenBig final presentation — speaker script

Deck: `docs/presentation/HeisenBig_final_presentation.pptx` (12 slides, target 10 minutes). All numbers are measured results from this repository; sources are cited on each slide.

## Slide 1 — Title

Hi, we are Dharun and Seho. Our project asks one question in two settings: how do we keep physics and uncertainty honest when the data get big? The first track is the HeisenBig pipeline: uncertainty quantification on evaluated nuclear cross sections, which have up to millions of dimensions. The second track is a physics-informed neural network for a simplified fusion-plasma heat-transport equation, evaluated at scale with Spark. Everything we show today was measured; where something is only a proposal, we say so. (~40 s)

## Slide 2 — Two tracks, one Big Data workflow

Here is the map. Track A is the main HeisenBig pipeline: we ETL the whole ENDF library with Spark, compress the cross-section curves, and propagate the evaluated uncertainties with Monte-Carlo in the compressed space. Track B reuses the same infrastructure for a physics-informed neural network. Both are implemented end to end. The red line lists what we did not do: no multi-node cluster, no transport code, no real plasma geometry or data. Keep that in mind for the scaling numbers later. (~50 s)

## Slide 3 — Architecture: Spark ETL → compression → latent Monte-Carlo

The pipeline has four stages. Spark parses every evaluated file in parallel, one task per file, and writes a tidy Parquet table. With five temperatures that is 2,790 files and 4.9 gigabytes of text, turned into 152 million rows. Stage two resamples every curve onto one shared energy grid, so each cross section becomes a 20,000-dimensional vector. Stage three compresses those vectors, and stage four runs Monte-Carlo uncertainty propagation with Spark, using the covariance data that the evaluators publish. (~55 s)

## Slide 4 — Spark at scale

Does it scale? Stage one reaches 4.4 times on 8 cores, then flattens. The reason is skew: we use one task per file, and a few uranium and plutonium files are much larger than the rest, so they set the tail. The second lesson was memory: with 20,000-element arrays per row, Spark's default Parquet batch of 4,096 rows needs 650 megabytes per task and crashed the executor, so we cut the batch to 256 rows. (~45 s)

## Slide 5 — Dimensionality reduction: PCA vs autoencoder

The dimensionality-reduction result surprised us. We compared PCA with a masked autoencoder trained with Ray. The test is strict: for every one of 1,682 uncertain quantities in the library, perturb in the compressed space and check that we get the same uncertainty as perturbing the full 20,000-dimensional curve. PCA with 64 components passes 92 percent, including curves it never saw. The autoencoder passes 29 percent, because its encoder is unstable under small perturbations. So for this data, a linear latent space is enough, and we report deep compression as a negative result. (~60 s)

## Slide 6 — Uncertainty quantification

For uncertainty quantification we sample log-normal multipliers from the evaluators' own covariance files. The reactor multiplication factor gets a 0.75 percent uncertainty, and the first-order sandwich rule agrees with Monte-Carlo. In a paired design, the PCA latent space tracks the full-space result with correlation above 0.9. For safety coefficients, the Doppler coefficient comes out at minus 2.70 plus or minus 0.02 pcm per kelvin. The honest caveat: these are proxy models, not a transport code, and changing the model changes the Doppler coefficient four times more than the nuclear data do. (~60 s)

## Slide 7 — Track B: physics-informed surrogate

Track B. Radial heat transport in a tokamak is a diffusion equation with heating. We keep only that core: a one-dimensional, normalised slab with constant diffusivity and a source. We choose the exact solution first and derive the source, so we know the right answer everywhere. The network takes x and t and predicts temperature; automatic differentiation gives the derivatives for the PDE residual. The baseline is identical except it ignores the physics term. And to be clear: this is an educational surrogate, not a validated plasma model. (~55 s)

## Slide 8 — Physics buys accuracy and extrapolation

Here is the core result. With 256 labelled points spread over the whole domain, the plain network already does well, about 0.1 percent error, but the PINN is 15 times more accurate and its PDE residual is 60 times smaller. The striking case is extrapolation: if the labels stop at t equals one half, the data-only network fails, with the wrong sign at the end — that's the dark band in the second panel. The PINN is unaffected, because the equation, initial and boundary conditions pin down the solution where there are no data. (~55 s)

## Slide 9 — Ablation under a compute budget

We repeated this with three seeds and two physics weights, under a fixed compute budget, and we did not get to finish every run, so we compare at matched epochs. Two honest observations. First, the physics term is not free early on: at epoch 450 the data-only network was slightly ahead on the full domain. Second, by epoch 1650 both PINN weights are six to seven times better, and on the extrapolation task two to four thousand times better. The stronger physics weight gives a four times lower residual, but with two or three seeds and unconverged runs we cannot separate the two weights on accuracy. (~60 s)

## Slide 10 — Spark distributed evaluation

On the Big Data side of Track B, Spark never trains. Models are trained once; Spark does inference and evaluation on independent partitions. The checkpoint is broadcast, and each Python worker loads it once and caches it — we count the loads with an accumulator, and it is exactly one per core, zero on repeat jobs. Inference is vectorised over Arrow batches, and the metrics are Spark aggregations, so the point data never reach the driver. Distributed and serial metrics agree to one part in a million, whatever the partitioning. (~50 s)

## Slide 11 — Scalability

And the honest scalability result. On one ten-core machine, multi-threaded PyTorch beats Spark at every size we measured, up to ten million points. Spark pays about seven seconds to start and about half a second per job. It overtakes single-threaded inference only at ten million points — two and a half times faster with the residual. Strong scaling reaches 2.7 times on 8 cores, then the JVM, Arrow serialisation and the host compete for the same cores. What Spark buys is a path that would run unchanged on a cluster, which we did not have. (~55 s)

## Slide 12 — Conclusions and limitations

To wrap up. Spark made a 150-million-row nuclear-data pipeline and ten-million-point evaluations routine and reproducible, with results that do not depend on partitioning. A linear 64-dimensional latent space is enough to carry the evaluated uncertainties; the deep autoencoder was not. And physics constraints made the PINN both more accurate and able to extrapolate. The limits are real: proxy models, an educational surrogate, one machine, and a short compute budget. Next steps would be a real cluster, a transport code, and realistic plasma geometry and data. Thank you — questions? (~50 s)
