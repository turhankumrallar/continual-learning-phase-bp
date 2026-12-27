# Learning after the pixels move

**Turhan Kumrallar** · Online permuted MNIST · PyTorch

Can a network keep adapting if every incoming weight vector keeps its original Fourier magnitudes? I tested this constraint alongside continual backpropagation (CBP), gradient filtering and a PCA-based replacement rule.

![Accuracy across 100 tasks on the same stream](output/spectral.svg)

[Explore all 100 tasks by seed](https://turhankumrallar.github.io/continual-learning-phase-bp/#explore)

### Run the experiments

I apply the update row by row. In [FFT-CBP](code/Turhan%20Kumrallar%20fft_cbp.py) I split its gradient into three frequency bands, scale them by 0.5, 1 and 1.5, and transform the result back before CBP selects units to replace. In [Phase-BP](code/Turhan%20Kumrallar%20phase_bp.py) I keep the initial magnitude of each Fourier coefficient and use the angle from the gradient step. Both files include the network, training loop and evaluation.

From the repository root I use Python 3.11 and a fresh virtual environment. The default check uses the first 1,000 training examples.

~~~sh
python -m pip install numpy torch==2.9.1 torchvision==0.24.1
python "code/Turhan Kumrallar fft_cbp.py"
python "code/Turhan Kumrallar phase_bp.py"
python "code/Turhan Kumrallar fft_cbp.py" --plain-cbp
~~~

I used Codex to rewrite the standalone network and CBP training logic after the experiments in the report. With `--plain-cbp` I use the same neuron selection rule and ordinary SGD. The [comparison test](code/tests/test_standalone.py) checks predictions, losses, weights, biases and replacement state against the original modular runners at every step. Run it from the code directory with `python -m unittest discover -s tests -p test_standalone.py -v`.

I add `--train --tasks 100 --seed 42` for a full run and repeat with seeds 43 and 44. The modular scripts below reproduce the comparison across methods.

![Phase-BP compared with CBP on tasks 91–100](output/gains.svg)

The first 1,000 examples gave me the largest lead in percentage points. The last 50,000 accounted for 15,910 of the 23,159 extra correct predictions.

### What the data show

[Read the report](https://turhankumrallar.github.io/continual-learning-phase-bp/) · [Online results](output/online.csv) · [Retention per seed](output/retention.csv)

I compared how quickly the network learned each permutation with how well it read earlier ones after training. For online accuracy, I scored each of the 60,000 predictions **before** updating the network on that image. For retention, I froze the final weights and tested each permutation on 10,000 held-out images. The recent window covers tasks 95–99 and excludes the current task.

| Method | Online 1–10 (%) | Online 91–100 (%) | Frozen 95–99 (%) |
|---|---:|---:|---:|
| BP | 92.81 ± 0.05 | 88.31 ± 0.14 | 36.32 ± 5.58 |
| CBP | 92.94 ± 0.09 | 92.88 ± 0.08 | 35.69 ± 3.97 |
| FFT-BP | 93.12 ± 0.06 | 88.78 ± 0.12 | 39.84 ± 2.59 |
| FFT-CBP | 93.18 ± 0.02 | 93.02 ± 0.03 | 36.89 ± 3.51 |
| Phase-BP | 92.60 ± 0.06 | 94.17 ± 0.09 | 60.56 ± 5.16 |
| Amplitude-BP | 91.38 ± 0.04 | 86.59 ± 0.22 | 34.41 ± 2.67 |
| Norm-BP | 93.33 ± 0.05 | 94.86 ± 0.09 | 38.12 ± 3.60 |
| RO-Phase-BP | 92.14 ± 0.12 | 93.63 ± 0.06 | 50.97 ± 4.21 |

The entries are means ± sample SD across seeds 42, 43 and 44. I used the same task order within each seed. The figure above covers the original six approaches. The controls isolate the length of each weight vector (Norm-BP) and the effect of choosing random orthogonal planes in place of Fourier pairs (RO-Phase-BP).

![Frozen test accuracy by lag](output/retention.svg)

Phase-BP scored 22.44 points above Norm-BP and 9.59 points above RO-Phase-BP on the five preceding tasks. The three paired differences from RO-Phase-BP were 8.74, 10.64 and 9.38 points. I chose this window after inspecting the early results. Norm-BP had the higher late online accuracy. I tested all earlier tasks at the same checkpoint. In the return test I copied the final state twice and trained each copy on the same examples, under either permutation 1 or a new permutation 101. See [the paired observations](data/recall/relearn.csv).

![Reference BP and CBP means with sample standard deviation](output/reference.svg)

The separate reference series uses the published loader and a different initial example order. Across seeds 42–45 the mean late paired CBP advantage was 4.567 percentage points (sample SD 0.265). CBP led PCA-CBP by 0.525 points on the first ten tasks. I used 37 tasks at width 2,000 to measure GPU time.

### Rebuild the figures from my measurements

Use Python 3.11 or 3.12. From the repository root run

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 in PowerShell or source .venv/bin/activate on Linux
python -m pip install numpy matplotlib
python analyze.py
python compare.py
python geometry.py
```

The scripts check task coverage, PCA baselines and frozen versus zero-step scores. They write five SVG figures and the tables in output/. The projection diagram comes from geometry.py. The initial and final windows each contain ten tasks. For paired comparisons I difference within each seed before computing the sample SD.

| Saved inputs | Interpretation |
|---|---|
| data/reference.csv | Seed, method and 100 counts of correct predictions. Divide counts by 600 to get percentages. |
| data/42, data/43, data/44 | Cumulative accuracy and elapsed time logged every 1,000 examples. Use rows with examples equal to 60,000 for task endpoints. |
| data/recall | Frozen test scores, paired returns and per-task correct counts for three seeds trained concurrently on the GPU. |
| data/pca.csv | Four seeds × ten tasks with percentage values and decimal commas. |
| data/fig3b_est.csv | Approximate readings of the first 100 points of the published width-100 BP curve in Extended Data Fig. 3b. I located the median orange line height near each calibrated task position. These estimates are for numeric comparison only. The plots use only measured results. |
| data/times.csv | Final elapsed seconds transcribed from the reference logs. Seeds 42–44 used CPU and seed 45 used CUDA. |
| data/tasks.csv and data/bench_cuda42.json | Partial width-2,000 BP run and four timings per CUDA benchmark mode. |

### Which file do I run?

From the code directory, use one training command per method. The final argument is the seed. A full run performs 6 million online updates. To check the code on a small input, run the short tests below.

| Method | File | Training example | Unit test |
|---|---|---|---|
| BP | [bp.py](code/bp.py) | `python train.py BP 42` | [test_bp.py](code/tests/test_bp.py) |
| CBP | [cbp.py](code/cbp.py) | `python train.py CBP 42` | [test_cbp.py](code/tests/test_cbp.py) |
| FFT-BP | [fft_bp.py](code/fft_bp.py) | `python train.py FFT-BP 42` | [test_fft_bp.py](code/tests/test_fft_bp.py) |
| FFT-CBP | [fft_cbp.py](code/fft_cbp.py) | `python train.py FFT-CBP 42` | [test_fft_cbp.py](code/tests/test_fft_cbp.py) |
| Phase-BP | [phase_bp.py](code/phase_bp.py) | `python train.py Phase-BP 42` | [test_phase_bp.py](code/tests/test_phase_bp.py) |
| Amplitude-BP | [amplitude_bp.py](code/amplitude_bp.py) | `python train.py Amplitude-BP 42` | [test_amplitude_bp.py](code/tests/test_amplitude_bp.py) |

```sh
python -m unittest discover -s tests -p test_phase_bp.py
python -m unittest discover -s tests -p test_fft_cbp.py
python -m unittest discover -s tests -v
```

[train.py](code/train.py) handles the network, task stream and logging. [spectral.py](code/spectral.py) connects a row update to the optimizer. BP and CBP select the published learners under code/lop. [frozen.py](code/frozen.py) scores saved weights at fixed weights. [relearn.py](code/relearn.py) measures two learning branches. Run them only after training the required seeds. Norm-BP and RO-Phase-BP have separate training scripts and separate evaluation scripts.

### Optional training from scratch

The measured environment used Windows 10, an i7-10700F and a GeForce RTX 2080 SUPER with PyTorch 2.9.1+cu126. New runs can take hours or days. Use a fresh working directory. Training outputs are separate from the saved analysis data. The following examples use PowerShell.

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install scipy tqdm numpy matplotlib
cd code
python prepare_mnist.py
python -m unittest discover -s tests -v
$methods = 'BP','CBP','FFT-BP','FFT-CBP','Phase-BP','Amplitude-BP'
foreach ($seed in 42,43,44) {
    foreach ($method in $methods) {
        if ($method -eq 'BP' -and $seed -ne 42) {
            python bp_cuda_seeds.py BP $seed
        } else {
            python train.py $method $seed
        }
    }
}
python frozen.py
foreach ($method in $methods) { python relearn.py $method }
python norm_control.py
python ro_control.py
python evaluate_norm.py
python evaluate_ro.py
cd ..
python collect_runs.py fresh
python compare.py fresh
```

Training requires CUDA for the two BP runs on seeds 43 and 44, the frozen evaluation and the two control scripts. Run the commands once in a fresh clone. The collection script creates a new folder called fresh. Fresh measurements and summaries stay separate from the archived data. The CPU runner writes code/&lt;seed&gt;/&lt;method&gt;.csv and a final checkpoint. The controls save after every task to code/results/. Both use a CUDA batch of three models, one example per model, with 40 sequential updates per graph. CPU tests check the first 40 steps. See [Norm-BP](code/norm_control.py) and [RO-Phase-BP](code/ro_control.py).

The raw training stream starts with a NumPy shuffle seeded with 123. Each task composes a pixel permutation and then an example permutation using the run seed. RO-Phase-BP generates one matrix per layer using a separate generator seeded with 810000 plus the run seed. It pairs the first half of each transformed row with the second half, fixing pair zero. The [return experiment](code/relearn.py) selects 3,000 images with seed 900 plus the run seed. Its two branches restore identical final weights and replacement or spectral state. The test set stays outside all weight updates.

The first CPU runs used a ten-task pilot followed by a continuation script. The portable runner performs all 100 tasks directly. The archived BP and CBP results come from the authors’ learning code. The additional update rules, control experiments and analysis were developed with AI assistance.

For the reference series run the following from code with CUDA-enabled PyTorch available for seed 45.

```powershell
foreach ($seed in 42,43,44,45) {
    $gpuArgs = @()
    if ($seed -eq 45) { $gpuArgs = @('--gpu') }
    python cmp100run.py bp $seed @gpuArgs
    python cmp100run.py cbp $seed @gpuArgs
    python pca_cbp_pilot.py $seed 1
}
```

Each PCA run reads the matching CBP file under `runs/<seed>`. The reference pickle contains an accuracies vector. Reshape to (100, 60000) and sum each row to compare with data/reference.csv. Only load pickles produced by your own runs. PCA comparisons are in `seed<seed>/comparison.csv`. Use first=1 and last=60000. Random number streams and floating point results can differ across devices or library versions.

For the 37-task run and microbenchmark use the same prepared directory on Windows with NVIDIA CUDA.

```powershell
$env:TASK_LIMIT = '37'
python experiment.py --device cuda --job 2
python bench_cuda42.py
```

Job 2 selects BP with seed 42. The limit reproduces the recorded horizon. Timings vary with concurrent load. The spectral CPU projections use median task duration over tasks 11–30. The large GPU estimate uses tasks 21–37. The 30-seed figures are projections.

### Attribution

The reference algorithms under code/lop come from [Dohare's implementation](https://github.com/shibhansh/loss-of-plasticity/tree/3138c5556859e0e2918d40f113b40699b6575cfa), distributed under the [original MIT license](code/LICENSE). See Dohare et al. (2024), [Loss of plasticity in deep continual learning](https://doi.org/10.1038/s41586-024-07711-7), and Rippel et al. (2015), [Spectral representations for convolutional neural networks](https://proceedings.neurips.cc/paper_files/paper/2015/hash/536a76f94cf7535158f66cfbd4b113b6-Abstract.html).

I used ChatGPT and Codex to help design and implement variants, operate experiments, analyze logs, generate plots and draft documentation. The baseline uses the authors' learning code. The scripts adapt the original launch paths and task limits for reuse.
