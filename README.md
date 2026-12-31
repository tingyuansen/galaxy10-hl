# Heuristics Written by Language Models Rival Foundation Models for Galaxy Morphology

This repository holds the code and the results of the paper by Yuan-Sen Ting,
[arXiv:2612.48790](https://arxiv.org/abs/2612.48790).

Language-model agents designed a classifier for the ten classes of
[Galaxy10 DECaLS](https://github.com/henrysky/Galaxy10). It computes 256
written features of an image and has 3,760 fitted values. With few labelled
galaxies it is more accurate than linear probes of the GZ Evo and AION-1
foundation models.

| Layer | Function |
| --- | --- |
| 1. Features | Computes 256 numbers from the image. Each has a [written definition](tables/features.csv). |
| 2. Votes | Converts the features to 16 Galaxy Zoo vote fractions with a Gaussian process (GP) and 256 example galaxies. The fit uses 226,515 galaxies of Galaxy Zoo DESI. |
| 3. Classes | Answers nine questions that lead to the ten classes. Only this layer reads the labelled galaxies. |

## Interactive atlas

[Open Galaxy10](https://tingyuansen.github.io/galaxy10-hl/) to try six galaxies
or a centered image of your own. The browser computes the 256 features, 16
vote fractions and ten class probabilities locally. Use **Live feed** to see
the measurements change, or select a feature and set it to its training mean
to see how the predictions respond.

https://github.com/user-attachments/assets/2bf1452b-297b-4b28-9244-0fa10b784a19

The [Rust implementation](rust/) runs the fiducial model natively and in
WebAssembly with no third-party crates. It uses the same fitted vote model
and a fixed draw of 32 training labels. Both builds selected the same top
class as Python for all 2,068 held-out images.
[Build instructions, timings and numerical differences](rust/README.md).

## Use

[galaxy10/page.py](galaxy10/page.py) is the complete classifier, as Appendix A
of the paper prints it. [classifier.npz](galaxy10/classifier.npz) holds its
fitted values. Install the [packages](requirements.txt), then run

```python
import numpy as np
from galaxy10.page import features, load, measure, predict, sums, views

model = load()
# images holds RGB arrays of 256 x 256 pixels (uint8) with the galaxy at the centre.
x = np.array([[features(v, k) for k, v in enumerate(views(image))] for image in images])
z = [measure(model, x[:, k]) for k in range(3)]  # three views
votes = np.mean([sums(model, v) for v in z], 0)  # 16 vote fractions
# labelled and new are row numbers of images. classes has one class from 0 to 9 for each labelled row.
log_probability = predict(votes, np.mean(z, 0).astype("f4"), labelled, new, np.asarray(classes))
```

## Larger versions

Appendix B of the paper describes four larger versions.

| Version | Fitted values | Code |
| --- | ---: | --- |
| Fiducial classifier | 3,760 | [page.py](galaxy10/page.py) |
| More example galaxies | 11,440 | [page.py](galaxy10/page.py) with [classifier_1024.npz](galaxy10/classifier_1024.npz) |
| More features | 4.3 × 10⁶ | `more_features` in [larger.py](galaxy10/larger.py) |
| More vote targets | 6.1 × 10⁷ | `more_targets` in [larger.py](galaxy10/larger.py) |
| More GPs (full design) | 6.6 × 10⁷ | `full_design` in [larger.py](galaxy10/larger.py) |

[fit.py](galaxy10/fit.py) fits the first two layers of the first two versions.
The last three versions use these files.

| File | Content |
| --- | --- |
| [named.py](galaxy10/named.py) | The 5,496 named features. |
| [structure.py](galaxy10/structure.py) | The patches and the global structure. |
| [ridges.py](galaxy10/ridges.py) | The pairs of ridges of the full design. |
| [votes.py](galaxy10/votes.py) | The GPs for the votes of five Galaxy Zoo campaigns, with their fit. |
| [exact.py](galaxy10/exact.py) | The second set of GPs of the full design, with their fit. |
| [light.py](galaxy10/light.py) | The classifier of the full design that reads the image directly. |
| [classes.py](galaxy10/classes.py) | The third layers. |

The fitted values of the last three versions exceed the size limit of GitHub.
The commands of the next section make them.

## Reproduction

[evaluate.py](galaxy10/evaluate.py) scores the classifier on the label draws
of the paper. It reads the Galaxy10 DECaLS file and starts from the images.

```sh
python3 -m galaxy10.evaluate Galaxy10_DECals.h5
python3 -m galaxy10.evaluate Galaxy10_DECals.h5 galaxy10/classifier_1024.npz
```

The output has the rows of [test.csv](tables/test.csv) for one system, with
the accuracies of [test_questions.csv](tables/test_questions.csv). The time
grows fast with N, so `--largest 512` gives a short run. The option
`--training` gives the scores of [training.csv](tables/training.csv).

The same command scores the linear probes of a network. Give it an array with
the output of the network for each galaxy, as the
[docstring](galaxy10/evaluate.py) describes.

[refit.py](galaxy10/refit.py) fits the layers that learn from Galaxy Zoo. It
reads the 30 training files of GZ Evo. Each version has one command.

```sh
python3 -m galaxy10.refit gz_evo/data classifier new
python3 -m galaxy10.refit gz_evo/data full_design large
python3 -m galaxy10.evaluate Galaxy10_DECals.h5 large full_design
```

The commands of the last three versions were tested on 6,954 galaxies of GZ
Evo. The full fit needs about 25 GB of disk space for the features.

[data.py](galaxy10/data.py) reads both data sets, and
[galaxies.npz](galaxy10/galaxies.npz) lists the galaxies of each set. The
other training tables and [test_comparison.csv](tables/test_comparison.csv)
hold results of comparisons that these scripts leave out.

## Results

Scores on the 2,068 galaxies of the test set, as the mean of 20 random draws
of N labelled galaxies. Each cell gives top-1 accuracy (%), top-2 accuracy (%)
and cross-entropy.

| N | Classifier | GZ Evo Large, linear probe |
| ---: | ---: | ---: |
| 4 | 68.4 / 83.7 / 1.111 | 31.1 / 38.3 / 2.072 |
| 32 | 75.4 / 88.9 / 0.773 | 71.2 / 84.3 / 0.968 |
| 64 | 77.4 / 90.0 / 0.708 | 77.3 / 89.5 / 0.737 |
| 1,024 | 82.0 / 92.9 / 0.548 | 87.6 / 96.2 / 0.383 |
| 8,192 | 84.7 / 94.4 / 0.467 | 89.3 / 96.9 / 0.312 |

The [tables](tables/README.md) hold the numbers of the paper. These scripts
draw its figures.

| Figures | Script |
| --- | --- |
| 1, 2 and 4 to 8 | [draw.py](figures/draw.py) |
| 3 | [features.py](figures/features.py) |
| 9 | [code_page.py](figures/code_page.py), which needs `pdflatex` |
| 10 | [examples.py](figures/examples.py) |

## Test

```sh
python3 -m unittest discover tests
```

The test compares the five versions with stored predictions of the project.

## Data

* Galaxy10 DECaLS images and classes are on [Zenodo](https://zenodo.org/records/10845026).
* The Galaxy Zoo votes and their images are in [GZ Evo](https://huggingface.co/datasets/mwalmsley/gz_evo).
* The GZ Evo networks are [ConvNeXt Large](https://huggingface.co/mwalmsley/zoobot-encoder-convnext_large) and its Nano and Base counterparts.
* The AION-1 networks are [AION-1 Base](https://huggingface.co/polymathic-ai/aion-base) and its Large and XL counterparts. They read the cutouts of [galaxy10-aion](https://huggingface.co/datasets/astronolan/galaxy10-aion).

## Licence

The code has the [MIT licence](LICENSE). The files `figures/*.npz` contain
galaxy images under the licences of their sources, which are CC BY 4.0 for
Galaxy10 DECaLS and CC BY-NC-SA 4.0 for GZ Evo. The atlas and its recording show six
rotated and scaled cutouts from Galaxy10 DECaLS by Henry Leung et al.,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Rethink Sans](rust/web/fonts/rethink-LICENSE.txt) is bundled under the SIL Open Font License.

## Citation

```bibtex
@article{ting2026heuristics,
  author        = {{Ting}, Yuan-Sen},
  title         = {Heuristics Written by Language Models Rival Foundation Models for Galaxy Morphology},
  journal       = {arXiv e-prints},
  year          = {2026},
  eprint        = {2612.48790},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.GA}
}
```
