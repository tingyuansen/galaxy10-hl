# Tables

These tables hold the numbers of the paper.

| Paper | Table |
| --- | --- |
| Table 1, Section 3.1 | [features.csv](features.csv) lists the 256 features in the order of their selection, with the family and the definition of each. |
| Section 2.3 | [training_head.csv](training_head.csv) compares the linear probe of GZ Evo Large with a head that has one hidden layer. |
| Section 3.1 | [training_grid.csv](training_grid.csv) gives the accuracy on images that are enlarged by a quarter, for a grid that scales with the galaxy and for a fixed grid. [training_selection.csv](training_selection.csv) gives the scores with the first 16, 64 and 256 features of the selection and with all 5,496. |
| Section 3.3 | [training.csv](training.csv) gives the classifier and its versions with one part removed. |
| Figure 4, Section 4.1 | [test.csv](test.csv), rows with `all` galaxies. |
| Figure 5, Section 4.2 | [test.csv](test.csv), rows with `four-band` galaxies. |
| Figure 6, Section 4.3 | [test_questions.csv](test_questions.csv) gives the balanced accuracy on each question of the tree. |
| Section 4.4 | [test_comparison.csv](test_comparison.csv) compares the choices of the classifier and of GZ Evo Large. |
| Figure 8, Section 4.5 | [test.csv](test.csv) and [sizes.csv](sizes.csv), which gives the number of fitted values. [training_same_choice.csv](training_same_choice.csv) compares the classifier with the full design. |
| Section 5.1 | [training.csv](training.csv), systems `classical_indices_random_forest` and `features_alone_random_forest`. |
| Section 5.3 | [training.csv](training.csv), systems `features_alone_linear_probe`, `gz_evo_large` and `gz_evo_large_with_votes_and_tree`. [test_comparison.csv](test_comparison.csv) gives the share of the test galaxies whose class has an example among the labels. |
| Table 2 | [test.csv](test.csv) and [sizes.csv](sizes.csv). |

## Scores

The tables that start with `test` give scores on the test set. Each is the
mean of 20 draws of the labelled galaxies. The columns `lowest` and
`highest` give the range over the draws. The `all` rows use the 2,068 galaxies
of the test set. The `four-band` rows use the 948 of them that AION-1 can read.

The tables that start with `training` give scores on galaxies of the training
set outside the labelled draw.

The accuracies are fractions. The cross-entropy uses the natural logarithm.
The rows of a network give its linear probe. In [sizes.csv](sizes.csv) the
number for `more_targets` and those of the networks are rounded.
