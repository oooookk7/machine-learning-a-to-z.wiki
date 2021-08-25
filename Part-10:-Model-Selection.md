## What is [Model Selection](https://en.wikipedia.org/wiki/Model_selection)?

It is the process of selecting one final ML model from among a collection of candidate machine learning models for a training dataset which addresses the original problem statement (e.g. business or problem which the model aims to solve).

**[Model selection](https://machinelearningmastery.com/a-gentle-introduction-to-model-selection-for-machine-learning/)** evaluates or assess candidate models in order to choose the best one, and **Model assessment** happens after where it evaluates how well it is expected to perform in general.

## [k-fold Cross Validation](https://machinelearningmastery.com/k-fold-cross-validation/) and [Grid search](https://en.wikipedia.org/wiki/Hyperparameter_optimization)

See related notebook `10/k-fold_and_grid-search.ipynb`.

Note that k-fold is different from its extension, the [Stratified k-fold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html),

<img src="https://miro.medium.com/max/562/0*QKJTHrcriSx2ZNYr.png" width="400" height="auto" />

(Source: [Z² Little, 2020](https://xzz201920.medium.com/stratifiedkfold-v-s-kfold-v-s-stratifiedshufflesplit-ffcae5bfdf))

Instead of a single fold as the test dataset, it takes samples from each fold to set as parts of the test data. It only and always shuffles data **1 time** before splitting.

Or the [Stratified shuffle split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html?highlight=stratifiedshufflesplit)

<img src="https://miro.medium.com/max/1166/0*aTMi1QU2F5eimluf.png" width="400" height="auto" />

(Source: [Z² Little, 2020](https://xzz201920.medium.com/stratifiedkfold-v-s-kfold-v-s-stratifiedshufflesplit-ffcae5bfdf))

In shuffle split, the data is shuffled **every time** and then split, meaning that the test sets may overlap between the splits.

## [Akaike information criterion (AIC)](https://en.wikipedia.org/wiki/Akaike_information_criterion) and [Bayesian information criterion (BIC)](https://en.wikipedia.org/wiki/Bayesian_information_criterion)

See related notebook for simple application `10/aic_and_bic.ipynb`.

## [XGBoost](https://xgboost.readthedocs.io/)

See related notebook `10/xg_boost-classifier.ipynb` (for classifier) and `10/xg_boost-regressor.ipynb` (for regressor).