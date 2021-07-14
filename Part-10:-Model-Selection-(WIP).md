## What is [Model Selection](https://en.wikipedia.org/wiki/Model_selection)?

It is the process of selecting one final ML model from among a collection of candidate machine learning models for a training dataset which addresses the original problem statement (e.g. business or problem which the model aims to solve).

**[Model selection](https://machinelearningmastery.com/a-gentle-introduction-to-model-selection-for-machine-learning/)** evaluates or assess candidate models in order to choose the best one, and **Model assessment** happens after where it evaluates how well it is expected to perform in general.

### Model Selection Techniques

The best approach requires "sufficient" data depending on the complexity of the problem.

In the ideal situation, the dataset would be split into training, validation, and test sets. These models would be fitted based on the training set, then evaluated and selected based on the validation set. After that, the performance of the final model is reported based on the test set.

#### Probabilistic Measures

Involves analytically scoring a candidate model using both its performance on the training dataset and the complexity of the model.

It is known that training error is optimistic 

It is known that training error is optimistically biased, and therefore is not a good basis for choosing a model. The performance can be penalized based on how optimistic the training error is believed to be. This is typically achieved using algorithm-specific methods, often linear, that penalize the score based on the complexity of the model.

Historically various ‘information criteria’ have been proposed that attempt to correct for the bias of maximum likelihood by the addition of a penalty term to compensate for the over-fitting of more complex models.




hoose a model via in-sample error and complexity.


Probabilistic Measures
Probabilistic measures involve analytically scoring a candidate model using both its performance on the training dataset and the complexity of the model.

It is known that training error is optimistically biased, and therefore is not a good basis for choosing a model. The performance can be penalized based on how optimistic the training error is believed to be. This is typically achieved using algorithm-specific methods, often linear, that penalize the score based on the complexity of the model.

Historically various ‘information criteria’ have been proposed that attempt to correct for the bias of maximum likelihood by the addition of a penalty term to compensate for the over-fitting of more complex models.

– Page 33, Pattern Recognition and Machine Learning, 2006.

A model with fewer parameters is less complex, and because of this, is preferred because it is likely to generalize better on average.

Four commonly used probabilistic model selection measures include:

Akaike Information Criterion (AIC).
Bayesian Information Criterion (BIC).
Minimum Description Length (MDL).
Structural Risk Minimization (SRM).
Probabilistic measures are appropriate when using simpler linear models like linear regression or logistic regression where the calculating of model complexity penalty (e.g. in sample bias) is known and tractable.

Resampling Methods

Resampling Methods: Choose a model via estimated out-of-sample error.
Let’s take a closer look at each in turn.

Resampling methods seek to estimate the performance of a model (or more precisely, the model development process) on out-of-sample data.

This is achieved by splitting the training dataset into sub train and test sets, fitting a model on the sub train set, and evaluating it on the test set. This process may then be repeated multiple times and the mean performance across each trial is reported.

It is a type of Monte Carlo estimate of model performance on out-of-sample data, although each trial is not strictly independent as depending on the resampling method chosen, the same data may appear multiple times in different training datasets, or test datasets.

Three common resampling model selection methods include:

Random train/test splits.
Cross-Validation (k-fold, LOOCV, etc.).
Bootstrap.
Most of the time probabilistic measures (described in the previous section) are not available, therefore resampling methods are used.

By far the most popular is the cross-validation family of methods that includes many subtypes.

Probably the simplest and most widely used method for estimating prediction error is cross-validation.

— Page 241, The Elements of Statistical Learning: Data Mining, Inference, and Prediction, 2017.

An example is the widely used k-fold cross-validation that splits the training dataset into k folds where each example appears in a test set only once.

Another is the leave one out (LOOCV) where the test set is comprised of a single sample and each sample is given an opportunity to be the test set, requiring N (the number of samples in the training set) models to be constructed and evaluated.

## [k-fold Cross Validation](https://machinelearningmastery.com/k-fold-cross-validation/)

<img src="https://miro.medium.com/max/1400/1*jV0KAk3OgKlY1tI_7FFKQw.png" width="500" height="auto" />

(Source: [Rukshan Pramoditha, 2020](https://towardsdatascience.com/k-fold-cross-validation-explained-in-plain-english-659e33c0bc0))

For example, in the training data,

> Sample data `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]`
>
> - Fold1: `[0.5, 0.2]`
> - Fold2: `[0.1, 0.3]`
> - Fold3: `[0.4, 0.6]`

The configuration becomes like this,

> - (Iteration 1) **Model (param 1)**: Trained on Fold1 + Fold2, Tested on Fold3
> - (Iteration 2) **Model (param 2)**: Trained on Fold2 + Fold3, Tested on Fold1
> - (Iteration 3) **Model (param 3)**: Trained on Fold1 + Fold3, Tested on Fold2



<img src="https://miro.medium.com/max/2000/1*aNizO4C0Ub3JsItCgz0TIA.png" width="800" height="auto" />

(Source: [Rukshan Pramoditha, 2020](https://towardsdatascience.com/k-fold-cross-validation-explained-in-plain-english-659e33c0bc0))

To give an insight of the process (from [machinelearningmastery.com](https://machinelearningmastery.com/k-fold-cross-validation/)), 

> 1. Shuffle the dataset randomly.
> 2. Split the dataset into `k` groups
> 3. For each unique group:
>    1. Take the group as a hold out or test data set
>    2. Take the remaining groups as a training data set
>    3. Fit a model on the training set and evaluate it on the test set
>    4. Retain the evaluation score and discard the model
> 4. Summarize the skill of the model using the sample of model evaluation scores


https://towardsdatascience.com/k-fold-cross-validation-explained-in-plain-english-659e33c0bc0


## Grid search

...

## Lasso

https://scikit-learn.org/stable/auto_examples/linear_model/plot_lasso_model_selection.html