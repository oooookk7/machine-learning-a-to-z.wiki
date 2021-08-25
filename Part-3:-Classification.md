## What is Classification in ML?

<img src="https://datamahadev.com/wp-content/uploads/2020/09/Classification-in-Machine-Learning-datamahadev.com_-1024x590.jpeg" width="400" height="auto" />

(Source: [Aman Sharma, 2020](https://datamahadev.com/classification-algorithms-explained-in-30-minutes/))

Classification is the process of categorizing a given set of data into classes (e.g. targets, labels, or categories) which starts with predicting the classes based given the data points and can be performed on both structured or unstructured data, which starts. During prediction, it approximates the mapping function from the input variables to discrete output variables and hence identifies the classes (or categories) the new data set would fall into.

### Types Of Learners In Classification

- **Lazy Learners**: Simply stores the data without learning from it and only starts classifying data when it receives the test data. The classification is done using the most related data in the stored training data. It takes less time to learn and more time in classifying data (during prediction), hence taking more time to predict compared to eager learners. An example is K-Nearest Neighbour (KNN).

- **Eager Learners**: Starts learning from the training data upon receiving it and does not wait for the test data to start learning. It may take a longer time to learn but takes lesser time in classifying the data (during prediction). Examples are Decision Tree Classifier and Naive Bayes.

### Types of Classification Tasks

- **Binary Classification**: Tasks that have only 2 class labels with only 1 possible outcome.
    - Examples: Email spam detection (spam or not), conversion prediction (buy or not), or churn prediction (churn on not).
    - In a spam detection, it has "not spam" (normal state - `0`) and "spam" (abnormal state - `1`).
    - Common for the task to predict a [Bernoulli probability distribution](https://en.wikipedia.org/wiki/Bernoulli_trial).
    - Popular algorithms that can be used for such: Logistic Regression, KNN, SVM, Decision Tree Classifiers, Naive Bayes.

- **Multi-class Classification**: Tasks that have more than 2 class labels with only 1 possible outcome.
    - Examples: Face classification, animal species classification, predicting a sequence of words.
    - Number of class labels may be large on some problems (e.g. model may predict a photo belonging to thousands of faces in a face recognition system).
    - Common for the task to predict a [Multinoulli probability distribution](https://www.statlect.com/probability-distributions/multinoulli-distribution).
    - Popular algorithms that can be used for such: KNN, Decision Trees Classifier, Naive Bayes, Random Forest.

- **Multi-Label Classification**: Tasks that have more than 2 class labels with more than 1 possible outcome.
   - For example, a photo may have multiple objects in the scene and the model may predict the presence of multiple known objects such as "bicycle", "human", "cat", "apple", "bush" etc.
   - Essentially a model that makes multiple binary classification predictions.
   - Popular algorithms that can be used for such: Multi-label decision trees and random forest.

- **Imbalanced Classification**: Tasks where a number of examples in each class is unequally distributed.
   - Examples: Fraud detection, outlier detection, and medical diagnostic tests.
   - Think about fraud detection datasets commonly have a fraud rate of `~1–2%`, and this may skew the output result where if there's no fraud, the accuracy hits `100%`, but if there's a fraud, the accuracy hits close to `0%` due to the imbalanced data set.
   - Popular algorithms that can be used for such: [Random Undersampling](https://machinelearningmastery.com/random-oversampling-and-undersampling-for-imbalanced-classification) and [SMOTE Oversampling](https://machinelearningmastery.com/smote-oversampling-for-imbalanced-classification).

## [Logistic Regression](https://en.wikipedia.org/wiki/Logistic_regression)

<img src="https://res.cloudinary.com/dyd911kmh/image/upload/f_auto,q_auto:best/v1534281070/linear_vs_logistic_regression_edxw03.png" width="500" height="auto" />

(Source: [Avinash Navlani, 2019](https://www.datacamp.com/community/tutorials/understanding-logistic-regression-python))

It is used to predict the probability of a dependent variable which is dichotomous (a success or failure state). 

It is a modified version of linear regression, which cannot be used as a classification algorithm as its values ranging from infinity to negative infinity, and it returns a continuous value. 

These are the types of logistic regression classifications,

- **Binary or Binomial**: Dependent variable will only have 2 possible types of either `1` (success) or `0` (failure).
- **Multinomial**: Dependent variable can have 3 or more possible unordered types (e.g. "A", "B" or "C").
- **Ordinal**: Dependent variable can have 3 or more possible ordered types having a quantitative significance (e.g. "XS" < "S" < "M" < "L").

### Mathematic description

<img src="https://miro.medium.com/max/499/0*ENkZ5v28CDzuaoYU.png" width="450" height="auto" />

(Source: [Meet Nandu, 2019](https://blog.goodaudience.com/machine-learning-using-logistic-regression-in-python-with-code-ab3c7f5f3bed))

Logistic regression is essentially a modified version of linear regression. 

We require the hypothesis function to be in this range <img src="https://latex.codecogs.com/svg.latex?\large\color{White}0 \leq h_1(x_i) \leq 1" />.<br>

Therefore to achieve that, we use the [Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function) where it is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}g(a) = \frac{1}{1 + e^{-a}}" /><br>

Plugging it into the linear regression equation where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(\mathbf{x}_i) = {\beta}_0 + {\beta}_1 x_{(i,1)} + ... + {\beta}_p x_{(i,p)} = \mathbf{w}^T \cdot \mathbf{x}_i" /><br>

Becomes the hypothesis function,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}h_1(\mathbf{x}_i) = \frac{1}{1 + e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}" /><br>

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/maximum-likelihood.png" width="400" height="auto" />

(Source: [StatQuest with Josh Starmer, 2017](https://www.youtube.com/watch?v=XepXtl9YKwc) - _MLE for a seemingly normally distributed data where placing the mean to the center where most data points reside displays the highest "likelihood" value_)

To find the value of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}" />, we would utilize the [Maximum likelihood function (MLE)](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation), where the ideal goal is to find the maximum "likelihood" value possible of the parameter(s) value (e.g. standard deviation, weights). The first step is to make an explicit modeling assumption about the type of distribution the data is sampled from, and then set the parameters of the distribution to find the maximum "likelihood" possible value of the parameters. 

The likelihood function could be represented as a [Bernoulli distribution](https://en.wikipedia.org/wiki/Bernoulli_distribution) (is a [Binomial distribution](https://en.wikipedia.org/wiki/Binomial_distribution) with a special case where `n=1`) as such with parameters (in this case <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> represents the number of data points).

Given that,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = 1\ |\ \mathbf{x}_i; \mathbf{w}] = h_1(\mathbf{x}_i),\ \ P[Y_i = 0\ |\ \mathbf{x}_i; \mathbf{w}] = 1 - h_1(\mathbf{x}_i)" /><br>

Then, given that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" /> is the number of success (either `0` or `1` label), <img src="https://latex.codecogs.com/svg.latex?\large\color{White}h_1(\mathbf{x}_i)" /> is the probability, and there is only 1 trial,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y_i \sim Bin(y_i, 1, h_1(\mathbf{x}_i))" /><br>

Which gives the likelihood function as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}L(\mathbf{w}\ |\ \mathbf{x}_i, y_i\ \forall\ i \in [1, n]) = \prod_{i=1}^{n}(h_1(\mathbf{x}_i))^{y_i}(1 - h_1(\mathbf{x}_i))^{(1-y_i)}" /><br>

In short, we want to find the values of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}" /> that results in the maximum value of the likelihood function. This should result in finding an estimated <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{w}}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{L}" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{w}} = {argmax}_{(\mathbf{w})}(\hat{L}(\mathbf{w}\ |\ \mathbf{x}_i, y_i\ \forall\ i \in [1, n]))" /><br>

In some cases, we want to [regularize](https://en.wikipedia.org/wiki/Regularization_(mathematics)) the weights to find the optimal weight to prevent overfitting. To do so, we add a [regularization function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r(\mathbf{w})" /> to penalize large weights](https://web.stanford.edu/~jurafsky/slp3/5.pdf) where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{\mathbf{w}} = argmax_{(\mathbf{w})}(\hat{L}(\mathbf{w}\ |\ \mathbf{x}_i, y_i\ \forall\ i \in [1, n])) - r(\mathbf{w})" /><br>

For L2 type, there is the **[Ridge regression (L2)](https://en.wikipedia.org/wiki/Tikhonov_regularization)** where (for [dual problem](https://www.youtube.com/watch?v=4OifjG2kIJQ), read [here](https://jack.valmadre.net/notes/2014/09/03/ridge-regression-dual/)) where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}r(\mathbf{w}) = \lambda \sum_{j=0}^{p} {\beta}_j^2" /><br>

For L1 type, there is the **[Lasso regression (L1)](https://en.wikipedia.org/wiki/Lasso_(statistics))** where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}r(\mathbf{w}) = \lambda \sum_{j=0}^{p} |{\beta}_j|" /><br>

For Elasticnet, [it is a combination of L1 and L2](https://machinelearningmastery.com/elastic-net-regression-in-python) where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}r(\mathbf{w}) = \lambda \sum_{j=0}^{p} |{\beta}_j| + (1 - \lambda)\sum_{j=0}^{p} {\beta}_j^2" /><br>

1. L1 regularization is more complex as the derivative of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}|\beta|"/> is non-continuous at `0`.
2. L2 preferes weight vectors with many small weights, L1 prefers sparse solutions with some larger weights but many more weights set to `0`.
3. L1 regularization leads to much sparser weight vectors and far fewer features.

Imagine the scenario of deducting the weight each time the cost function attempts to find the optimal max weights.

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/L1-L2-weight.png" width="500" height="auto" />

(Source: [Machine Learning & My Music, 2019](https://www.youtube.com/watch?v=QNxNCgtWSaY))

For finding the optimized <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\lambda" />, read [here](https://developers.google.com/machine-learning/crash-course/regularization-for-simplicity/lambda).

#### Decision boundary

<img src="https://miro.medium.com/max/990/1*2Vsum532aNQX9TgR7_rAzQ.png" width="350" height="auto" />

(Source: [Ayush Pant, 2019](https://towardsdatascience.com/introduction-to-logistic-regression-66248243c148) - _Decision boundary at `0.5`_)

For the hypothesis function to classify between the 2 states `0` or `1`, there ought to be a decision boundary of `0.5`.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i =\begin{cases}1 & h_1(\mathbf{x}_i) \geq 0.5 \\0 & h_1(\mathbf{x}_i) < 0.5 \end{cases}" /><br>

<img src="https://s3-us-west-2.amazonaws.com/courses-images/wp-content/uploads/sites/132/2016/04/21214509/Screen-Shot-2015-06-15-at-2.58.18-PM.png" width="300" height="auto" />

(Source: [lumenlearning.com, n.d.](https://courses.lumenlearning.com/introstats1/chapter/the-exponential-distribution/) - _Example of PDF from origin to determine probability_)

Given that it is a continuous variable, starting from the origin, the calculation of the probability works like that for the binary classifier,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = 0] = \frac{e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}{1 + e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = 1] = 1 - \frac{e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}{1 + e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}} = \frac{1}{1 + e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}" /><br>

See how <img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = 1]" /> results in the hypothesis function, which is used to determine if the outcome is class `1` (and not means class `0`).

#### [Multiclass classification](https://en.wikipedia.org/wiki/Multiclass_classification)

As logistic regression at its core is a binary classifier, combinations of this binary classifier are required to handle multi-class cases.

One of them is the **One-vs-Rest (OVR) method** where a class would be compared against the rest where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = m] = q_m \times \frac{e^{-g_m(\mathbf{x}_i)}}{1 + \sum_{k=1}^{K} e^{-g_k(\mathbf{x}_i)}}" /><br>

This attempts to find the probability for class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> for the given <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}_i" /> data point.

- There will be <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> number of classes and the new data point will be classified under the class with the highest vote (or percentage).
- An extra weight specific for each class is <img src="https://latex.codecogs.com/svg.latex?\large\color{White}q_m" /> to adjust the percentage for cases where more data points might be larger in some class (imbalance).
- For each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" />, its hypothesis function is <img src="https://latex.codecogs.com/svg.latex?\large\color{White}g_m(\mathbf{x}_i)" />.

Using an example of Red, Blue, Green classes, this should create the following combinations,

- Probability of Red: Red vs (Blue and Green)
- Probability of Blue: Blue vs (Red and Green)
- Probability of Green: Green vs (Blue and Red)

To classify the data point to the class, the class with the highest vote (or probability) is chosen.

Another is the **One-vs-One (OVO) method** where each class is compared against a combination.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[Y_i = m | m, k] = q_m \times \frac{e^{-g_m(\mathbf{x}_i)}}{1 + e^{-g_m(\mathbf{x}_i)} + e^{-g_k(\mathbf{x}_i)}}" /><br> 

Using an example of Red, Blue, Green and Yellow classes, this should create the following combinations,

- Red vs Blue
- Red vs Green
- Red vs Yellow
- Blue vs Yellow
- Blue vs Green
- Green vs Yellow

Hence to classify the data point, choose the highest probability of either,

- Probability of Red: (Red vs Blue) or (Red vs Green)
- Probability of Blue: Inverse(Red vs Blue) or (Blue vs Green)
- Probability of Green: Inverse(Red vs Green) or Inverse(Blue vs Green)

#### Cost function

And because it is a regression model, we need to optimize the values accordingly to its cost function, where the cost function for the linear regression is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}J(\mathbf{w}) = \frac{1}{2m} \sum_{i=1}^{m} (h_1(\mathbf{x}_i)-y_i)^2" /><br>

<img src="https://miro.medium.com/max/1134/1*gAsyT-YdsQZUMF81NTZQdQ.png" width="300" height="auto" /> 
<img src="https://miro.medium.com/max/1112/1*2QLAi8r4BWFZ4AC6aQLzbA.png" width="300" height="auto" /> 

(Source: [Ayush Pant, 2019](https://towardsdatascience.com/introduction-to-logistic-regression-66248243c148) - _To interpret this, for `y=0` case, its related hypothesis function returning closer to `1` would mean minimal errors, and closer `0` means a huge room of errors. This is similar conversely for `y=1`._)

Which in the logistic regression, when being worked out it becomes,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}J(h_1(\mathbf{x}_i), y_i) = \begin{cases}-log(h_1(\mathbf{x}_i)), &y_i = 1 \\-log(1 - h_1(\mathbf{x}_i)), &y_i = 0 \end{cases}" /><br>

Example algorithms that implement such are [Gradient descent algorithm](https://en.wikipedia.org/wiki/Gradient_descent) or [Newton-CG algorithm](https://link.springer.com/article/10.1007/s10107-019-01362-7).

## [K-Nearest Neighbours (KNN)](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)

<img src="https://www.fromthegenesis.com/wp-content/uploads/2018/09/K_NN_Ad.jpg" width="300" height="auto" />

(Source: [fromthegenesis.com, 2018](https://www.fromthegenesis.com/pros-and-cons-of-k-nearest-neighbors/))

K-Nearest Neighbour (KNN) is one of the simplest ML algorithms which assumes the similarity between new data points with the most similar available categories nearest to it. It's a [non-parametric algorithm](https://machinelearningmastery.com/parametric-and-nonparametric-machine-learning-algorithms), which means it does not make any assumption on the underlying data and is a [lazy learner algorithm](https://en.wikipedia.org/wiki/Lazy_learning) since it only starts learning from the training set once a new data point is received.

The drawback of using this algorithm is due to its computation time taken to classify new data points.

### Algorithmic description

<img src="http://res.cloudinary.com/dyd911kmh/image/upload/f_auto,q_auto:best/v1531424125/KNN_final1_ibdm8a.png" width="400" height="auto" />

(Source: [Avinash Navlani, 2018](https://www.datacamp.com/community/tutorials/k-nearest-neighbor-classification-scikit-learn))

In summary, the algorithm works like this,

1. Using a distance algorithm, calculate all the distances between the new point to the other points.
2. Re-order all the data points and their distance starting from the smallest to the largest distance.
3. Depending on the algorithm used,
    - For the **1-nearest neighbor** classifier, select the first data point from order.
         - Sort the new data point's class from the first data point's class.
    - For the **weighted nearest neighbour** classifier, select first <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" /> data points.
         - Sort the new data point's class based on the majority voted class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" />.

For the weighted algorithm for determining the percentage of votes for each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" />, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}c(m) = \sum_{i=1}^{k} w_j(\mathbf{x}_i)\ I(\mathbf{x}_i, m)" />

- The weight algorithm <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_j(\mathbf{x}_i)" />, depending on the type of mechanism, can be uniform where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\frac{1}{k}" /> or a result based on the distance from the data point to the new data point.
- The <img src="https://latex.codecogs.com/svg.latex?\large\color{White}I(\mathbf{x}_i, m)" /> determines if the data point belongs to class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> which returns `0` or `1`.

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/distance-formula.png" width="300" height="auto" />

(Source: [Maarten Grootendorst, 2021](https://towardsdatascience.com/9-distance-measures-in-data-science-918109d069fa))

For the distance algorithm, the [Euclidean distance](https://en.wikipedia.org/wiki/Euclidean_distance) is commonly used (for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p" /> dimensions and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i \neq j" />) where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(\mathbf{x}_i, \mathbf{x}_j) = \sqrt[2]{(x_{(i,1)} - x_{j(j,1)})^2 + ... + (x_{(i,p)} - x_{(j,p)})^2}" /><br>

Another algorithm is [Minkowski distance](https://en.wikipedia.org/wiki/Minkowski_distance), which is a generalized format of the Euclidean distance and the [Manhattan distance](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_506)

Where the Manhattan distance is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(\mathbf{x}_i, \mathbf{x}_j) = \sum_{k=1}^{p} |x_{(i,k)} - x_{(j,k)}|" />

And the Minkowski distance is basically (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}r" /> is `1` or `2` generally),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(\mathbf{x}_i, \mathbf{x}_j) = (\sum_{k=1}^{p} |x_{(i,k)} - x_{(j,k)}|^r)^{\frac{1}{r}}" />


## Support Vector Machine (SVM)

SVM determines the classes if the data point is `>= 1` (upper decision boundary) or (`<= -1`) (lower decision boundary). This has been [covered here](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-2:-Regression#support-vector-regression-svr).

For multi-class versions, read the multinomial section for OVO and OVR as the same methodologies apply.

## [Naive Bayes](https://en.wikipedia.org/wiki/Naive_Bayes_classifier)

<img src="https://www.machinelearningplus.com/wp-content/uploads/2018/11/05_Naive_bayes_example_new.png" width="400" height="auto" />

(Source: [Selva Prabhakaran, 2018](https://www.machinelearningplus.com/how-naive-bayes-algorithm-works-with-example-and-full-code/))

Naive Bayes classifier is a simple probabilistic classifier based on applying [Bayes theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem). Data sets for each class are fitted into a normal distribution, which would be used later for predictions.

### Mathematical description

Like the Bayes theorem where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P[A|B] = \frac{P[A] \times P[B|A]}{P[B]}" /><br>

In summary, the probability can be described in words as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}posterior = \frac{prior \times likelihood}{evidence}" /><br>

Bayes’ theorem states the following relationship, given class variable <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_m" /> for class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> and dependent features (<img src="https://latex.codecogs.com/svg.latex?\large\color{White}p"/> dimensions) vector <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f_1, ..., f_p" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(y_m | f_1, ..., f_p) = \frac{P(y_m) \times P(f_1, ..., f_p | y_m)}{P(f_1, ..., f_p)} = \frac{P(y_m) \times \prod_{i=1}^{p} P(f_i | y_m)}{P(f_1, ..., f_p)}" /><br>

Since <img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(f_1, ..., f_p)" /> is a constant given the input, we can approximate to get the following classification rule,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(y_m | f_1, ..., f_p) \propto P(y_m) \times \prod_{i=1}^{p} P(f_i | y_m)" /><br>

This leads to the [Maximum a posterior (MAP) estimation](https://en.wikipedia.org/wiki/Maximum_a_posteriori_estimation) to find the approximate <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{y}_m" /> for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_m" /> (for each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" />) such that,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{y}_m = argmax_{(y)}(P(y_m) \times \prod_{i=1}^{p} P(f_i | y_m))" /><br>

#### Gaussian naïve distribution

<img src="https://image.slidesharecdn.com/patternrecognitionbinoy-05-naivebayesclassifier-160317135724/95/pattern-recognition-binoy-05naive-bayes-classifier-7-638.jpg?cb=1458223134" width="450" height="auto" />

(Source: [@108kaushik, 2016](https://www.slideshare.net/108kaushik/pattern-recognition-binoy-05naive-bayes-classifier))

The formula for the gaussian distribution is that for each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> and its feature <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f_p" />, it would have its own gaussian distribution with variance <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\sigma}_{(m,p)}^2" /> and mean <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\mu}_{(m,p)}" />.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(f_p = x_{(i,p)} | y_m) = \frac{1}{\sqrt[2]{2 \pi \mathbf{\sigma}_{(m,p)}^2}} e^{-\frac{(x_{(i,p)} - \mathbf{\mu}_{(m,p)})^2}{2\mathbf{\sigma}_{(m,p)}^2}}" /><br>

This is useful for features that have continuous variables such as weight, height.

#### Multinomial naïve distribution

<img src="https://miro.medium.com/max/1678/1*5rfv9c70use7jv1oguonaA.png" width="600" height="auto" />

(Source: [Syed Sadat Nazrul, 2018](https://towardsdatascience.com/multinomial-naive-bayes-classifier-for-text-analysis-python-8dd6825ece67))

The formula for multinomial distribution is is that for each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> and its feature <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f_p" />, it would have its own multinomial distribution.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(f_1 = x_{(i,1)}, ..., f_p = x_{(i,p)} | y_m) = \frac{(\sum_{k=1}^{K} x_{(i,k)})!}{\prod_{k=1}^{K} x_{(i,k)}!} \times \prod_{k=1}^{K} P(f_k|y_m)^{x_{(i,k)}}" />

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> the total number of features. This is useful for features that have countable discrete variables such as the number of boys and girls in a team.

#### Bernoulli naïve Bayes

<img src="http://ainotes.agateteam.org/wp-content/uploads/2020/07/Bernoulli-distribution-1.png" width="400" height="auto" />

(Source: [THEAGATETEAM, 2020](http://ainotes.agateteam.org/index.php/2020/07/03/bernoulli-naive-bayes-classifier/))

The formula for bernoulli distribution is is that for each class <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> and its feature <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f_p" />, it would have its own bernoulli distribution.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}P(f_p = x_{(i,p)} | y_m) = P(f_p | y_m) x_{(i,p)} + (1 - P(f_p | y_m)) (1 - x_{(i,p)})" /><br>

This is useful for features that have boolean variables such as yes/no or success/failure.

## Decision Tree Classification

Similar to the [Decision Tree Regression](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-2:-Regression#decision-tree-regression) algorithmic steps except for the difference in metrics and algorithm used.

### CART Algorithm

For the CART algorithm, it uses the [Gini's Impurity](https://victorzhou.com/blog/gini-impurity/) metric to determine the split and its branches (uses [Eucleadian distance](https://en.wikipedia.org/wiki/Euclidean_distance) to calculuate distance).

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}min_{(S_L,S_R \subset B)}\{1 - \left [ w_{S_L} \left( \sum_{i=1}^{N_{S_L}} \sum_{c_k \in S_L} P(c_k | S_L)(1-P(c_k | S_L)) \right ) + w_{S_R} \left (\sum_{j=(N_{S_L} + 1)}^{N_{B}}  \sum_{c_k \in S_R} P(c_k | S_R)(1-P(c_k | S_R))\right) \right ]\}" /><br>

In summary, it attempts to find the minimum Gini impurity, where the lesser the amount, the less variance in the branch's data set. The final (or terminal) node should be the class label to which the new data point would be classified.

- The sets of data points are <img src="https://latex.codecogs.com/svg.latex?\large\color{White}B" /> which represents the total in the current branch (or node), and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}S_L" /> (left) and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}S_R" /> (right) the total in the partitions.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}c_k" /> represents a class in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}B" />.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N_{B}" /> represents the total number of data points in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}B" /> (same for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N_{S_L}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N_{S_R}" /> respectively).
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_{S_L}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_{S_R}" /> represents their weighted component respectively, where it is the proprotion of the left and right split (e.g. weighted number of samples in each partition over the number of samples in the node).

### [ID3 algorithm](https://en.wikipedia.org/wiki/ID3_algorithm) 

<img src="https://miro.medium.com/max/1400/1*i7cfMirN2WpaJhYZa1a1Mg.png" width="400" height="auto" />

<img src="https://miro.medium.com/max/1400/1*DsjX_bHYWn21Z0VIPjxnbw.png" width="400" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/understanding-entropy-the-golden-measurement-of-machine-learning-4ea97c663dc3))

Entropy is the measure of disorder or uncertainty, for decision trees, the goal is to reduce entropy when determining branches in its split so that a more accurate prediction can be done. Information gain is the reduction in entropy or surprise by transforming a dataset.

<img src="https://miro.medium.com/max/1400/1*QHlNup_aBx81z1w6vcY9oQ.png" width="400" height="auto" />
<img src="https://miro.medium.com/max/1400/1*05UYaWGd-uTAX2DWJCVZZA.png" width="400" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/understanding-entropy-the-golden-measurement-of-machine-learning-4ea97c663dc3))

For the ID3 algorithm, it uses [Information Gain (IG)](https://victorzhou.com/blog/information-gain/) to determine the split and its branches (uses [Eucleadian distance](https://en.wikipedia.org/wiki/Euclidean_distance) to calculate distance). The one with the highest IG would be chosen to become the next branch to split from. 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}max_{(S_L,S_R \subset B)}\{ \sum_{k \subset B} P(c_k | B)log_2(P(c_k| B)) - \left [ \sum_{k \subset S_L} P(c_k|S_L)log_2(P(c_k|S_L)) + \sum_{k \subset S_R} P(c_k|S_R)log_2(P(c_k|S_R)) \right ] \}" /><br>

This calculates how much entropy has been removed by using IG (which is the result in the set). Similarly, the final (or terminal) node should be the class label to which the new data point would be classified.

### [Feature importance](https://towardsdatascience.com/the-mathematics-of-decision-trees-random-forest-and-feature-importance-in-scikit-learn-and-spark-f2861df67e3)

Feature importance is the decrease in node impurity weighted by the probability of reaching the node. The higher the value the more important the feature.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}im(f_p) = \frac{N(f_p)}{\sum_{f_k \subset T} N(f_k)}" /><br>

- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N(f_p)" /> calculates the number of splits for the feature.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f_k" /> represents the number of features in the training data set <img src="https://latex.codecogs.com/svg.latex?\large\color{White}T" />.

## Random Forest Classification

Similar to the [Random forest regression](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-2:-Regression#random-forest-regression) except the majority vote classifies the new data point.