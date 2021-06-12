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

We require the hypothesis function to be in this range <img src="https://latex.codecogs.com/svg.latex?\large\color{White}0 \leq H_{\theta}(x_i) \leq 1" />.<br>

Therefore to achieve that, we use the [Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function) where it is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(a) = \frac{1}{1 + e^{-a}}" /><br>

Plugging it into the linear regression equation where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i = {\beta}_0 + {\beta}_1 x_{(i,1)} + ... + {\beta}_p x_{(i,p)} = \mathbf{w}^T \cdot \mathbf{x}_i" /><br>

Becomes the hypothesis function,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}h_{\beta}(x_i) = \frac{1}{1 + e^{-(\mathbf{w}^T \cdot \mathbf{x}_i)}}" /><br>

- Classification (One-for-all - multi. For 2 states is `0.5` boundary).

- Maximum likelihood estimate for finding the weights.

For the hypothesis function to classify between the 2 states `0` or `1`, there ought to be a decision boundary of `0.5`, for example (see graph below),

<img src="https://miro.medium.com/max/990/1*2Vsum532aNQX9TgR7_rAzQ.png" width="350" height="auto" />

(Source: [Ayush Pant, 2019](https://towardsdatascience.com/introduction-to-logistic-regression-66248243c148) - _Decision boundary at `0.5`_)

<img src="https://upload.wikimedia.org/wikipedia/commons/thumb/5/55/Binomial_distribution_cdf.svg/1920px-Binomial_distribution_cdf.svg.png" width="350" height="auto" />

(Source: [Tayste, 2008](https://en.wikipedia.org/wiki/Binomial_distribution) - _Binomial CDF distribution_)

Notice how its distribution closely relates to a [Binomial CDF](https://en.wikipedia.org/wiki/Binomial_distribution), hence the .

#### Cost function

And because it is a regression model, we require to optimize the values accordingly to its cost function, where the cost function for the linear regression is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}J({\beta}_0 , {\beta}_1 ) = \frac{1}{2m} \sum_{i=1}^{m} (h_\beta (x^i)-y^i)^2" /><br>

Which in the logistic regression, when being worked out it becomes,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}Cost(h_{\beta}(x_i), y_i) = \begin{cases}-log(h_{\beta}(x_i)), &y_i = 1 \\-log(1 - h_{\beta}(x_i)), &y_i = 0 \end{cases}" /><br>









## K-Nearest Neighbours (KNN)

...

## Support Vector Machine (SVM)

...

## Kernel SVM

...

## Naive Bayes 

...

## Decision Tree Classification

...

## Random Forest Classification

...