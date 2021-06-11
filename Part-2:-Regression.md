## What is [Machine Learning (ML)](https://en.wikipedia.org/wiki/Machine_learning)?

<img src="https://upload.wikimedia.org/wikipedia/commons/thumb/f/fe/Fig-X_All_ML_as_a_subfield_of_AI.jpg/440px-Fig-X_All_ML_as_a_subfield_of_AI.jpg" width="300" height="auto" />

<img src="https://upload.wikimedia.org/wikipedia/commons/2/23/Fig-y_Part_of_ML_as_subfield_of_AI_or_AI_as_subfield_of_ML.jpg" width="300" height="auto" />

(Source: [@Yakoove, 2020](https://en.wikipedia.org/wiki/Machine_learning) - _ML seen as part of AI (left) and parts of ML only seen of AI (right) by some_)

In the previous notes, we did not cover the definition and what ML aims to achieve. It is the study of algorithms by the use of data or observations (known as samples used as "training data"), which its models use to make predictions or decisions without being explicitly programmed, finding underlying patterns hidden in our data that are nothing more than functions or decision boundaries.  

It's seen as a sub-field of [AI (Artificial Intelligence)](https://en.wikipedia.org/wiki/Artificial_intelligence), an intelligence demonstrated by machines that are without consciousness and emotionally displayed by humans and animals in natural intelligence.

[Deep Learning](https://en.wikipedia.org/wiki/Deep_learning) is part of a broader family of machine learning methods based on [ANN (Artificial Neural Networks)](https://en.wikipedia.org/wiki/Artificial_neural_networks) with [Representation learning](https://en.wikipedia.org/wiki/Representation_learning).

## Categorization in ML

### [Supervised learning](https://en.wikipedia.org/wiki/Supervised_learning)

<img src="https://miro.medium.com/max/4448/1*_YfYURermogYfTxYUEhXNA.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models learn from a labeled dataset that comes from some observations (e.g. images of animals, name of animals), and then are used to predict future events or classify. 

1. During training, **input data** which is a known training data set are provided alongside its corresponding **labels** (tied to the data set). The model would then be able to adjust parameters or weights of how it ought to identify any new unknown data set.
2. After training, when provided with **new unseen observations** (or test data set), it is able to make **predictions** (predicted output) about it.
3. It can be compared against [its expected intended output (e.g. ground truth label) and find errors in order to modify itself accordingly (e.g. via back-propagation)](https://towardsdatascience.com/back-propagation-simplified-218430e21ad0).

#### Types

- **[Classification](https://en.wikipedia.org/wiki/Statistical_classification)**: Problem when the output variable is a category (e.g. disease or no disease). Examples include the [SVM (Support Vector Machine)](https://en.wikipedia.org/wiki/Support-vector_machine), the [Random Forest Classification](https://en.wikipedia.org/wiki/Random_forest), and the [Naive Bayers Classifer](https://en.wikipedia.org/wiki/Naive_Bayes_classifier).

- **[Regression](https://en.wikipedia.org/wiki/Regression_analysis)**: Problem when the output variable is a real continuous value (e.g. stock price prediction). Examples include the [Linear Regression](https://en.wikipedia.org/wiki/Linear_regression), the [Random Forest Regression](https://en.wikipedia.org/wiki/Random_forest), and the [SVR (Support Vector Regression)](https://en.wikipedia.org/wiki/Support-vector_machine).

### [Non-Supervised learning](https://en.wikipedia.org/wiki/Unsupervised_learning)

<img src="https://miro.medium.com/max/4448/1*f3xba3IZ-8vwsyzhoTlpzw.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models unlike supervised learning are intended to explore the data and draw inferences from a dataset (that isn't labeled) to describe hidden structures, and not make the right predictions about the output.

1. Simply provide an **unlabelled dataset** and it will produce observational patterns like **groupings**.

#### Types

- **[Clustering](https://en.wikipedia.org/wiki/Cluster_analysis)**: Problem where you want to unveil the inherent groupings in the data (e.g. grouping animals based on characteristics like the length of its tail or its species). Examples include the [K-means clustering](https://en.wikipedia.org/wiki/K-means_clustering) and the [hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering).

- **[Association](https://en.wikipedia.org/wiki/Association_rule_learning)**: Rule learning where you want to discover association rules (e.g. people that buy a brand Y handbag buy a brand X shoe). Examples include the [Apriori algorithm](https://en.wikipedia.org/wiki/Apriori_algorithm) and the [Eclat algorithm](https://www.geeksforgeeks.org/ml-eclat-algorithm).

### [Reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning)

<img src="https://miro.medium.com/max/3646/1*e2CL8Al7syAh-Mc5OaMHwQ.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models' algorithms use estimated errors as rewards or penalties. If the error is big, the result is a high penalty and low reward. If the error is small, the result is a low penalty and high reward.  Trial and error search and delayed reward are the most relevant characteristics of reinforcement learning. It allows the automatic determination of the ideal behavior within a specific context in order to maximize the desired performance.  The reinforcement signal (known as the reward feedback) is required for the model to learn which action is best and to take next.

1. The **agent** (e.g. drone making a delivery, super Mario navigating a game) is the algorithm that makes the possible **actions** (e.g. running left or right, jumping high or low, crouching or standing still) it can take in its current **environment** (e.g. laws of physics, rules of society and its action and consequences, game rules).

2. The **interpreter** in the agent would take the agent's current state and action as input, and based on the **state** the agent finds itself in, a **reward** is the feedback returned that measures the success or failure of the agent's action (e.g. if Mario touches a coin, he wins a point). The agent then employs the policy (aka the strategy it uses) to determine the next action based on the current state. It maps the states to actions that promise the highest reward.

Examples include the [Monte Carlo algorithm](https://en.wikipedia.org/wiki/Monte_Carlo_method), and the [Q-learning algorithm](https://en.wikipedia.org/wiki/Q-learning).

### [Semi-Supervised learning](https://en.wikipedia.org/wiki/Semi-supervised_learning)

Models require only a small amount of labeled data with a large amount of unlabeled data during training. These algorithms falls between unsupervised learning and supervised learning, and are a special instance of [Weak supervision](https://en.wikipedia.org/wiki/Weak_supervision) (where noisy, limited, or imprecise sources are used to provide supervision signal for labeling large amounts of training data in a supervised learning setting).


### General idea of Equations

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}y = mx + b" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}y = m_1 x_1 + m_2 x_2 + ... + m_p x_p + m_0 x_0" /><br>

Above is are examples of the common equations written for regression.

- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> or <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m_p" /> (for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p \geq 1" />) represents the weight (or coefficients). It represents the strength of the relationship, and increasing the input influences the output, which conversely, decreasing weights to near zero means this input does not change the output.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> represents the dependent variable.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> or <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_p" /> (for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p \geq 1" />) represents the independent variable that derives the value of the dependent variable.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}b" /> or <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m_0 x_0" /> represents the bias (or intersection). It represents how far off our predictions are from real values. High bias allows algorithms to learn fast but makes it less flexible (as it results in over-fitting and lower predictive performance), low bias creates less assumptions about the form of the target function (which results in under-fitting).

## What is Regression in ML?

<img src="https://i.stack.imgur.com/5UKKs.png" width="450" height="auto" />

(Source: [@Pluviophile, 2020](https://stats.stackexchange.com/questions/450846/what-happens-when-we-introduce-more-variables-to-a-linear-regression-model) - _Example of independent and dependent variable_)

<img src="https://miro.medium.com/max/3720/1*04Yl1l3W0RnGc0APz0ErPQ.png" width="550" height="auto" />

(Source: [Mehmet Toprak, 2020](https://medium.com/@toprak.mhmt/logistic-regression-9ddcc3b6c55d) - _Example of independent and dependent variables in dataset_)

<img src="https://www.researchgate.net/profile/Kamaruzaman-Jusoff/publication/41846190/figure/tbl3/AS:651901213368325@1532436769340/Regression-results-for-independent-variable-against-dependent-variables.png" width="500" height="auto" />

(Source: [Kamaruzaman Jusoff, 2009](https://www.researchgate.net/figure/Regression-results-for-independent-variable-against-dependent-variables_tbl3_41846190) - _Example of independent and dependent variables in real-world research dataset_)

Regression analysis is the process of estimating the relationship between a dependent variable and an (or more than one) independent variable.  It can be utilized to access the strength of the relationship between variables and for modeling future relationship(s) between them. In other words, it means utilizing a function (from a selected family of functions) to the sample data set under [some error function](https://heartbeat.fritz.ai/5-regression-loss-functions-all-machine-learners-should-know-4fb140e9d4b0) (e.g. [Cost function](https://en.wikipedia.org/wiki/Loss_function)). It is one of the most basic tools used in the area of ML for prediction, and you can fit a function on the available data in an attempt to predict the outcome for future data points.

<img src="https://miro.medium.com/max/1400/1*x2cMaV5t46OKp56aoOt7tg.jpeg" width="450" height="auto" />
<img src="https://miro.medium.com/max/1400/1*g0TgDvCUAyNDMsmW7bRNfQ.jpeg" width="450" height="auto" />

(Source: [Aqeel Anwar, 2021](https://towardsdatascience.com/a-beginners-guide-to-regression-analysis-in-machine-learning-8a828b491bbf) - _Left the graph our minds attempt to estimate the number from by 2018, Right the actual data_)

For context (from the graph on the left), suppose we have a graph with data points from the year 2001 to 2013 for the total number of college graduates with master's degrees. Based on the underlying pattern, you can assume and estimate it around `2.0`-`2.1` million.

Now on the actual data (from the graph on the right), we see it actually goes to `2.0` million. In fact from the beginning, we could see that the number of graduates increases almost linearly with the year. Our mind is able to estimate that as this is a simpler problem of fitting a line to data, which process is known as [Regression analysis](https://en.wikipedia.org/wiki/Regression_analysis). Food for thought: What happens in the context of machines if this is a pattern that our minds could detect?

Fitting a function based on the available data can serve 2 purposes: Interpolation and Extrapolation.

### Interpolation

<img src="https://miro.medium.com/max/1400/1*4eVV0rx9n81pMOnEDW9Lqg.jpeg" width="450" height="auto" />
<img src="https://miro.medium.com/max/1400/1*4XIWpLQXdZgiUXsWtHuibg.jpeg" width="450" height="auto" />

(Source: [Aqeel Anwar, 2021](https://towardsdatascience.com/a-beginners-guide-to-regression-analysis-in-machine-learning-8a828b491bbf) - _Left shows the current data, Right shows the estimated line_)

Assume we have access to sparse data we know about the number of graduates for every 4 years (on the left), we want to estimate the number of graduates for all the missing years in-between. To do that, we can fit a line to the limited data points, which is the interpolation process.

In short, it is by using the function (the line we drew) to predict the value of a dependent variable for an independent variable in the midst of our data (e.g. in-between data points).

### Extrapolation

<img src="https://miro.medium.com/max/1400/1*x2cMaV5t46OKp56aoOt7tg.jpeg" width="450" height="auto" />
<img src="https://miro.medium.com/max/1400/1*ee_S3W1O36MfwXBYO_uH5Q.png" width="450" height="auto" />

(Source: [Aqeel Anwar, 2021](https://towardsdatascience.com/a-beginners-guide-to-regression-analysis-in-machine-learning-8a828b491bbf) - _Left shows the current data, Right shows the estimated line_)

Assume we have access to limited data from the year 2001 to 2012, and we want to predict the number of graduates from 2013 to 2018. Since the number of graduates increases almost linearly with each year, it would make sense to fit a line to the dataset to assume the prediction. Then based on the actual dataset, we can see that the prediction is very close.

In short, it is by using the function (the line we drew) to predict the value of a dependent variable for an independent variable that is outside the range of our data (e.g. beyond all possible data points).

## [Simple linear regression](https://en.wikipedia.org/wiki/Simple_linear_regression)

<img src="https://www.spss-tutorials.com/img/simple-linear-regression-scatter-conditional-prediction.png" width="400" height="auto" />

(Source: [Ruben Geert van den Berg, n.d.](https://www.spss-tutorials.com/simple-linear-regression/))

It is a linear regression model used to estimate and establish a statistical relationship between the two quantitative variables (with one independent variable <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> and dependent variable <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" />), and find a linear function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x)" /> (a non-vertical straight line) to predict as accurate as possible the dependent variable values as a function of the independent variable.

### Mathematical description

This is the model function where we expect to start drawing our line from,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x_i) = {\beta}_0 + {\beta}_1 x_i" /><br>

- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x_i)" /> is the estimated (or predicted) value against the actual value <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" />.
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\beta}_0" /> is the intercept (aka the predicted value of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> when <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x=0" />).
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\beta}_1" /> is the regression coefficient (e.g. how much we expect <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> to change as <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> increases).
- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_i" /> is the independent variable at point <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i" />.

However, because not all data points would fit, this would be the representation of the actual function of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" />,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i = f(x_i) + {\epsilon}_i" /><br>

- <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\epsilon}_i" /> is the error of the estimate at point <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i" /> (e.g. how much variation there is in our estimate of the regression coefficient). This is also known as the [residual](https://en.wikipedia.org/wiki/Errors_and_residuals).

Re-arranging it to make <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\epsilon}_i" /> the subject gives,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\epsilon}_i = y_i - {\beta}_0 - {\beta}_1 x_i" /><br>

We want to find the minimum total residual error, and to achieve that we use the [Least squares](https://en.wikipedia.org/wiki/Ordinary_least_squares) approach, where we want to find <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q_{min}({\beta}_0, {\beta}_1)" /> such that for all <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> data rows,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q({\beta}_0, {\beta}_1) = \sum_{i=1}^{n} {\epsilon}_i^2 = \sum_{i=1}^{n} (y_i - {\beta}_0 - {\beta}_1 x_i)^2" />

Let <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{{\beta}_0}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{{\beta}_1}" /> be estimated values of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\beta}_0" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\beta}_1" />. Finding these values would help us find <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q_{min}({\beta}_0, {\beta}_1)" />. 

The mean for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> are <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\bar{y} = \frac{1}{n} \sum_{i=1}^{n} y_i" /> respectively.

This leads us to the following formulas to derive the coefficients where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{{\beta}_0} = \bar{y} - \hat{{\beta}_1} \bar{x}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\hat{{\beta}_1} = \sum_{i=1}^{n} \frac{(y_i - \bar{y})}{(x_i - \bar{x})}" />

## [Multiple linear regression](http://mezeylab.cb.bscb.cornell.edu/labmembers/documents/supplement%205%20-%20multiple%20regression.pdf)

<img src="https://i.stack.imgur.com/O5036.png" width="350" height="auto" />

(Source: [matan, 2021](https://stackoverflow.com/questions/66098443/how-to-plot-3d-linear-regression))

It is similar to the Simple linear regression model except with <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p" /> independent variables from  <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_{(i,1)}" /> to <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_{(i,p)}" />.

### Mathematical description

For the case of multiple variables, we are going to denote them in matrix form, where the representation of the actual function is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{y} = \mathbf{\beta} \cdot \mathbf{X} + \mathbf{\epsilon}" /><br>

Where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{y} = \begin{bmatrix}y_1\\ ...\\ y_i\\ \end{bmatrix}, \mathbf{\beta} = \begin{bmatrix}{\beta}_1\\ ...\\ {\beta}_p\\ \end{bmatrix}, \mathbf{\epsilon} = \begin{bmatrix}{\epsilon}_1\\ ...\\ {\epsilon}_i\\ \end{epsilon}, \mathbf{X} =\begin{bmatrix}1 & x_{(1,1)} & ... & x_{(1,p)}\\ ... & ... & ... & ...\\ 1 & x_{(i,1)} & ... & x_{(i,p)}\end{bmatrix}" /><br>

Still using the Least-squares approach, we derive the following,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}Q({\beta}_0, ..., {\beta}_n) = \sum_{i=1}^{n} {\epsilon}^2 = {\epsilon}^{T} \cdot {\epsilon} = (\mathbf{y} - \mathbf{\beta} \cdot \mathbf{X})^{T} \cdot (\mathbf{y} - \mathbf{\beta} \cdot \mathbf{X})" /><br>

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/least-squares-multivariable-regression.png" width="450" height="auto" />

(Source: [M. Bremer, 2012](http://mezeylab.cb.bscb.cornell.edu/labmembers/documents/supplement%205%20-%20multiple%20regression.pdf))

In order to derive the coefficients, let <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{\beta}}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{y}}" /> be estimated values of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\beta}" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{y}" />.

This would give us, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\epsilon} = \mathbf{y} - \mathbf{\hat{y}}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{y}} = \mathbf{\hat{\beta}} \cdot \mathbf{X}" /><br>

Which by manipulation of the matrix systems equation, we get this, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{\hat{\beta}} = (\mathbf{X}^{T} \cdot \mathbf{X})^{-1} \cdot \mathbf{X}^{T} \cdot \mathbf{y}" /><br>

## Polynomial linear regression

<img src="https://animoidin.files.wordpress.com/2018/07/polim_vs_linear.jpg?w=909&h=584&crop=1" width="400" height="auto" />

(Source: [ANIMOID10, 2018](https://animoidin.wordpress.com/2018/07/01/polynomial-regression/) - _Green showing linear regression fit, Red showing polynomial regression fit_)

Unlike the linear regression model, it tries to find a polynomial function instead of a linear function to predict the dependent variable.

Read [here](http://home.iitk.ac.in/~shalab/regression/Chapter12-Regression-PolynomialRegression.pdf) for more information.

### Mathematical description

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x_i, m) = {\beta}_0 + \sum_{p=1}^{m} {\beta}_p x_i^p" /><br>

Similarly to the Multiple linear regression model, we denote it as matrix form where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{y} = \mathbf{\beta} \cdot \mathbf{X} + \mathbf{\epsilon}" /><br>

Except that,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{X} = \begin{bmatrix}1 & x_1 & x_1^2 & ... & x_1^p\\ ... & ...  & ... & ... & ...\\ 1 & x_i & x_i^2 & ... & x_i^p\end{bmatrix}" /><br>

The approach to solving for the coefficients is the same as the Multiple linear regression model.

Finding the polynomial <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> that works for the model with the data set is experimental (meaning it is a trial-and-error to which fits most data points more accurately). For more information to find the optimal polynomial <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> for the model, you may read [here](https://autarkaw.org/2008/07/05/finding-the-optimum-polynomial-order-to-use-for-regression).

## [Support Vector regression (SVR)](https://shuzhanfan.github.io/2018/05/understanding-mathematics-behind-support-vector-machines/)

<img src="https://raw.githubusercontent.com/oooookk7/machine-learning-a-to-z/master/svm-vector-w-x.png" height="250" height="auto" />

(Source: [Patrick H. Winston, 2010](https://www.youtube.com/watch?v=_PwhiWxHK8o))

<img src="https://miro.medium.com/max/1400/1*nrXHNqC_hqpyux7GUbtqAQ.png" width="450" height="auto" />

(Source: [Tom Sharp, 2020](https://towardsdatascience.com/an-introduction-to-support-vector-regression-svr-a3ebc1672c2) - _Chart of 2 variables <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X_1" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X_2" />_)

The [Support Vector Machine (SVM)](https://en.wikipedia.org/wiki/Support-vector_machine) is a classification algorithm, but in this section, we are only going to briefly describe the mechanism behind the SVM and describe how it aids in SVR as it is an extension from SVM.

Before we continue, these are some terms to be aware of,

- **Kernel**: Helps us find a hyperplane in the higher dimensional space (hence decreasing the computational cost), or in a non-linear setting by replacing the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> term with a non-linear kernel function.
- **Hyperplane**: The separating line between two data classes in SVM. In regression, this will be the line that is used to predict the continuous output.
- **Decision boundary**: The demarcation line on both the positive or negative sides, which is used to classify a data point as positive or negative, and the same concept in SVM will be used in SVR.

### Mathematical description

> Note that this covers the gist and may not be well-covered. To gain a better understanding, read [here](http://web.mit.edu/6.034/wwwbob/svm-notes-long-08.pdf) and [here](https://www.programmersought.com/article/19173638307/).

<img src="https://shuzhanfan.github.io/assets/images/2018-05-07/4.jpg" width="450" height="auto" />

(Source: [Shu Zhan Fan, 2018](https://shuzhanfan.github.io/2018/05/understanding-mathematics-behind-support-vector-machines/))

By definition, <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x" /> in each data point <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\left \langle \mathbf{x}_i, y_i \right \rangle" /> (for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i=1,2,...,n" />) is a <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p" /> dimensional vector. It can be visualized as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}_i = \begin{bmatrix}x_{(i,1)}\\ ... \\ x_{(i,p)} \\ \end{bmatrix}" /><br>

The hyperplane equation writes as such, where we denote for any <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}_i" /> that satisfies the following constraint (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i = 0" />),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}_i \cdot \mathbf{x}_i - b = 0" /><br>

Where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}_i = \begin{bmatrix}{\beta}_1\\ ... \\ {\beta}_p \\ \end{bmatrix}" /><br>

Note that flipping the sign on <img src="https://latex.codecogs.com/svg.latex?\large\color{White}b" /> results in a top-left to bottom-right slope (instead of bottom-left to top-right slope).

For SVM, there are the upper and lower bounds (known as the decision boundaries) surrounding the hyperplane. These margins in-between these bounds serve as a separation for classification, and the wider the margin, the lower the [generalization error](https://en.wikipedia.org/wiki/Generalization_error) for classification. The margin depends on the following boundary constraint (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i = \pm 1" />).

The classification works like this,

1. For data points that satisfies <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w} \cdot \mathbf{x} - b \geq \ 1" />, this data point would be classified under the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}H_0" /> group (above upper bound).

2. For data points that satisfies <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w} \cdot \mathbf{x} - b \leq \ -1" />, this data point would be classified under the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}H_1" /> group (below lower bound).

3. For data points within the margin, these data points are considered negligible (or ignored), and can't be properly determined. Depending on the type of margin set, the algorithm assumes no errors or allows some errors.

<img src="https://i.stack.imgur.com/oDLS5.png" width="300" height="auto" />

(Source: [Octoplus, 2015](https://math.stackexchange.com/questions/1305925/why-is-the-svm-margin-equal-to-frac2-mathbfw))

<img src="https://miro.medium.com/max/552/1*CD08yESKvYgyM7pJhCnQeQ.png" width="500" height="auto" />

(Source: [MLMath.io, 2019](https://medium.com/@ankitnitjsr13/math-behind-svm-support-vector-machine-864e58977fdb))

<img src="https://qph.fs.quoracdn.net/main-qimg-0a3e8d1f008e7e86c10efe9936ead943.webp" width="500" height="auto" />

(Source: [Nishant Nikhil, 2016](https://www.quora.com/What-are-the-objective-functions-of-hard-margin-and-soft-margin-SVM))

The width of the margin depends on the type of margin optimized. There are 2 kinds of margins,

1. **Hard-margin**: This assumes no errors, hence leaving a tight margin, which can bring overfitting problems. The general end-goal is to optimize (by minimizing) the following,<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}min\{ \left\|\mathbf{W}\right\|^2 \ |\ \ \color{Orange} y_i(\mathbf{W}^{T} \cdot \mathbf{X}_i - b) \color{White} \geq 1 \}\ \ i=1, 2, ..., n" />

2. **Soft-margin**: Unlike the hard margin, it allows some room for error data points by extending the margin, but it may bring underfitting problems. The general end-goal is to optimize (by minimizing) the following (by applying the [hinge loss function](https://en.wikipedia.org/wiki/Hinge_loss)),<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}\frac{1}{n} \sum_{i=1}^{n} max(0, 1 - \color{Orange}y_i(\mathbf{W}^{T} \cdot \mathbf{X}_i - b)\color{White}) + \lambda\left \|\mathbf{W} \right \|^2" /><br><br>Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\lambda" /> is the configured trade-off in increasing the margin-size to ensure <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{X}_i" /> lies on the correct side of the margin.

To understand this <img src="https://latex.codecogs.com/svg.latex?\large\color{Orange} y_i(\mathbf{W}^{T} \cdot \mathbf{X}_i - b)" />, 

- If both <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{W}^{T} \cdot \mathbf{X}_i - b" /> are `1 <=` (means data point above upper-bound) or `>= -1` (means data point below lower-bound), the multiplication would produce a value of `>= 1`. 

     - In the hard-margin adjustment, this would ensure all data points are covered since it aims to optimize the minimum which means adjusting the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}" /> value (the smaller the more minimums you can find with the narrowest gap for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" />s).

     - In the soft-margin adjustment, this would result in `max(0, <=0)` and would get ignored.

- If <img src="https://latex.codecogs.com/svg.latex?\large\color{White} y_i(\mathbf{W}^{T} \cdot \mathbf{X}_i - b)" /> is `< 1`. This would mean a data point that cannot be classified. Hence, in the soft-margin adjustment, it ought to be factored in. The smaller the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}" />, the greater the `max(0, >= 0)` value would be.

To solve these optimization problems (for both hard and soft margins), one example is doing optimizations using the [Lagrange multipliers](http://www-math.mit.edu/~edelman/publications/support_vector.pdf) can be done.

#### Non-Linear scenarios

<img src="https://i1.wp.com/cmdlinetips.com/wp-content/uploads/2021/02/Linearly_Separable_Data_Example.png?fit=539,234&ssl=1" width="400" height="auto" />

(Source: [SHIVAM5152, 2021](https://www.analyticsvidhya.com/blog/2021/05/support-vector-machines/))

For non-linear scenarios (or even higher-dimensions), the solution is by applying the [kernel trick](https://en.wikipedia.org/wiki/Kernel_trick). Though the resulting algorithm is formally similar, it differs as every dot product is replaced by a non-linear kernel function. 

For any <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}_i, \mathbf{x}_j" /> for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i, j = 1, 2, ..., n" /> where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i \neq j" />. We denote the kernel function as such <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j)" />, where it acts as a mapping like for examples:

- [**Radial basis function (RBF)**](https://en.wikipedia.org/wiki/Radial_basis_function_kernel): <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j) = exp(-\gamma \left \| \mathbf{x}_i - \mathbf{x}_j \right \|^2)" /> for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\gamma > 0" /> (where sometimes it is parameterized as <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\gamma = 1/(2{\sigma}^2)" />)

- [**Polynomial**](https://en.wikipedia.org/wiki/Polynomial_kernel): <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j) = (\mathbf{x}_i, \mathbf{x}_j)^d" /> (for inhomogeneous <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j) = (\mathbf{x}_i, \mathbf{x}_j + 1)^d" />).

- [**Hyperbolic**](https://en.wikipedia.org/wiki/Hyperbolic_function): <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j) = (\kappa \mathbf{x}_i, \mathbf{x}_j + c)" /> for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\kappa > 0" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}c < 0" />.

### Regression context

<img src="https://miro.medium.com/max/1400/1*BunsGiCZCPAHzp33L2lCBA.png" width="500" height="auto" />

(Source: [Tom Sharp, 2020](https://towardsdatascience.com/an-introduction-to-support-vector-regression-svr-a3ebc1672c2))

Unlike its classification counterpart, the ideal end-goal is to optimize the margins (like hard-margin) to be small as possible so that predicted data points that fall within the margin (called the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\epsilon" /> insensitive tube) errors are negligible.

The ideal is to minimize the following,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}min\{\frac{1}{2}\left \| \mathbf{W} \right \|^2 + C\sum_{i=1}^{n} ({\xi}_i + {\xi}_i^{*}) \ \ |\ \ |y_i - w_ix_i| \leq \epsilon + |{\xi}_i |\}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\xi}_i" /> (upper) and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\xi}_i^{*}" /> (lower) are the called slack data points as above or below the band. Sometimes the algorithm may not work for all data points, as such we need to account for the possibility of errors larger than <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\epsilon" /> (the margin width) using the slack variables.

This introduces another additional hyperparameter <img src="https://latex.codecogs.com/svg.latex?\large\color{White}C" />, and as it increases, the tolerance for points outside <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\epsilon" /> increases. If <img src="https://latex.codecogs.com/svg.latex?\large\color{White}C" />, approaches `0`, the tolerance depletes until it becomes the classic hard-margin boundary (less room for errors).

To know more about choosing the best <img src="https://latex.codecogs.com/svg.latex?\large\color{White}C" /> value, read more [here](https://towardsdatascience.com/an-introduction-to-support-vector-regression-svr-a3ebc1672c2).

## [Decision tree regression](https://en.wikipedia.org/wiki/Decision_tree_learning)

<img src="http://www.sthda.com/english/sthda-upload/figures/machine-learning-essentials/039-decision-tree-models-ctree-r-conditional-inference-tree-1.png" width="500" height="auto" />

(Source: [kassambara, 2018](http://www.sthda.com/english/articles/35-statistical-machine-learning-essentials/141-cart-model-decision-tree-essentials/#regression-trees))

Decision trees can be used to solve regression and classification problems and predicts the class or value of the target variable by learning the decision rules inferred from the training data (and its features). For this reason, they are sometimes referred to as Classification And Regression Trees (CART). These models are an example of a more general area of machine learning known as [adaptive basis function models](https://www.cross-entropy.net/ML310/Adaptive_Basis_Function_Models_and_Online_Learning.pdf),  and unlike linear regression, the models are not linear in the parameters and are only able to compute a locally optimal [Maximum Likelihood Estimate (MLE)](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation) for the parameters.

The prediction starts from the root of the tree, which attributes are compared with the record's attributes, and gets branched to the next node through comparison again until it reaches the terminal node. How the tree is formed is by repeatedly partitioning the data into multiple sub-spaces and that the outcomes in each final sub-space are as homogeneous as possible (which process is called recursive partitioning). For classification trees, the variable is a categorical variable, whereas, for regression trees, the variable is a continuous variable.

Some terminologies to know:

- **Root Node**: Represents the entire population or sample and this further gets divided into sub-trees.
- **Splitting**: Process of dividing a node into two or more sub-nodes.
- **Decision Node**: When a sub-node splits into further sub-nodes, then it is called the decision node.
- **Leaf/Terminal Node**: The final nodes that do not split further.
- **Pruning**: Process of removing sub-nodes of a decision node. It is the opposite of the splitting process.
- **Branch/Sub-Tree**: Subsection of the entire tree.
- **Parent and Child Node**: Parent node contains child nodes (sub-nodes of the parent node).

For classification trees, it seeks to minimize the [Gini Impurity](https://bambielli.com/til/2017-10-29-gini-impurity), whereas the regression trees seek to minimize the [Residual Sum of Squares (RSS)](https://www.investopedia.com/terms/r/residual-sum-of-squares.asp) (via [Least squares](https://en.wikipedia.org/wiki/Least_squares) method).

### Algorithmic description

<img src="http://res.cloudinary.com/dyd911kmh/image/upload/f_auto,q_auto:best/v1528907338/regression-tree_g8zxq5.png" width="550" height="auto" />

(Source: [James Le, 2018](https://www.datacamp.com/community/tutorials/decision-trees-R))

The algorithm for each branch can be described as (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> denotes the number of data set points),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}min\{\sum_{i=1}^{|R_1|} (x_i - E[R_1])^2 \ + \sum_{j=(|R_1| + 1)}^{n} (x_j - E[R_2])^2 \}" /><br>

Each iteration would start from the first element, and split into partitions <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_1" /> (left partition) and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_2" /> (right partition). Once it reaches the second last element, the iteration stops. It attempts to find the minimum sum of all RSS at each <img src="https://latex.codecogs.com/svg.latex?\large\color{White}i" /> data points in the current branch. In summary, the algorithm works like this,

1. From the current branch (or the root if it's the first process), iterate them until the minimum RSS is found.
2. Start partitioning them into 2 branches based on the point with the least RSS (hence the `min()`).
3. Repeat step 1 to continue partitioning the branches until it is irreducible. 

For a more graphical description, read [here](https://arifromadhan19.medium.com/regrssion-in-decision-tree-a-step-by-step-cart-classification-and-regression-tree-196c6ac9711e).

## [Random forest regression](https://en.wikipedia.org/wiki/Random_forest)

<img src="https://miro.medium.com/max/1400/1*ZFuMI_HrI3jt2Wlay73IUQ.png" width="500" height="auto" />

(Source: [Afroz Chakure, 2019](https://medium.com/swlh/random-forest-and-its-implementation-71824ced454f))

Random forest regression extension of the Decision Tree algorithm utilizing the bagging technique from the [ensemble learning method](https://en.wikipedia.org/wiki/Ensemble_learning). It operates by constructing a multitude of decision trees at training time (which trees are run in parallel) and outputs the predicted mean of all the individual trees.

The number of features that can be split at each node is limited to some percentage of the total, which ensures that the ensemble model does not rely too heavily on any individual feature and makes fair use of all potentially predictive features. Each tree draws a random sample from the original data when generating its splits, which adds a further element of randomness that prevents overfitting (unlike decision trees).

### Algorithmic description

In summary, the algorithm works like this,

1. Pick at random <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" /> data points from the training set.
2. Build a decision tree associated with these <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" /> data points.
3. Choose the number <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N" /> of trees to build, and repeat step 1 and 2. 
4. For a new data point, make each one of the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N" />-tree trees predict the value of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> for the data point in question and assign the new data point to the average across all of the predicted <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y" /> values.

### [Ensemble learning](http://www.scholarpedia.org/article/Ensemble_learning)

<img src="http://www.scholarpedia.org/w/images/thumb/8/82/Combining_classifiers2.jpg/450px-Combining_classifiers2.jpg" width="350" height="auto" />

(Source: [Robi Polikar, 2008](http://www.scholarpedia.org/article/Ensemble_learning))

Ensemble learning is a technique that aims at improving the accuracy of results in models by combining multiple models instead of using a single model and can be a combination of the same model or different models.

#### Simple Ensemble techniques

<img src="https://miro.medium.com/max/856/1*XnZwlg7Th3nga25sSlanJQ.jpeg" width="300" height="auto" />

<img src="https://miro.medium.com/max/806/1*bliKQZGPccS7ho9Zo6uC7A.jpeg" width="300" height="auto" />

(Source: [Fernando López, 2020](https://towardsdatascience.com/ensemble-learning-stacking-blending-voting-b37737c4f483) - _Left is "hard" mode where the final answer is considered a vote and Right is "soft" mode where the total probabilities count for the final vote in the max voting_)

Here's an overview of the simple ensemble techniques (basic ideas apart from the advanced ensemble techniques such as stacking, bagging and boosting),

- **Max Voting**: Each prediction from a model is considered as a vote. The final prediction would be taken from the majority vote. This technique is used generally for classifications. 

- **Averaging**: Takes an average of predictions from all models to make the final prediction. This technique is used generally for making predictions in regressions problems or calculating probabilities for classification problems.

- **Weighted Average**: Extension of the averaging method except all models are assigned different weights (defining the importance of each model for prediction), and the total weighted average determines the final prediction.

#### Stacking

<img src="https://miro.medium.com/max/7932/1*CoauXirckomVXxw2Id2w_Q.jpeg" width="800" height="auto" />

(Source: [Fernando López, 2020](https://towardsdatascience.com/ensemble-learning-stacking-blending-voting-b37737c4f483))

Stacking is a technique that uses predictions from multiple models (e.g. [decision tree](https://en.wikipedia.org/wiki/Decision_tree_learning), [KNN](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm) or [SVM](https://en.wikipedia.org/wiki/Support-vector_machine)) to build a new model.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-11-300x217.png" height="180" width="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-10-300x249.png" height="180" width="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-11-300x217.png" height="180" width="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-2-300x225.png" height="180" width="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image12-292x300.png" height="180" width="auto" />

(Source: [Aishwarya Singh, 2018](https://www.analyticsvidhya.com/blog/2018/06/comprehensive-guide-for-ensemble-models/))

For example,

1. Train set is split into 10 parts.
2. For each training set, the base model (e.g. a decision tree) is fitted on 9 parts, and predictions are made for the 10th part.
3. The base model is then fitted on the whole training data set, and then predictions are made on the test set.
4. Then steps 2 to 4 are repeated for another base mode (e.g. KNN), which results in another set of predictions for the training set and test set.
5. Predictions from the training set are then used as features to build a new meta model, which would be used to make final predictions on the test prediction set.

#### Blending

<img src="https://miro.medium.com/max/5676/1*T0L64nrOJSr8-LRJlWfLtQ.jpeg" width="700" height="auto" />

(Source: [Fernando López, 2020](https://towardsdatascience.com/ensemble-learning-stacking-blending-voting-b37737c4f483))

Blending follows the same approach as stacking except it uses only a validation set from the training set to make predictions. The validation set and the predictions are then used to build a model which is run on the test set.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-7-300x226.png" height="180" width="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/05/image-5-768x582.png" height="180" width="auto" />

(Source: [Aishwarya Singh, 2018](https://www.analyticsvidhya.com/blog/2018/06/comprehensive-guide-for-ensemble-models/))

For example,

1. The training set is split into training and validation sets.
2. Model(s) are fitted on the training set, and the predictions are made on the validation set and the test set.
3. The validation set and its predictions are used to build a new meta-model.

#### Bagging

Bagging combines the results of multiple models (e.g. all decision trees) to get a generalized result. It simply uses the subsets of data sets (bags) to get a fair idea of the distribution (complete set).

<img src="https://www.kdnuggets.com/wp-content/uploads/Budzik-fig1-ensemble-learning.jpg" width="300" height="auto" />

(Source: [Jay Budzik, 2019](https://www.kdnuggets.com/2019/09/ensemble-learning.html))

For example,

1. Multiple subsets are created from the original dataset.
2. For each of these subsets, a base model (weak model) is created, and these models run in parallel and are independent of each other.
3. The combination of all the predictions of all the models determines the final prediction.

#### Boosting

<img src="https://www.kdnuggets.com/wp-content/uploads/Budzik-fig2-ensemble-learning.jpg" width="300" height="auto" />

(Source: [Jay Budzik, 2019](https://www.kdnuggets.com/2019/09/ensemble-learning.html))

Boosting is a sequential process where each subsequent model attempts to correct the errors of the previous model, and the succeeding models are dependent on the previous model.

<img src="https://www.analyticsvidhya.com/wp-content/uploads/2015/11/boosting10.png" width="300" height="auto" />

(Source: [Aishwarya Singh, 2018](https://www.analyticsvidhya.com/blog/2018/06/comprehensive-guide-for-ensemble-models/))

For example,

1. Initially, all data points are given equal weights. Then from a subset of data, a base model is created and predictions are made.
2. Observations that are incorrectly predicted are given higher weights.
3. Then, another model is created and predictions are made on the dataset.
4. This process continues until the final model, which contains the weighted mean of all the models. The boosting algorithms combine a number of weak learners (previous models) to form a strong learner, as individual models will not perform well on the entire dataset, therefore it boosts the performance of the ensemble.

## Measuring errors

### [R-Squared](https://en.wikipedia.org/wiki/Coefficient_of_determination)

This is a statistical measure of how close the data is fitted to the regression line (also known as the coefficient of determination), such as   representing the proportion of the variance for a dependent variable <img src="https://latex.codecogs.com/svg.latex?\large\color{White}y_i" /> that's explained by an independent variable(s) <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_{(i,p)}" /> (for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p" /> dimension) in a regression model. However, it doesn't tell you whether your chosen model is good or bad, nor will it tell you whether the data and predictions are biased.

The formula is as follows, where the total value is by subtracting from `1` the [Residual Sum of Squares (RSS)](https://en.wikipedia.org/wiki/Residual_sum_of_squares) divided by the [Total Sum of Squares (TSS)](https://en.wikipedia.org/wiki/Total_sum_of_squares),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}R^2 = 1 - \frac{RSS}{TSS} = 1 - \frac{\sum_{i=1}^{n} (y_i - f(x_i))^2}{\sum_{i=1}^{n} (y_i - \mu)^2}" /><br>

### Adjusted R-Squared

Due to the problem of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R^2" /> not being able to determine whether the coefficient estimates and predictions are biased, there is a need to assess the residual plots, which the adjusted <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R^2" /> is able to address.

For example, the problems are:

1. Adding more predictions to the model may cause the model to appear to have a better fit due to it having more terms, instead of decreasing the value.
2. More predictions and higher-order polynomials may cause the model to contain random noise in the data, resulting in overfitting which may produce a misleading high  <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R^2" /> value and hence lessening the model's ability to make accurate predictions.

The formula is as follows (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> is the total number of data points and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" /> numbers of independent variables (e.g. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}p" /> dimensions) (including the constant) in the model),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_{adj}^2 = 1 - [\frac{(1 - R^2)(n - 1)}{n-k-1}]" /><br>

Although both <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R^2" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_{adj}^2" /> gives an idea of how many data points fall within the line of the regression equation, the main difference between them is that the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}R_{adj}^2" /> assumes that every single independent variable explains the variation in the dependent variable, and tells you the percentage of variation explained only by the independent variables that actually affect the dependent variable.

It can penalize you for adding independent variables that do not fit in the model. This model may produce negative values and if the value dips below `0`, it indicates that the model is a poor fit for the data set.