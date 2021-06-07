## What is [Machine Learning (ML)](https://en.wikipedia.org/wiki/Machine_learning)?

<img src="https://upload.wikimedia.org/wikipedia/commons/thumb/f/fe/Fig-X_All_ML_as_a_subfield_of_AI.jpg/440px-Fig-X_All_ML_as_a_subfield_of_AI.jpg" width="300" height="auto" />

<img src="https://upload.wikimedia.org/wikipedia/commons/2/23/Fig-y_Part_of_ML_as_subfield_of_AI_or_AI_as_subfield_of_ML.jpg" width="300" height="auto" />

(Source: [@Yakoove, 2020](https://en.wikipedia.org/wiki/Machine_learning) - _ML seen as part of AI (left) and parts of ML only seen of AI (right) by some_)

In the previous notes, we did not cover the definition and what ML aims to achieve. It is the study of algorithms by the use of data or observations (known as samples used as "training data"), which its models use to make predictions or decisions without being explicitly programmed, finding underlying patterns hidden in our data that are nothing more than functions or decision boundaries.  

It's seen as a sub-field of [AI (Artificial Intelligence)](https://en.wikipedia.org/wiki/Artificial_intelligence), an intelligence demonstrated by machines that are without consciousness and emotionally displayed by humans and animals in natural intelligence.

[Deep Learning](https://en.wikipedia.org/wiki/Deep_learning) is part of a broader family of machine learning methods based on [ANN (Artificial Neural Networks)](https://en.wikipedia.org/wiki/Artificial_neural_networks) with [Representation learning](https://en.wikipedia.org/wiki/Representation_learning).

## Categorization

### Supervised learning

<img src="https://miro.medium.com/max/4448/1*_YfYURermogYfTxYUEhXNA.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models learn from a labeled dataset that comes from some observations (e.g. images of animals, name of animals), and then are used to predict future events or classify. 

1. During training, **input data** which is a known training data set are provided alongside its corresponding **labels** (tied to the data set). The model would then be able to adjust parameters or weights of how it ought to identify any new unknown data set.
2. After training, when provided with **new unseen observations** (or test data set), it is able to make **predictions** (predicted output) about it.
3. It can be compared against [its expected intended output (e.g. ground truth label) and find errors in order to modify itself accordingly (e.g. via back-propagation)](https://towardsdatascience.com/back-propagation-simplified-218430e21ad0).

#### Types

- **Classification**: Problem when the output variable is a category (e.g. disease or no disease). Examples include the [SVM (Support Vector Machine)](https://en.wikipedia.org/wiki/Support-vector_machine), the [Random Forest Classification](https://en.wikipedia.org/wiki/Random_forest), and the [Naive Bayers Classifer](https://en.wikipedia.org/wiki/Naive_Bayes_classifier).

- **Regression**: Problem when the output variable is a real continuous value (e.g. stock price prediction). Examples include the [Linear Regression](https://en.wikipedia.org/wiki/Linear_regression), the [Random Forest Regression](https://en.wikipedia.org/wiki/Random_forest), and the [SVR (Support Vector Regression)](https://en.wikipedia.org/wiki/Support-vector_machine).

### Non-Supervised learning

<img src="https://miro.medium.com/max/4448/1*f3xba3IZ-8vwsyzhoTlpzw.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models unlike supervised learning are intended to explore the data and draw inferences from a dataset (that isn't labeled) to describe hidden structures, and not make the right predictions about the output.

1. Simply provide an **unlabelled dataset** and it will produce observational patterns like **groupings**.

#### Types

- **Clustering**: Problem where you want to unveil the inherent groupings in the data (e.g. grouping animals based on characteristics like the length of its tail or its species). Examples include the [K-means clustering](https://en.wikipedia.org/wiki/K-means_clustering) and the [hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering).

- **Association**: Rule learning where you want to discover association rules (e.g. people that buy a brand Y handbag buy a brand X shoe). Examples include the [Apriori algorithm](https://en.wikipedia.org/wiki/Apriori_algorithm) and the [Eclat algorithm](https://www.geeksforgeeks.org/ml-eclat-algorithm).

### Reinforcement learning

<img src="https://miro.medium.com/max/3646/1*e2CL8Al7syAh-Mc5OaMHwQ.jpeg" width="500" height="auto" />

(Source: [Serafeim Loukas, 2020](https://towardsdatascience.com/what-is-machine-learning-a-short-note-on-supervised-unsupervised-semi-supervised-and-aed1573ae9bb))

These models' algorithms use estimated errors as rewards or penalties. If the error is big, the result is a high penalty and low reward. If the error is small, the result is a low penalty and high reward.  Trial and error search and delayed reward are the most relevant characteristics of reinforcement learning. It allows the automatic determination of the ideal behaviour within a specific context in order to maximize the desired performance.  The reinforcement signal (known as the reward feedback) is required for the model to learn which action is best and to take next.

1. The **agent** (e.g. drone making a delivery, super Mario navigating a game) is the algorithm that makes the possible **actions** (e.g. running left or right, jumping high or low, crouching or standing still) it can take in its current **environment** (e.g. laws of physics, rules of society and its action and consequences, game rules).

2. The **interpreter** in the agent would take the agent's current state and action as input, and based on the **state** the agent finds itself in, a **reward** is the feedback returned that measures the success or failure of the agent's action (e.g. if Mario touches a coin, he wins a point). The agent then employs the policy (aka the strategy it uses) to determine the next action based on the current state. It maps the states to actions that promise the highest reward.

Examples include the [Monte Carlo algorithm](https://en.wikipedia.org/wiki/Monte_Carlo_method), and the [Q-learning algorithm](https://en.wikipedia.org/wiki/Q-learning).

## What is Regression?



What is regression?

Types of regression we are covering and explain their models and math

## Simple linear regression
A

## Multiple linear regression
B

## Polynomial linear regression
C

## Support Vector regression
D

## Decision tree regression
E

## Random forest regression
F

> Remember cost function used as an example for the need of feature scaling.