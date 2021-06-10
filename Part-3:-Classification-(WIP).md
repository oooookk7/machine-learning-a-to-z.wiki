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

## Logistic Regression

...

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