This is the initial and crucial step before applying any models as real-world data tend to be incomplete, inconsistent, or inaccurate. Therefore it requires cleaning, formatting, and organizing before it is ready to be trained into the ML (Machine Learning) models. These data can come in various forms such as free text, image, video data, structured tables as machines only understand data in binary terms (`0` or `1`s), and would get transformed, encoded into a state that the machine can easily parse.

## What are the Features in ML?

A dataset is a collection of data objects (e.g. records, points, events, cases, observations, vectors), and is described by the features that capture the basic characteristics of an object (e.g. time when an event occurred, recording the weights of students). Some examples of features are color, voltage, grades, age, etc.

<img src="https://miro.medium.com/max/1400/1*a9VAOU5R83M4KOOOE-SZiw.jpeg" width="400" height="auto" />

(Source: [Pranjal Pandey, 2019](https://towardsdatascience.com/data-preprocessing-concepts-fa946d11c825))

<img src="https://lh5.googleusercontent.com/7jyxzQ2ObysJGLFcGB6Zc25AHAswexk68SbOh_KYa4if2P9yRe7lIC8NDUgZEcSGspqpRIGQcMx_qCmrG6sjHegFHy9Sqhp_1z3PFido6d19TKYFq0pMTHDs4OV9l6pP-MTNmeKu" width="400" height="auto">

(Source: [graphpad.com, 2019](https://www.graphpad.com/support/faq/what-is-the-difference-between-ordinal-interval-and-ratio-variables-why-should-i-care/))

Features can be:

- **Categorical (Qualitative)**: Features are of a category.
   - **Nominal**: Variables without any order (e.g. color of ball - blue/green/red).
   - **Ordinal**: Variables with implied natural order but no definite scale (e.g. shirt size - XXS/XS/S/M/L).

- **Numerical (Quantitative)**: Features that are continuous or integer-valued.
   - **Interval**: Variables where intervals between each value are equally split (e.g. temperature in Fahrenheit or Celcius, pH, SAT score (200-800), or credit score (300-850)).
   - **Ratio**: Variables where intervals data with natural point such as 0 (e.g. enzyme activity, reaction rate, flow rate, concentration, pulse, weight, length, the temperature in Kelvin (where 0.0 means "no heat")).


## Feature encoding

For categorical features, [One-Hot](https://en.wikipedia.org/wiki/One-hot) is used to categorize these qualitative features.

### Label encoding

<img src="https://miro.medium.com/max/578/1*VinegxkUYMzik9GpucWCFA.png" width="200" height="auto" />
<img src="https://miro.medium.com/max/578/1*bXSko0lsut6Q-1fhZGfsew.png" width="250" height="auto" />

(Source: [Dinesh Yadav, 2019](https://towardsdatascience.com/categorical-encoding-using-label-encoding-and-one-hot-encoder-911ef77fb5bd))

This approach is very simple and it involves converting each value in a column to a number. Although the label encoding is straightforward,  the numeric values can be misinterpreted by algorithms as having some sort of hierarchy or order.
 
### One-Hot encoding

<img src="https://miro.medium.com/max/2288/1*CK0gfoqvSPBziJcY1TQC6w.png" width="550" height="auto" />

<img src="https://miro.medium.com/max/1074/1*ykHF9I4WTmiJXB_Qu-8qEQ.png" width="450" height="auto" />

(Source: [Dinesh Yadav, 2019](https://towardsdatascience.com/categorical-encoding-using-label-encoding-and-one-hot-encoder-911ef77fb5bd))

This approach attempts to resolve the Label encoding issue, where each category value is converted into a new column and assigned a `1` or `0` to the column. However, this has a drawback, unlike the Label encoding where it can cause the number of columns to grow depending on the number of categories.

## Feature sampling

Happens when a subset of the dataset is being analyzed compared to a whole as working with a complete dataset can be too expensive depending on memory and time constraints. Using a sampling algorithm helps us reduce the size of the dataset to use better and more expensive ML algorithms. The key principle is that sampling is done in a manner that the sample generated should have approximately the same properties as the original sized dataset, which makes the sample a good representative.

### Steps involved in Sampling

> **Points to note** in sampling:
> 
> - **Population** is a collection of elements about which we wish to make an inference (e.g. students at AAA University, state population).
> - **Element** (or observation unit) is an object on which a measurement is taken (e.g. student, resident).
> - **[Unit](https://en.wikipedia.org/wiki/Statistical_unit)** are non-overlapping collections of elements from the population that cover the entire population (e.g. individual student or major which is a collection of elements, or household containing residents)
> - **[Frame](https://en.wikipedia.org/wiki/Sampling_frame)** are a list of sampling units (e.g. . non-overlapping collection of elements from the population that cover the entire population (e.g. if a student is the unit, registry/records is the frame, or if major is the unit, division of academic affairs serve as a frame, or a city serves as a frame).
> - **Sample** is a collection of sampling units selected from a single frame or from multiple frames.
> 
> Read more [here](https://itfeature.com/sampling-and-sampling-distributions/sampling-frame-and-sampling-unit) and [here (ppt)](https://www4.stat.ncsu.edu/~reiland/courses/st432/chap2%20basic%20elements%20in%20sampling.ppt).

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-22.png" width="350" height="auto" />

(Source: [Ronak Gangwal, 2019](https://www.analyticsvidhya.com/blog/2019/09/data-scientists-guide-8-types-of-sampling-techniques/))

1. **Step 1**: Clearly define the target population (e.g. ages 18 and above are only able to vote, people with a terminal illness).
2. **Step 2**: Specifying the sample frame and units (e.g. list of people whose names appear on the voter list of the constituency, list of diseases to only consider). It is a list of items of consideration to form the population from which the sample is taken (e.g. in the case where individuals or a household should represent the unit). Prevent errors such as over-representation (e.g. sampling of residents in a state may over-represent if some residents move states - units should only appear in a frame once).
3. **Step 3**: Selection of sampling techniques.
4. **Step 4**: Determination of sample size. It is the number of units in a sample enough to make inferences about the population with the desired level of accuracy and precision.
5. **Step 5**: Start selecting the sample.

You may read a more detailed guide [here](https://www.mbaknol.com/research-methodology/meaning-of-sampling-and-steps-in-sampling-process/).

### Sampling techniques

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-20.png" width="400" height="auto" />

(Source: [Ronak Gangwal, 2019](https://www.analyticsvidhya.com/blog/2019/09/data-scientists-guide-8-types-of-sampling-techniques/))

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-29.png" width="450" height="auto" /> 

(Source: [Ronak Gangwal, 2019](https://www.analyticsvidhya.com/blog/2019/09/data-scientists-guide-8-types-of-sampling-techniques/) - _Simple Random Sampling_)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-23.png" width="550" height="auto" /> 

(Source: [Ronak Gangwal, 2019](https://www.analyticsvidhya.com/blog/2019/09/data-scientists-guide-8-types-of-sampling-techniques/) - _Stratified Sampling_)

- **Probability Sampling**: Sampling in which every member of the population has a calculable and non-zero probability of being included in the sample is known as probability sampling. Probability sampling methods are generally used because every unit of the population has an equal chance of being selected (e.g. every vote has equal value and can be included irrespective of socio-economical status, religion or race)
    - **[Simple Random Sampling](https://en.wikipedia.org/wiki/Simple_random_sample)**: Every unit is chosen entirely by chance has an equal chance of being selected.
    - **[Systematic Sampling](https://en.wikipedia.org/wiki/Systematic_sampling)**: The first unit is selected randomly and others are selected using a fixed "sampling interval" (e.g. `<population size>/<sample size>` intervals depending on what is set).
    - **[Stratified Sampling](https://en.wikipedia.org/wiki/Stratified_sampling)**: Divide the population into subgroups (aka. strata) based on traits (e.g. gender) and select the units from these subgroups.
    - **[Cluster Sampling](https://en.wikipedia.org/wiki/Cluster_sampling)**: Randomly select a cluster that which the population is divided into clusters.

- **[Non-Probability Sampling](https://en.wikipedia.org/wiki/Nonprobability_sampling)**: Sampling in which the selection of units is based on factors other than random chance (aka. deliberate and purposive sampling)
    - **[Convenience Sampling](https://en.wikipedia.org/wiki/Convenience_sampling)**: Units are selected based on their availability (e.g. if an individual is willing to take part).
    - **[Quota Sampling](https://en.wikipedia.org/wiki/Quota_sampling)**: Select Units based on predetermined characteristics of the population (e.g. quota for each race).
    - **[Judgment Sampling](https://en.wikipedia.org/wiki/Judgment_sample)**: Selection of units based on the judgment of the experts.
    - **[Snowball Sampling](https://en.wikipedia.org/wiki/Snowball_sampling)**: Selection of units based on individual selection passed on like a baton to the next (e.g. individual A is selected and then A nominates B to be selected and so forth).

You may read more details [here](https://www.analyticsvidhya.com/blog/2019/09/data-scientists-guide-8-types-of-sampling-techniques/).

## Dimensionality reduction

<img src="http://turingfinance.com/wp-content/uploads/2014/10/Dimensionality.png" width="400" height="auto" />

(Source: [turingfinance.com, n.d.](http://www.turingfinance.com/artificial-intelligence-and-statistics-principal-component-analysis-and-self-organizing-maps/))

Because most datasets in the real world have a large number of features (e.g. few patients with too many genes, which causes issues in the identification of problems), dimensionality reduction aims to reduce the number of features using Feature selection (or subset selection). The higher the dimension from 1D to 3D, it'll be more difficult to visualize the data given the number of geometric planes the dataset lies in.

This phenomenon is known as [The Curse of Dimensionality](https://en.wikipedia.org/wiki/Curse_of_dimensionality), where data analysis tasks become significantly harder as the dimensionality of the data increases (remember each dimension represents a feature), which adds more [sparsity](https://en.wikipedia.org/wiki/Sparse_matrix) to the data (which is a scenario of a matrix in which most of the elements (or objects with feature value in this case) are zero) making the model more difficult to visualize.

<img src="https://miro.medium.com/max/1020/1*vah8IolNqlxNHq9ysVzYkw.png" width="350" height="auto" />

(Source: [Judy T Raj, 2019](https://towardsdatascience.com/dimensionality-reduction-for-machine-learning-80a46c2ebb7e))

This could also result in [overfitting](https://en.wikipedia.org/wiki/Overfitting), where the model corresponds too closely or exactly to a particular set of data and fails to fit or predict future observations reliably on real data. Therefore, avoiding overfitting is a major motivation for dimensionality reduction, as the fewer the feature the training data has, the lesser assumptions the model makes.

Advantages:

1. Because it reduces misleading data, it improves the model accuracy.
2. By reducing dimensions, it requires less computing (or processing time), memory consumption, and data, which makes algorithms train faster.
3. Also by reducing dimensions, more algorithms can be applied which will be unfit for a large number of dimensions.
4. Less data would also mean less storage space required, which makes it more cost-efficient.
5. Lesser misleading data also removes the redundant features.

What it essentially does is to map the dataset to lower-dimensional space (e.g. 2D), and by reducing the dimensionality, it creates new features which are a combination of old features. One popular technique to reduce such is known as the [Principal Component Analysis (PCA)](https://en.wikipedia.org/wiki/Principal_component_analysis).

## Fixing data quality issues

When working on an ML problem, more than half of the time can be spent dealing with data quality issues as it is unrealistic to expect perfect data. These can be caused by human error, measuring device limitations - basically flaws in the data collection process.

Some of these data issues are:

1. **Missing values**: Scenario such as data validations dropping some values from being written.
   - You may consider **eliminating rows with missing data** if it only pertains to some rows that have lots of missing values and hence the rows are just noise data. However, this fails if almost many rows have missing values, which requires a feature _(we will cover that later)_ re-evaluation.
   - Another strategy is to use interpolation methods to fill in these missing values (e.g. [filling in the mean/mode/median of feature](https://towardsdatascience.com/6-different-ways-to-compensate-for-missing-values-data-imputation-with-examples-6022d9ca0779)).

2. **Inconsistent values**: Scenarios such as drug "Name" field containing both "Name" and "Dosage" values, or profile "Phone" value in "Address" field.
     - At this stage it's ideal to perform a data assessment to understand the data type of the features and find relationships.

3. **Duplicate values**: Scenarios where a user submits a form more than once. Removal is essential as it may give particular data object advantages or biases during the ML training. 
     - At this stage, algorithms can be applied to analyze and remove duplicates.

Read [here](https://towardsdatascience.com/the-ultimate-guide-to-data-cleaning-3969843991d4) for a detailed tutorial on cleaning up data.

## Feature 


## Training, Validation, and Test datasets

<img src="https://miro.medium.com/max/1400/1*r73p1rxMZWnZLoYi5Odf4A.png" width="350px" height="auto"/>

(Source: [Sajid Lhessani, 2019](https://lhessani-sajid.medium.com/what-is-the-difference-between-training-and-test-dataset-91308080a4e8))

There are 3 types of datasets:

- Training: The enter complete dataset that would be used to extract features and train to fit a model etc.
- Validation:  
-  

Training Set: Here, you have the complete training dataset. You can extract features and train to fit a model and so on.
Validation Set: This is crucial to choose the right parameters for your estimator. We can divide the training set into a train set and validation set. Based on the validation test results, the model can be trained(for instance, changing parameters, classifiers). This will help us get the most optimized model.
Testing Set: Here, once the model is obtained, you can predict using the model obtained on the training set.