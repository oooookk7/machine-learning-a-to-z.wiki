## What is Dimensional Reduction?

> The reason why we need it is covered in [here](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#dimensionality-reduction).

### [Feature Selection](https://en.wikipedia.org/wiki/Feature_selection)

[Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html) is used for filtering irrelevant or redudant features from the dataset.

Differences between selection and extraction is that feature selection keeps a subset of the original features while feature extraction creates brand new ones.

Feature selection can be unsupervised (e.g. Variance thresholds) or supervised (e.g. Genetic Algorithms).

#### Variance Thresholds

Remove features whose values don't change much from observation to observation (e.g. their variance falls below a threshold) as these features provide little value.

For example, a public health dataset where `96%` of were for `35`y.o, then the "Age" and "Gender" features can be eliminated without a major loss in information.

- Strengths: Based on solid intuition and features that don't change much also don't add much information.
- Weaknesses: Might not be sufficient for dimensionality reduction. Requires setting a variance threshold which can be tricky.

#### Correlation Thresholds

Remove features that are highly correlated with others (e.g.. its values change very similarly to another's), as these features provide redundant information.

Calculate all pair-wise correlations, and remove the features if the correlation between a pair of features is above a given threshold.

For example, a real-estate dataset with "Floor Area (Sq. Ft.)" and "Floor Area (Sq. Meters)" as separate features can be safely removed.

- Strengths: Based on solid intuition, and some algorithms are not robust to correlated features hence removing boosts performance.
- Weaknesses: Requires setting a correlation threshold which can be tricky. Built-in feature selection such as PCA is a better alternative.


#### [Genetic Algorithms (GA)](https://en.wikipedia.org/wiki/Genetic_algorithm)

<img src="https://elitedatascience.com/wp-content/uploads/2017/05/ga-natural-selection.png" width="350" height="auto" />

(Source: [elitedatascience.com, n.d.](https://elitedatascience.com/dimensionality-reduction-algorithms) - _Good summary, open new tab to see it_)


Search algorithms inspired by evolutionary biology and natural selection, combining mutation and cross-over to efficiently traverse large solution spaces.

The uses in ML is optimization and another is finding best weights for a Neural network, and another for supervised feature selection.

The "genes" represents individual features and "organism" represents a candidate set of features. Each organism in the "population" is graded on a fitness score such as model performance on a hold-out set.

The fittest "organisms" survive and reproduce, repeating until the "population" converges on a solution some generations later.

- Strengths: Efficiently select features from very high dimensional datasets where exhaustive search is unfeasible.
- Weaknesses: Adds higher level of complexity to implementation.

### [Feature Extraction](https://en.wikipedia.org/wiki/Feature_extraction)

[Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) creates new and smaller set of features that stills captures most of the useful information.

Examples includes LDA and PCA.

## [Principal Component Analysis (PCA)](https://en.wikipedia.org/wiki/Principal_component_analysis)

<img src="http://1.bp.blogspot.com/-pgMAHiIWvuw/Tql5HIXNdRI/AAAAAAAABLI/I2zPF5cLRwQ/s1600/clust.gif" width="300" height="auto" />

(Source: [Will, 2011](https://www.r-bloggers.com/2011/10/a-new-dimension-to-principal-components-analysis/))

It can be thought of as fitting a p-dimensional ellipsoid to the data,
where each axis represents a principal component (e.g. PC1, PC2, ... _- to dimension p_). 

If some axis of the ellipsoid is small, it indicates that the variance along that axis is also small.

In summary, to find the axes of the ellipsoid, 

1. Subtract the mean of each variable from the dataset to center the data around origin.
2. Compute the covariance matrix of the data.
3. Calculate the eigenvalues and corresponding eigenvectors of this covariance matrix. 
4. Normalize each of the orthogonal eigenvectors to turn them into unit vectors.

Unit eigenvectors can be interpreted as an axis of the ellipsoid fitted to the data. The proportion of the variance each eigenvector represents can be calculated by dividing the eigenvalue corresponding to that eigvenvector by the sum of all eigenvalues.

### Algorithmic description

Using this standard dataset,

<img src="https://miro.medium.com/max/1040/1*LRIwao7YjAvYfkWpWVrQ_A.png" width="300" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


#### 1. Standardize the Dataset

Standardize the dataset by calculating the mean (<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mu" />) and standard deviation (<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\sigma" />) for each feature (axis).

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_{new} = \frac{x - \mu}{\sigma}" /><br>

This should lead us to the following

<img src="https://miro.medium.com/max/1294/1*FmF9jyYmoapgK1_1U6UxfA.png" width="350" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))

Then applying the formula for each feature in the dataset transforms into,

<img src="https://miro.medium.com/max/1038/1*AGic5zirVFgu81HU4Srenw.png" width="300" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


#### 2. Calculate the [Covariance](https://www.investopedia.com/terms/c/covariance.asp) matrix

Using the formula below (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}N" /> represents the total number of data points, and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}P" /> the dimensions or number of features),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{cov}_{population} = \frac{\sum_{i=1}^{N} \prod_{k=1}^{P} (x_{(i,p)} - \mu_p)}{N}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{cov}_{sample} = \frac{\sum_{i=1}^{N} \prod_{k=1}^{P} (x_{(i,p)} - \mu_p)}{N - 1}" /><br>

This should lead us to the following,

<img src="https://miro.medium.com/max/1292/1*OqKstUmkOHkTO3dayB1QIA.png" width="350" height="auto" />
<img src="https://miro.medium.com/max/1294/1*fyL-SEd7KhNT2WWTjdU_GQ.png" width="350" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


#### 3. Calculate the eigenvalues and eigenvectors

<img src="https://miro.medium.com/max/1296/1*I-Zum-NHZUnZgACi_ePjuw.png" width="350" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))

To find the eigenvalues, solve the following equations,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{det}(A - \lambda I) = 0" /><br>

This should give us the following,

> λ = 2.51579324, 1.0652885, 0.39388704, 0.02503121

<img src="https://miro.medium.com/max/1292/1*isDsfzvBy8OkFpWib65Uuw.png" width="550" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))

Then, to find the eigenvectors, solve the following equations for each eigenvalue <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\lambda" /> where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}Av - \lambda v = (A - \lambda I)v = 0" /><br>

This should give us each eigenvectors for each features (or eigenvalues), which is,

<img src="https://miro.medium.com/max/762/1*Q7vYpDjZzA_CBk2jZinVkg.png" width="300" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


#### 4. Select the top eigenvectors

Sort the eigenvalues by descending order and select the eigenvectors based on the top <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k" /> eigenvalues corresponding vectors.

This should give us the vectors for `λ = 2.51579324, 1.0652885`,

<img src="https://miro.medium.com/max/386/1*meALpdF0_Ry7SzIRafwFLg.png" width="180" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


#### 5. Transform the original matrix

Apply the following formula,

> (Feature matrix) * (top eigenvectors) = (transformed data)

And this should derive us the following,

<img src="https://miro.medium.com/max/1400/1*mnMItx1CCKgiFtCRPi97wA.png" width="650" height="auto" />

(Source: [The Nobles, 2020](https://medium.com/analytics-vidhya/understanding-principle-component-analysis-pca-step-by-step-e7a4bb4031d9))


### Using [SVD](https://en.wikipedia.org/wiki/Singular_value_decomposition) for Linear PCA

#### Getting a sense of SVD

Imagine a matrix such as,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}A = \begin{pmatrix}3 & 2 & 2\\2 & 3 & -2\end{pmatrix}" /><br>

To obtain the SVD parameters,

For matrix <img src="https://latex.codecogs.com/svg.latex?\large\color{White}U" />, find the following,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}AA^T = \begin{pmatrix}17 & 8\\8 & 17\end{pmatrix}" /><br>

Then calculate the eigenvectors and eigenvalues, where each eigenvectors is normalized,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\lambda_1 = 25,\ \lambda_2 = 9"/><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}u_1 = \begin{pmatrix}1\\1\end{pmatrix} \rightarrow \begin{pmatrix}\frac{1}{\sqrt{2}}\\\frac{1}{\sqrt{2}}\end{pmatrix},\ u_2 = \begin{pmatrix}1\\1\end{pmatrix} \rightarrow \begin{pmatrix}\frac{1}{\sqrt{2}}\\-\frac{1}{\sqrt{2}}\end{pmatrix}" />

For matrix <img src="https://latex.codecogs.com/svg.latex?\large\color{White}V^T" />, find the following,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}A^TA = \begin{pmatrix}13 & 12 & 2\\12 & 13 & -2\\2 & -2 & 8\end{pmatrix}" />

Then calculate the eigenvectors and eigenvalues, where each eigenvectors is normalized,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\lambda_1 = 25,\ \lambda_2 = 9,\ \lambda_3 = 0"/><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}u_1 = \begin{pmatrix}1\\1\\0\end{pmatrix} \rightarrow \begin{pmatrix}\frac{1}{\sqrt{2}}\\\frac{1}{\sqrt{2}}\\0\end{pmatrix},\ u_2 = \begin{pmatrix}1\\-1\\4\end{pmatrix} \rightarrow \begin{pmatrix}\frac{1}{\sqrt{18}}\\-\frac{1}{\sqrt{18}}\\\frac{4}{\sqrt{18}}\end{pmatrix},\ u_3 = \begin{pmatrix}-2\\2\\1\end{pmatrix} \rightarrow \begin{pmatrix}\frac{2}{3}\\-\frac{2}{3}\\-\frac{1}{3}\end{pmatrix}"/><br>


Then it should be use to form matrices such that,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}A = USV^T = \begin{pmatrix}\frac{1}{\sqrt{2}} & \frac{1}{\sqrt{2}}\\\frac{1}{\sqrt{2}} & -\frac{1}{\sqrt{2}}\end{pmatrix} \begin{pmatrix}5 & 0 & 0\\0 & 3 & 0\end{pmatrix}\begin{pmatrix}\frac{1}{\sqrt{2}} & \frac{1}{\sqrt{2}} & 0\\ \frac{1}{\sqrt{18}} & -\frac{1}{\sqrt{18}} & \frac{4}{\sqrt{18}}\\ \frac{2}{3} & -\frac{2}{3} & -\frac{1}{3}\end{pmatrix}"/><br>

#### Calculating co-variance matrix

The co-variance matrix can be calculated as such,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{cov}_{population} = \frac{\mathbf{X}^T\mathbf{X}}{N}"/><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{cov}_{sample} = \frac{\mathbf{X}^T\mathbf{X}}{N -  1}"/><br>

Where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{X}^T\mathbf{X} = VS^2V^T"/><br>

### [Kernel PCA](https://en.wikipedia.org/wiki/Kernel_principal_component_analysis)

<img src="https://image.slidesharecdn.com/nextgentalk022015-150211154330-conversion-gate02/95/an-introduction-to-supervised-machine-learning-and-pattern-classification-the-big-picture-47-638.jpg?cb=1423785060" width="500" height="auto" />

(Source: [Sebastian Raschka, 2015](https://www.slideshare.net/SebastianRaschka/nextgen-talk-022015/47-Kernel_PCAPC1_linear_PCA_PC1)

Steps to achieve such,

1. Choose a kernel function <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}, \mathbf{y})" />.
2. Compute Gram/Kernel matrix with each <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}_i, \mathbf{x}_j)" />.
3. Center the kernel matrix
4. Find eigenvectors <img src="https://latex.codecogs.com/svg.latex?\large\color{White}U, S^2" />.

Kernel functions can be,

- **[Polynomial](https://en.wikipedia.org/wiki/Polynomial_kernel)**: <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}, \mathbf{y}) = (\mathbf{x}^T\mathbf{y} + 1)^2" />

- **[Gaussian](https://en.wikipedia.org/wiki/Gaussian_filter)**: <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k(\mathbf{x}, \mathbf{y}) = e^{-\frac{\left \| \mathbf{x} - \mathbf{y} \right\|^2}{2\sigma^2}}" />

## [Linear Discriminant Analysis (LDA)](https://en.wikipedia.org/wiki/Linear_discriminant_analysis)


<img src="https://miro.medium.com/max/1192/1*vXQ5sgMF0XmiY4Jc6gJVwA.png" width="400" height="auto" />

(Source: [Gopi Sumanth, 2019](https://medium.com/analytics-vidhya/illustrative-example-of-principal-component-analysis-pca-vs-linear-discriminant-analysis-lda-is-105c431e8907))

LDA, similar to PCA is a method of dimensionality reduction. However, they are different in approaches as PCA chooses new axes for dimensions such that variance of the data is preserved, but LDA chooses new axes such that the separability between <img src="https://latex.codecogs.com/svg.latex?\large\color{White}k"/> classes is optimized.

### Algorithmic description

#### Step 1: Calculate the "separability" between the classes

<img src="https://miro.medium.com/max/1400/1*P3v__lMxUg_SOI7EbC7YVg.png" width="400" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/linear-discriminant-analysis-explained-in-under-4-minutes-e558e962c877))

This calculates the distances between classes and allows for the algorithm to put a quantitative measure on the difficulty of the problem, as closer means it is a harder problem.

#### Step 2. Compute within-class variance

<img src="https://miro.medium.com/max/1400/1*Cp1wdbPanOo4WoVhgupX6A.png" width="450" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/linear-discriminant-analysis-explained-in-under-4-minutes-e558e962c877))

This is the distance between the mean and the sample of every class, and another factor in the difficulty of separation, where the higher variance within a class makes clean separation more difficult.


#### Step 3. Construct a Lower-dimensional space 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}S_{criterion} = \frac{\sigma_{between}^2}{\sigma_{within}^2}"/>

This is known as the [Fisher’s Criterion](https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-73003-5_585), where it is the ratio of the between-class scatter to the within-class scatter (read [more here](https://www.csd.uwo.ca/~oveksler/Courses/CS434a_541a/Lecture8.pdf)). 

By maximizing this criterion, this maximizes the between-class variance ("separability") and minimizes the within-class variance.

Then, the optimal discriminant projection axis can be obtained.

This can be computed using SVD, eigenvalues or least-squares method.

Consider a very noisy two-dimensional scatterplot with two classes, projected by LDA into one dimension,

<img src="https://miro.medium.com/max/1400/1*775roQ6eznZRV5Zr7gOeuw.png" width="600" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/linear-discriminant-analysis-explained-in-under-4-minutes-e558e962c877))

The separation is much more clear and distinct.

Or consider the MNIST dataset, whose `784` dimensions correspond each to one pixel in a `(28 × 28)` image of handwritten digits each from `0`-`9`,

<img src="https://miro.medium.com/max/2000/1*KIAp8DgT_CnJoH6d6h3A_w.png" width="600" height="auto" />

(Source: [Andre Ye, 2020](https://medium.com/analytics-vidhya/linear-discriminant-analysis-explained-in-under-4-minutes-e558e962c877))

See that it is pretty impressive that LDA still manages to plot out differences at such a low dimensionality, despite the amount of information expressed in `784` dimensions.