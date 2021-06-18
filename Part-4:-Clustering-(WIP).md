## What is Clustering in ML?

<img src="https://media.geeksforgeeks.org/wp-content/uploads/merge3cluster.jpg" width="500" height="auto" />

(Source: [Surya Priy, 2020](https://www.geeksforgeeks.org/clustering-in-machine-learning/))

Clustering is the task of dividing the data points into a number of groups (or classes) that have (more) similarities to each other. It is often used as a data analysis technique for discovering patterns or groups in the present unlabeled data set. The criteria for a good clustering depends on the use-case or requirements (e.g. finding "natural clusters" for unknown properties or suitable groupings or outlier detection). 

### Clustering methods

<img src="https://www.researchgate.net/profile/Ahmed-Fahim-6/publication/328379237/figure/fig3/AS:683267384684545@1539915047677/Density-reachability-and-connectivity.ppm" width="250" height="auto" />

(Source: [Ahmed M. Fahim, 2018](https://www.researchgate.net/figure/Density-reachability-and-connectivity_fig3_328379237) - _Example of density-based methods_)

<img src="https://media.springernature.com/lw685/springer-static/image/art%3A10.1007%2Fs11227-018-2380-z/MediaObjects/11227_2018_2380_Fig1_HTML.gif" width="450" height="auto" />

(Source: [Jeong-Hun Kim et., 2019](https://link.springer.com/article/10.1007/s11227-018-2380-z) - _Another example of density-based methods_)

<img src="https://media-exp3.licdn.com/dms/image/C5612AQGGcKybGg0hsA/article-inline_image-shrink_1000_1488/0/1520143173372?e=1628726400&v=beta&t=SHG-bzz5mhXhkuP341o-_26gfAj6iZzvgs46VxHoE-0" width="300" height="auto" />

(Source: [Abhijit Annaldas, 2017](https://www.linkedin.com/pulse/density-based-spatial-clustering-applications-noise-dbscan-annaldas/) - _Breakdown of a point in density-based methods_)

<img src="https://starship-knowledge.com/wp-content/uploads/2020/11/hca_agglo_divi_dataset-1.jpeg" width="450" height="auto" />

(Source: [RAINERGEWALT, 2020](https://starship-knowledge.com/tag/agglomerative-clustering) - _Example of hierarchical-based methods_)

<img src="https://ars.els-cdn.com/content/image/1-s2.0-S0925231217311815-gr6.jpg" width="300" height="auto" />

(Source: [Amit Saxena et., 2017](https://www.sciencedirect.com/science/article/abs/pii/S0925231217311815) - _Example of partitioning methods_)

<img src="https://www.researchgate.net/publication/307525775/figure/fig1/AS:670042165366799@1536761909884/A-sample-of-figure-with-data-points-for-grid-based-clustering-method.png" width="350" height="auto" />

(Source: [Arvind Sharma et., 2016](https://www.researchgate.net/publication/307525775_Improved_Density_Based_Spatial_Clustering_of_Applications_of_Noise_Clustering_Algorithm_for_Knowledge_Discovery_in_Spatial_Data) - _Example of grid-based methods_)

<img src="https://jhui.github.io/assets/ml/den2.png" width="400" height="auto" />

(Source: [Jonathan Hui, 2017](https://jhui.github.io/2017/01/15/Machine-learning-clustering/) - _Comparison of k-means vs DBSCAN_)

- **[Density-Based methods](https://www.youtube.com/watch?v=sJQHz97sCZ0)**: These consider dense regions having some similarity (as clusters) and not the lower dense region of the space. 
    - Terminologies are the **core** (starting point), **border** (the circled area surrounding with the radius of epsilon) and **outlier** which is a noise point that cannot be reached from the neighbouring points (and its subsequent neighbouring points).
    - It starts with the core point, which reaches the neighbouring points that are within the epsilon border (margin), which neighbouring points do the same to reach its neighbouring points until there are no more points it can reach. Points that are unreachable are called outlier points.
    - It is able to merge 2 clusters and tend to be more accurate.
    - Examples include [Density-based spatial clustering of applications with noise (DBSCAN)](https://en.wikipedia.org/wiki/DBSCAN) and [Ordering points to identify the clustering structure (OPTICS)](https://en.wikipedia.org/wiki/OPTICS_algorithm).

- **[Hierarchical-Based methods](https://www.javatpoint.com/hierarchical-clustering-in-machine-learning)**: These forms a tree-type structure based on hierarchy.
    - Types of this method are:
        - **Agglomerative**: Bottom-up approach where algorithm starts data points as individual single clusters until it becomes a singular large cluster.
        - **Divisive**: Top-down approach and the reverse of the bottom-up approach.
    - Examples include [CURE (Clustering Using Representatives)](https://en.wikipedia.org/wiki/CURE_algorithm) and [BIRCH (Balanced Iterative Reducing Clustering and using Hierarchies)](https://en.wikipedia.org/wiki/BIRCH).

- **Partitioning methods**: Partitions the data set into k-clusters and each partition forms a cluster.
    - This is used to optimize objective criterion similarity function (e.g. distance as parameter).
    - Examples include [k-means](https://en.wikipedia.org/wiki/K-means_clustering) and [CLARANS (Clustering Large Applications based upon Randomized Search)](https://medium.com/analytics-vidhya/partitional-clustering-using-clarans-method-with-python-example-545dd84e58b4).

- **Grid-based Methods**: Data space is formulated into a finite number of cells to form a grid-like structure, and clustering operations are done on these grids ar fast and independent of the number of data points.
    - Examples include [STING (Statistical Information Grid)](https://www.coursera.org/lecture/cluster-analysis/5-5-sting-a-statistical-information-grid-approach-vuf0F) and [CLIQUE (CLustering In Quest)](https://www.coursera.org/lecture/cluster-analysis/5-6-clique-grid-based-subspace-clustering-AAHTA) (for its implementation in python [read here](https://www.programmersought.com/article/54505340232/)).

## [K-Means Clustering](https://en.wikipedia.org/wiki/K-means_clustering)

<img src="https://annarborrusergroup.github.io/BeginnerWorkshop/_main_files/figure-html/unnamed-chunk-98-3.png" width="400" height="auto" />

(Source: [Ann Arbor R User Group, n.d.](https://annarborrusergroup.github.io/BeginnerWorkshop/9-2-k-means-clustering.html))

k-means is a centroid-based or distance-based algorithm that calculates distances to assign a data point to a cluster, where each cluster is associated with a centroid data point. Its main objective is to minimize the sum of the distance between the points and their respective cluster centroid and maximize the difference between clusters.

### Algorithmic description

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-21-43.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-23-55.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-24-35.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-26-59.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-28-14.png" width="200" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/08/comprehensive-guide-k-means-clustering/) - _Visual description of k-means clustering_)

It can be formally described as this (uses [Eucleadian distance](https://en.wikipedia.org/wiki/Euclidean_distance) to calculuate distance),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}argmin_{(\mathbf{S}_1, ..., \mathbf{S}_k \subseteq \mathbf{S})}\{ \sum_{k=1}^{K} \sum_{x \subseteq \mathbf{S}_k} \left \| x - {\mu}_k \right \|^2 \} \Rightarrow  argmin_{(\mathbf{S}_1, ..., \mathbf{S}_k \subseteq \mathbf{S})}\{ \sum_{k=1}^{K} |\mathbf{S}_k|Var[\mathbf{S}_k] \}" /><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}S" /> represents the set of all clusters, <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x"/> the data point and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mu_k" /> the mean (or centroid data point) for cluster <img src="https://latex.codecogs.com/svg.latex?\large\color{White}S_k" />.

In summary, the algorithm works like this,

1. Random choose <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K"/> data points to become the centroid of the cluster.
2. Starting from the first data point, compare the distances between the various clusters centroid data points. The cluster with the smallest distance becomes the assigned cluster.
3. Repeat step 2 until all data points are assigned.
4. Repeat step 1 and 3 for several iterations and choose the assigned clusters with the least variance within each cluster.

### Choosing the right K

As the number of clusters we choose for a given dataset is not random, we would need to find out the right number of clusters that we should choose. Since each cluster is formed by calculating and comparing the distances of data points within its cluster centroid, we can use the [Within-Cluster-Sum-of-Squares (WCSS)](https://analyticsindiamag.com/beginners-guide-to-k-means-clustering/) to find the right number of clusters.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}WCSS = \sum_{C_k \subseteq T} (\sum_{x \subseteq C_k} (x - x_k)^2 )" /><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}T" /> is the set of all clusters, and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_k" /> the centroid data point of the cluster <img src="https://latex.codecogs.com/svg.latex?\large\color{White}C_k" />.

The idea is to minimize the sum and to find the right threshold value, the Elbow point graph can be used to find the optimum value for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" />, by randomly initialising the k-means algorithm for a range of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> values which we will plot it against the WCSS for each <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> value.

Generally, the optimum value for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> is `5`, as the drop is minimal starting from `5` for the WCSS. 

### [k-means++](https://en.wikipedia.org/wiki/K-means%2B%2B)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-12-21-431.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-15-21-32.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-15-23-39.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-15-26-07.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-15-32-20.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/08/Screenshot-from-2019-08-09-15-33-17.png" width="150" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/08/comprehensive-guide-k-means-clustering/) - _Visual description of k-means++ selection_)

As an extension of the original k-means algorithm, it does not choose the centroid randomly but rather uniformly,

1. Choose the first cluster centroid <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_k"/> at random from the data points that we want to cluster.
2. Compute the distance <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(x_k)"/> of each data point <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x"/> from first cluster center.
3. Choose the new cluster centroid from the data points that has the probability of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x"/> being proportional to the distance <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(x_k)^2"/>.
3. Repeat steps 2 and 3 until all <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K"/> clusters have been choosen.

## [Hierarchical Clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-10-32.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-11-28.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-12-35.png" width="150" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/))

Hierarchical clustering algorithm groups similar objects into clusters, where it builds a hierarchy of clusters, and each cluster is distinct from each other and data points within each cluster are broadly similar to each other.

### Agglomerative approach

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-11-28.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-31-06.png" width="150" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/))

Considered as the bottom-up approach, by assigning each point to an individual cluster in this technique. Suppose there are 4 data points, then each data points are assigned to individual clusters. Then at each iteration, the closest pair of clusters are merged, and this step is repeated until a single cluster is left.

This process of merging (or adding) clusters at each step is known as **additive hierarchical clustering**.

### Divisive approach

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-12-35.png" width="150" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-13-11-28.png" width="150" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/))

Considered as the bottom-up approach, it works in the opposite way of the agglomerative approach. It starts with a single cluster and assigns all points to the cluster. At each iteration, we split the farthest point in the cluster and repeat this process until each cluster contains a single data point.

### Algorithmic description

In this description, we will be using the agglomerative approach (and single link merging). For an example of a data set with `5` data points,

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-17-16-12-33.png" height="150" width="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-14-46-36.png" height="150" width="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/) - _Step 1 of creating the proximity matrix_)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-14-54-20.png" width="230" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/) - _Step 2 assign each data point to an individual cluster_)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-14-57-30.png" height="150" width="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-14-58-11.png" width="230" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-14-59-19.png" height="150" width="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-15-01-11.png" height="150" width="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/) - _Step 3 of merging individual clusters from the proximity matrix_)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-15-15-03-17.png" width="230" height="auto" />

(Source: [Pulkit Sharma, 2019](https://www.analyticsvidhya.com/blog/2019/05/beginners-guide-hierarchical-clustering/) - _Step 4 progressing of merging clusters into a single cluster_)

For Euclidean distance,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(\mathbf{x}_i, \mathbf{x}_j) = \sqrt[2]{\sum_{k=1}^{K} (x_{(i,k)} - x_{(j,k)})^2}" /><br>

In summary,

1. Create the [proximity matrix](https://en.wikipedia.org/wiki/Distance_matrix) for data set for all data points in the data set <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}_i, \mathbf{x}_j \subseteq \mathbf{T}" />. This can be calculated using the [Euclidean distance](https://en.wikipedia.org/wiki/Euclidean_distance) (or [Manhattan distance](https://en.wikipedia.org/wiki/Taxicab_geometry)), where for 2 data points <img src="https://latex.codecogs.com/svg.latex?\large\color{White}d(\mathbf{x}_i, \mathbf{x}_j)" /> for <img src="https://latex.codecogs.com/svg.latex?\large\color{White}K" /> features.
2. Assign every data points to an individual cluster.
3. Find the smallest distance in the proximity matrix and merge the data points. Then update the proximity matrix.
4. Repeat step 3 until only a single cluster is left.

From step 4, we can construct a [dendrogram](https://en.wikipedia.org/wiki/Dendrogram) to find the **optimal number of clusters to choose**,

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-16-18-06-37.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-16-18-10-06.png" width="200" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2019/05/Screenshot-from-2019-05-16-18-12-55.png" width="200" height="auto" />

From this, we can visualize the steps of the hierarchical clustering clearly, where the more the distance of the vertical lines in the dendrogram, the wider the distance between the clusters.

Choosing the number of clusters will be the number of vertical lines intersected by the line drawing using the threshold. In the example, since the red dotted line intersects `2` vertical lines, we will use `2` clusters instead.

### Types of Linkage criteria

<img src="https://miro.medium.com/max/1400/1*es5FXhkbEGXzYJbljM3kwA.png" width="200" height="auto" />
<img src="https://miro.medium.com/max/1400/1*_MtnDQmsLh54vlRdo0BkcA.png" width="200" height="auto" />
<img src="https://miro.medium.com/max/1400/1*3xyaBTEqkF7EH8I_0tqfXw.png" width="215" height="auto" />
<img src="https://miro.medium.com/max/1028/1*oAKli0U57Z20-GNpcqy6AA.png" width="250" height="auto" />

(Source: [Cory Maklin, 2019](https://towardsdatascience.com/machine-learning-algorithms-part-12-hierarchical-agglomerative-clustering-example-in-python-1e18e0075019) - _From left to right, Single linkage, Complete linkage, Average linkage, and Ward linkage_)

The linkage criteria refer to how the distance between clusters is calculated during its merging process.

- **Single linkage**: Find the minimum between each data point to make them into a cluster where<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}L(\mathbf{R}, \mathbf{S}) = min_{(\mathbf{r} \subset \mathbf{R}, \mathbf{s} \subset \mathbf{S})}\{d(\mathbf{r}, \mathbf{s})\}" /><br>

- **Complete linkage**: Find the maximum between each data point to make them into a cluster where<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}L(\mathbf{R}, \mathbf{S}) = max_{(\mathbf{r} \subset \mathbf{R}, \mathbf{s} \subset \mathbf{S})}\{d(\mathbf{r}, \mathbf{s})\}" /><br>

- **Average linkage**: Find the average for all data point in each cluster to make them into a cluster where<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}L(\mathbf{R}, \mathbf{S}) = \frac{1}{N_{\mathbf{R}} \times N_{\mathbf{S}}} \sum_{\mathbf{r} \subset \mathbf{R}} \sum_{\mathbf{s} \subset \mathbf{S}} d(\mathbf{r}, \mathbf{s})" /><br>

- **[Ward linkage](https://www.stat.cmu.edu/~cshalizi/350/lectures/08/lecture-08.pdf)**: Find the sum of squared differences for all data point in each cluster to make them into a cluster. Starts with the merged cluster sum squared differences (new mean derived from merge) subtracting the subsequent clusters sum squared differences.<br><br><img src="https://latex.codecogs.com/svg.latex?\large\color{White}L(\mathbf{R}, \mathbf{S}) = \left( \sum_{\mathbf{x} \subset (\mathbf{R} \cup \mathbf{S})} (\mathbf{x} - \mathbf{\mu}_{(\mathbf{R} \cup \mathbf{S})} )^2 \right ) - \left( \sum_{\mathbf{r} \subset \mathbf{R}} (\mathbf{r} - \mathbf{\mu}_{\mathbf{R}} )^2 \right ) - \left( \sum_{\mathbf{s} \subset \mathbf{S}} (\mathbf{s} - \mathbf{\mu}_{\mathbf{S}} )^2 \right )" /><br>


## [DBScan Clustering](https://en.wikipedia.org/wiki/DBSCAN) 

<img src="https://www.datanovia.com/en/wp-content/uploads/dn-tutorials/005-advanced-clustering/figures/023-dbscan-density-based-clustering-density-based-clustering-1.png" width="250" height="auto" />

(Source: [Alboukadel Kassambara, n.d.](https://www.datanovia.com/en/lessons/dbscan-density-based-clustering-essentials/))

Density-based spatial clustering of applications with noise (DBScan) is a density-based clustering algorithm that seeks areas in the data that have a high density of observations versus areas of data that are not very dense with observations. It is able to sort data into clusters of varying shapes well, is robust to outliers, and does not require the number of clusters to be specified beforehand.

There are 2 parameters required,

- **Epsilon**: The radius of the neighbouring circle to be created around each data point to check for density.
- **Min Points**: The minimum number of data points required inside the neighbouring circle to be classified as a core point.

### Algorithmic description

<img src="https://miro.medium.com/max/5480/1*zbm_3K647rvNDmgL6HWUNQ.png" width="400" height="auto" />

(Source: [Evan Lutins, 2017](https://elutins.medium.com/dbscan-what-is-it-when-to-use-it-how-to-use-it-8bd506293818))

#### Classifying the type of Points

It starts with every data point and creates a neighbouring circle of epsilon radius around it. These points are then classified into:

- **Core point** (`>= min points`): The data point is classified as such if it contains at least the number of min points in its neighbouring circle (note that distance is calculated generally using [Euclidean distance](https://en.wikipedia.org/wiki/Euclidean_distance)).
- **Border point** (`< min points` and `> 0`): If it has data points in its neighbouring circle but less than the required number of min points in its neighbouring circle.
- **Noise point** (`= 0`): If there are no data points in its neighbouring circle.

#### Reachability and Connectivity

**Reachability** is when a data point can be accessed from another data point directly or indirectly. **Connectivity** is when 2 data points belong to the same cluster or not.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2020/03/db10.png" width="200" height="auto" />

(Source: [Abhishek Sharma, 2020](https://www.analyticsvidhya.com/blog/2020/09/how-dbscan-clustering-works/))

Point `X` is directly density-reachable from point `Y` if `Y` is a core point and if `X` belongs to and is within the neighbourhood of `Y`. In the example above, `X` is directly density-reachable from `Y`, but it is not true for the inverse.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2020/03/db11.png" width="330" height="auto" />

(Source: [Abhishek Sharma, 2020](https://www.analyticsvidhya.com/blog/2020/09/how-dbscan-clustering-works/))

Point `X` is density-reachable from point `Y` if there is a chain of points `Y > P1 > ... > Pn  > X` such that it is directly density-reachable from a core point in the chain (e.g. `P2 > X`). In the example above, `X` is density-reachable from `Y` from `Y > P3 > P2 > X`, but it is not true for the inverse.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2020/03/db12.png" width="330" height="auto" />

(Source: [Abhishek Sharma, 2020](https://www.analyticsvidhya.com/blog/2020/09/how-dbscan-clustering-works/))

Point `X` is density-connected from point `Y` if there exists a point `O` such that both `X` and `Y` are density-reachable from `O`. In the example above, both `X` and `Y` are density-reachable from `O` (from core points `A`, `B`, `O`) hence we can say `X` is density-connected from `Y`.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2020/03/db26.png" width="330" height="auto" />

(Source: [Abhishek Sharma, 2020](https://www.analyticsvidhya.com/blog/2020/09/how-dbscan-clustering-works/))

Clusters are formed when data points are density-connected to each other. Notice that noise points are ignored and aren't part of the cluster.