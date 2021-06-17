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
    - Examples include [STING (Statistical Information Grid)](https://www.coursera.org/lecture/cluster-analysis/5-5-sting-a-statistical-information-grid-approach-vuf0F) and [CLIQUE (CLustering In Quest)](https://www.coursera.org/lecture/cluster-analysis/5-6-clique-grid-based-subspace-clustering-AAHTA).

## K-Means Clustering

...

## Agglomerative (Hierarchial) Clustering

...
