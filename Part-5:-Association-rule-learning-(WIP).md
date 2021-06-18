## What is [Association Rule Learning (ARL)](https://en.wikipedia.org/wiki/Association_rule_learning) in ML?

<img src="https://www.analyticsindiamag.com/wp-content/uploads/2019/02/DSefbClUIAAxfPs.jpg" width="350" height="auto" />

(Source: [Harshajit Sarmah, 2019](https://analyticsindiamag.com/understanding-association-rule-learning-its-role-in-data-mining/))

Association rule learning (ARL) is a rule-based ML method for discovering interesting relationships between variables in large databases and is intended to identify strong rules discovered in databases using some measures of interestingness. It checks for a dependency of one data item on another data item and maps accordingly.

### [Concepts](https://www.hackerearth.com/blog/developers/beginners-tutorial-apriori-algorithm-data-mining-r-implementation/)

| Transaction ID | milk | bread | butter | beer | diapers |
| -- | -- | -- | -- | -- | -- |
| 1 | 1 | 1 | 0 | 0 | 0 |
| 2 | 0 | 0 | 1 | 0 | 0 |
| 3 | 0 | 0 | 0 | 1 | 1 |
| 4 | 1 | 1 | 1 | 0 | 0 |
| 5 | 0 | 1 | 0 | 0 | 0 |

By definition, 

- Let <img src="https://latex.codecogs.com/svg.latex?\large\color{White}I = \{i_1, i_2, ..., i_n \}" /> represent the set of binary attributes known as items.
   - From the example table above, it is the columns where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}I = \{milk, bread, butter, beer, diapers\}" />.

- Let <img src="https://latex.codecogs.com/svg.latex?\large\color{White}D = \{t_1, t_2, ..., t_m \}" /> represent the set of transactions known as database. Each transaction in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}D" /> has a unique transaction ID and contains a subset of items in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}I" /> (e.g. transaction with ID `234` contains item like milk, butter, bread).
   - From the example table above, it is the transaction rows where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}D = \{\{milk,bread\}, \{butter\}, ..., \{bread\}\}" />.
   - Note that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}T \subseteq D" />, where it is a subset of the database transactions.

- Each rule is defined as an implication of the form <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X \Rightarrow Y" /> where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X, Y \subseteq I" />. 
   - Note that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X \cap Y = \emptyset" /> (meaning both sets do not contain any similar items).
   - From the example above, a rule can be <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\{butter, bread\} \Rightarrow \{milk\}" /> (as seen in transaction `4`).

#### Support

Support is an indication of how frequently an itemset appears in the database.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}supp(X) = \frac{|\{X \subseteq T\}|}{|T|}" /><br>

To interpret it, we are finding the number of transactions <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t_m" /> that contains all items of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" />.

Based on the example data set, the itemset <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\{beer,diapers\}" /> has a support of `1/5 = 0.2` since it occurs in `20%` of all transactions.

#### Confidence

Confidence is an indication of how often the rule has been found to be true.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}conf(X \Rightarrow Y) = \frac{supp(X \cup Y)}{X}" /><br>

To interpret it, we are finding the number of transactions <img src="https://latex.codecogs.com/svg.latex?\large\color{White}t_m" /> that contains all items of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> also contains <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" />.

Based on the example data set, the rule <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\{butter,bread\} \Rightarrow \{milk\}" /> has a confidence of `0.2/0.2 = 1` since it occurs in `100%` of all transactions containing butter and bread (one transaction `4`).

#### Lift

The lift of a rule is defined as the ratio of the observed support to that expected if <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" /> were independent.

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}lift(X \Rightarrow Y) = \frac{supp(X \cup Y)}{supp(X) \times supp(Y)}" /><br>

Based on the example data set, the rule <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\{milk,bread\} \Rightarrow \{butter\}\}" /> has a lift of `0.2/(0.4 * 0.4) = 1.25`.

- If the rule has a lift of `= 1`, it implies that the probability of occurrence of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> (antecedent) and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" /> (consequent) are independent of each other, which means no rule can be drawn involving these two events.
- If the rule has a lift of `> 1`, it implies the degree to which these two occurrences are dependent on one another, which makes these rules potentially useful for predicting the consequent in future data sets.
- If the rule has a lift of `< 1`, it implies that the items are a substitute to each other, meaning that the presence of one item has negative effect on the presence of the other (e.g. replacing an item in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> for another in <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" />).

#### Conviction

Conviction is the ratio of the expected frequency that <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> occurs without <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" /> (e.g. the frequency that the rule makes an incorrect prediction).

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}conv(X \Rightarrow Y) = \frac{1 - supp(Y)}{1 - conf(X \Rightarrow Y)}" /><br>

Based on the example data set, the rule <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\{milk,bread\} \Rightarrow \{butter\}\}" /> has a conviction of `(1 - 0.4)/(1 - 0.5) = 1.2`. This conviction value shows that the rule would be `20%` incorrect more often if the association between <img src="https://latex.codecogs.com/svg.latex?\large\color{White}X" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}Y" /> was purely random chance (see transaction `1` not fitting the rule, which is `1/5 = 20%` of the total transactions).

### Types of Algorithms

- **Apriori Algorithm**: Uses frequent data sets to generate association rules, and designed to work on databases that contain transactions. This algorithm uses [breadth-first search (BFS)](https://en.wikipedia.org/wiki/Breadth-first_search) and hash tree to calculate the itemset efficiently.
   - Mainly used for market basket analysis to understand products that can be bought together, or healthcare field to find drug reactions for patients.

- **Eclat Algorithm**: Stands for Equivalence Class Transformation, it uses a [Depth-first search (DFS)](https://en.wikipedia.org/wiki/Depth-first_search) to find frequent itemsets in a transaction database.
   - Performs faster execution than Apriori algorithm.

- **F-P Growth Algorithm**: Stands for Frequent Pattern, it is the improved version of the Apriori algorithm, and represents the database in the form of a tree structure known as a frequent pattern or tree, which purpose is to extract the most frequent patterns.

## [Apriori Algorithm](https://en.wikipedia.org/wiki/Apriori_algorithm)

It is an algorithm that identifies the frequent individual items in the database and extends them to larger item sets as long as these itemsets appear sufficiently often in the database. The frequent itemsets can be used to determine association rules which highlight general trends in the database (e.g. market basket analysis).

### Algorithmic description

<img src="https://slidetodoc.com/presentation_image_h/27a207aa7aa6e34fc47202a00291c1cc/image-4.jpg" width="450" height="auto" />

(Source: ["Apriori Algorithm Apriori A Candidate Generation Test Approach", n.d.](https://slidetodoc.com/apriori-algorithm-apriori-a-candidate-generation-test-approach/))

## [ECLAT Algorithm](https://www.geeksforgeeks.org/ml-eclat-algorithm)

...

## F-P Growth Algorithm

...

https://www.slideshare.net/wanaezwani/apriori-and-eclat-algorithm-in-association-rule-mining