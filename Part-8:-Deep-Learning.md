## What is [Deep Learning (DL)](https://en.wikipedia.org/wiki/Deep_learning)?

<img src="https://www.datacatchup.com/wp-content/uploads/2019/05/image.png" width="350" height="auto" />

(Source: [fashion99.top, n.d.](https://www.fashion99.top/ProductDetail.aspx?iid=113057877&pr=44.99))

DL is a branch of ML that is implementing through large Artificial Neural Networks (ANN) of over 100 layers, and training such networks requires lots of labeled data and computational power. Its methods are based on learning data representations as opposed to task-specific algorithms, and learnings can be supervised, semi-supervised or unsupervised (and can be implemented in NLP or Reinforcement Learning).

### Why Deep Learning?

<img src="https://blog.bismart.com/hs-fs/hubfs/02-MachinelearningVSDeeplearning_Mesa%20de%20trabajo%201%20copia%202_Mesa%20de%20trabajo%201%20copia%202.jpg?width=3509&name=02-MachinelearningVSDeeplearning_Mesa%20de%20trabajo%201%20copia%202_Mesa%20de%20trabajo%201%20copia%202.jpg" width="430" height="auto" />

(Source: [blog.bismart.com, n.d.](https://blog.bismart.com/en/difference-between-machine-learning-deep-learning))

The need for DL comes when the volume of data increases, and ML techniques no matter how optimized becomes inefficient in terms of performance and accuracy. It is used in [image classification](https://www.analyticsvidhya.com/blog/2020/10/create-image-classification-model-python-keras/), [NLP](https://medium.com/dair-ai/deep-learning-for-nlp-an-overview-of-recent-trends-d0d8f40a776d), [speech recognition](https://www.analyticsvidhya.com/blog/2021/01/introduction-to-automatic-speech-recognition-and-natural-language-processing/) and [recommendation systems](https://towardsdatascience.com/deep-learning-based-recommender-systems-3d120201db7e) for example.

<img src="https://i.ytimg.com/vi/YMsci1HYDjs/maxresdefault.jpg" width="600" height="auto" />

(Source: [Victor Lavrenko, 2015](https://www.youtube.com/watch?v=YMsci1HYDjs) - _Rough idea of encoding the features_)

As described by [Yann LeCun, Yoshua Bengio & Geoffrey Hinton, Deep Learning, Nature](https://www.nature.com/articles/nature14539),

> Deep learning allows computational models that are composed of multiple processing layers to learn representations of data with multiple levels of abstraction. It discovers intricate structure in large data sets by using the backpropagation algorithm to indicate how a machine should change its internal parameters that are used to compute the representation in each layer from the representation in the previous layer.

The **distinct differences between ML** is that DL is that in ML, features are provided manually whereas DL learns features directly from the data (remember the definition of a feature as an individual measurable property or characteristic of a phenomenon - e.g. age, sex, height etc.).


## [Artificial Neural Networks (ANN)](https://en.wikipedia.org/wiki/Artificial_neural_network)

<img src="https://www.researchgate.net/profile/Facundo-Bre/publication/321259051/figure/fig1/AS:614329250496529@1523478915726/Artificial-neural-network-architecture-ANN-i-h-1-h-2-h-n-o.png" width="400" height="auto" />

(Source: [Facundo Bre et., 2017](https://www.researchgate.net/publication/321259051_Prediction_of_wind_pressure_coefficients_on_building_surfaces_using_Artificial_Neural_Networks))

It starts with the **Neural Network**, which contains the **Input layer** - which takes in the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{x}" />-values and its features (e.g. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}x_i" />), the **Hidden layers** which contains **Neurons** with randomized weights for each features, and finally the **Output layer**, which classifies the value into the relevant prediction classes.

<img src="https://3.bp.blogspot.com/-aJO1rNOyXSA/Whb4igsgG4I/AAAAAAAACdk/iI4sGpUX72UQfOS7dmD38U8kdgGz-km_wCLcBGAs/s1600/Neuron-Machine%2Blearning-Shivlu%2BJain.JPG" width="450" height="auto" />

(Source: [Shivlu Jain, 2017](http://www.mplsvpn.info/2017/11/what-is-neuron-and-artificial-neuron-in.html))

The artifical **Neuron** infers from the [human brain](https://en.wikipedia.org/wiki/Neuron) cells (neuron) contained in the brain, that is surrounded by dendrites which receive signals from other neurons, and these signals are summed and forwarded to axons, and thereafter fired to the next neurons via the synapses if it exceeds a particular limit.

The **Neural Network** can be interpreted as the brain which contains the artifical **Neurons**.

<img src="https://editor.analyticsvidhya.com/uploads/36797d11.jpg" width="435" height="auto" />

(Source: [SION, 2021](https://www.analyticsvidhya.com/blog/2021/05/a-comprehensive-tutorial-on-deep-learning-part-1/)) 

In each **Neuron**, just like it's biological counterpart, it receives an input, processes it and generates an output which is either sent to other Neurons for further processing or it becomes the final output.

Each input gets multiplied by a **Weight**, which is initialized randomly and updated during the model training process. After training, the network assigns higher Weight to the input it considers more important as compared to the ones which are less important. 

As this process continues, the Neuron that are important gets "activated" and the non-important ones gets "deactivated" (which are simply percentages), sending "signal" to the next Neuron in the next layer (e.g. `0.0001 * 0.00002` will result in a lower "activation" value compared to `0.1 * 0.2` as the process goes on). 

In addition to the Weights, another linear component is applied to the input called the **Bias**, to change the range of weight multiplied input. The **Activation Function** then takes in the sum of the Weights applied to previous computed output (or initial input) and the bias to return its current Neuron output.

This Bias is useful as say for example, setting bias greater than `10` would cause weights `> 10` to be activated. Hence, the Bias tells how much the weighted sum needs to be meaningfully activated.

<img src="https://osghaffar.github.io/images/table.png" width="200" height="auto" />

(Source: [Omar Ghaffar, 2018](https://osghaffar.github.io/XOR-neural-networks-part-1/))

Another way to think of it is the XOR gate (explained in [details here](https://osghaffar.github.io/XOR-neural-networks-part-1/)), where if all the inputs received in the Neuron is `0`, the result is `0`, and if there's any input that is `1`, the result is `1` (_maybe `0` depending on Weight and Bias calculations applied on inputs_).

<img src="https://ars.els-cdn.com/content/image/3-s2.0-B9780444528551500155-f14-14-9780444528551.jpg" width="300" height="auto" /> 
<img src="https://images.deepai.org/django-summernote/2019-06-06/5c17d9c2-0ad4-474c-be8d-d6ae9b094e74.png" width="300" height="auto" />

(Source: [M. Kounelakis et., 2007](https://www.sciencedirect.com/topics/veterinary-science-and-veterinary-medicine/multilayer-perceptron)) (Source: [DeepAI.org, n.d.](https://deepai.org/machine-learning-glossary-and-terms/feed-forward-neural-network))

One of the most common example of ANN is the [Multi-Layer Perceptron (MLP)](https://en.wikipedia.org/wiki/Multilayer_perceptron) - a class of the [Feedforward NN](https://en.wikipedia.org/wiki/Feedforward_neural_network), where each Neuron is connected to all Neurons in each layer(s).


### Creating the Neural Network

<img src="https://www.researchgate.net/publication/303744090/figure/fig3/AS:368958596239360@1464977992159/Feedforward-Backpropagation-Neural-Network-architecture.png" width="330" height="auto" />
<img src="https://st11.ning.com/topology/rest/1.0/file/get/3388408048?profile=RESIZE_710x" width="450" height="auto" />

(Source: [Jacinta Chan et., 2016](https://www.researchgate.net/publication/303744090_Forecasting_East_Asian_Indices_Futures_via_a_Novel_Hybrid_of_Wavelet-PCA_Denoising_and_Artificial_Neural_Network_Models)) (Source: [Ajit Jaokar, 2019](https://www.datasciencecentral.com/profiles/blogs/an-elegant-way-to-represent-forward-propagation-and-back))

> Recall the terminologies and concepts covered [here](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#training-validation-and-test-datasets), and remember the [gradient descent algorithm](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#gradient-descent-algorithm).

The steps to [making a Neural Networks starts with](https://towardsdatascience.com/neural-net-from-scratch-using-numpy-71a31f6e3675),

1. Defining Network structure, such as the number of input, hidden and output layers, and neurons per layers.
2. Initialise the model’s parameters, such as the weight and the biases randomly. _Do not set large initial weight as it will lead to slower learning._
3. For each epoch,
   1. Implement **Forward Propagation**, the process which a Neural Network takes input data and keeps producing another value through all the subsequent layers, which implies that the network is "connected". For each Forward Propagation in each Neuron <img src="https://latex.codecogs.com/svg.latex?\large\color{White}j" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> prior outputs (or inputs),<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j = f_{act}\left(\sum_{i=1}^{n} (w_{(i,j)} \times o_i + b\right)" /><br>
      Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f" /> is the Activation Function, <img src="https://latex.codecogs.com/svg.latex?\large\color{White}o_i" /> the output for the previous computed output (or initial input), <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_i" /> the weight applied and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}b" /> the bias.
   2. Compute the loss using the output into a loss function. For example, using the [Binary Cross-Entropy loss function](https://gombru.github.io/2018/05/23/cross_entropy_loss/) (log-likelihood method for error estimate) for the Sigmoid Activation Function, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> is the number of training examples,<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}J(\mathbf{w}, \mathbf{b}) = - \frac{1}{m} \left( \sum_{i=0}^{m} y_i \times log(a_i) + (1- y_i) \times log(1 - a_i) \right)" /><br>

      For the Softmax Activiation Function, the Categorial Cross-Entropy loss function is used as,

      <img src="https://gombru.github.io/assets/cross_entropy_loss/softmax_CE_pipeline.png" width="400" height="auto"/>

      (Source: [Raúl Gómez, 2018](https://gombru.github.io/2018/05/23/cross_entropy_loss/))

      For ReLU and other Activation Functions, [Mean Squared Error (MSE) loss function might be used instead](https://towardsdatascience.com/deep-learning-which-loss-and-activation-functions-should-i-use-ac02f1c56aa8).

   3. Implement **Backward Propagation**, the process where the gradients - derivative of loss computed with regards to weights and parameters of the Neural Network are computed. It starts with computing the gradient of the parameters of the last layer, which computed gradient is used to compute the gradients of the prior layer and so on. 

      In summary, the information flows from right to left, compared to the Forward Propogation which starts from left to right. 

      As the gradients of the layer is found, the subsequent weight also gets updated by the gradient descent process (algorithms such as [Adaptive Moment Estimation (AdaM) is usually preferred over the Stocashtic Gradient Descent (SGD)](https://medium.com/mdr-inc/from-sgd-to-adam-c9fce513c4bb), for [more read here](https://ruder.io/optimizing-gradient-descent/)). 

      Note that SGD [is different](https://www.geeksforgeeks.org/difference-between-batch-gradient-descent-and-stochastic-gradient-descent/) from Gradient Descent. 

      For each Backward Propagation, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\alpha" /> is the learning rate (slope of descent),<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w} := \mathbf{w} - \alpha \frac{\partial J(\mathbf{w}, \mathbf{b})}{\partial(\mathbf{w}, \mathbf{b})}" /><br>

Remember that every Neurons contains the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" />-weights (corresponding to the number of <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> features), and these weighted values gets passed on to the next layer Neurons (e.g. <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}_n \cdot \mathbf{x}" />), which the eventual output layer returns the number of final "features" depending on the number of neurons in the last hidden layer.

<img src="https://miro.medium.com/max/600/1*iNPHcCxIvcm7RwkRaMTx1g.jpeg" width="300" height="auto" />
<img src="https://i.imgur.com/uqKsueE.jpeg" width="330" height="auto" />

(Source: [Agnes Sauer, 2020](https://morioh.com/p/15c995420be6)) (Source: [@alkasm, 2017](https://stackoverflow.com/questions/46569899/gradient-descendent-coust-increass-by-each-iteraction-in-linear-regression-with))

The gradient descent phase would reduce the derivative at each backpropagation which further gets in the chain of layers until convergence (reducing the weight size helps in reducing step size). Large step sizes can result in cost like `<` and `>` than prior cost value.

The final output of the <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" />-features prediction would be provided, and it's up to one to decide what to do with the values.

For example, one may take an average of the total prediction values and apply it using the Unit Step (or Binary Step) function to evaluate or classify if it belongs to a class in a boolean manner (`0` or `1`).

Sometimes due to imbalanced data, the threshold of the sigmoid function doesn't return `0.5`, so another method is to `(max + min) / 2`. However, there are other [better strategies](https://www.analyticsvidhya.com/blog/2020/07/10-techniques-to-deal-with-class-imbalance-in-machine-learning/) to handle such scenarios.

## Types of [Activation Functions](https://en.wikipedia.org/wiki/Activation_function)

### [Binary Step Function](https://en.wikipedia.org/wiki/Heaviside_step_function)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153604/step2.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153723/step-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

This could be used as a threshold based classifier if the neuron should be activated based on the value from the linear transformation. 

This function is useful for creating a binary classifier.

The mathematical function is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}0, & x < 0 \\1, & x \geq 0\end{cases}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = 0\ \ \forall x" /><br>

During the Backward Propagation, the weights and biases are not updated since the gradient of the function is `0` (which can be a hindrance in the Backward Propagation process because there are no adjustments and gradient descent won’t be able to make a progress in updating the weights). 

### [Linear Function](https://en.wikipedia.org/wiki/Linear_function)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17154239/linear.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17154325/linear-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The mathematical function is (where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> is a constant value),

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = ax" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = a\ \ \forall x" /><br>

During the Backward Propagation process, the updating factor for all the weights and biases will be the same as the gradient is a constant which does not depend on the input value at all, hence the Neural Network will not really improve as the gradient is the same for every iteration and not be able to train well and capture complex patterns from the data. 

This would be ideal for simple tasks where [interpretability](https://en.wikipedia.org/wiki/Interpretability) is desired.

### [Sigmoid Function](https://en.wikipedia.org/wiki/Sigmoid_function)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17154935/sigmoid.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17155643/sigmoid-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

This is one of the most widely used non-linear function, and it transforms the values between the range `0` to `1`.

The mathematical function is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\sigma(x) = \frac{1}{1 + e^{-x}}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \sigma(x)" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = \sigma(x) \times (1 - \sigma(x))\ \ \forall x" /><br>

The gradient values as seen is significant for range `-3` to `3` and gets flatter in other regions, which implies that values greater than `3` or less than `-3`, we will have very small gradients, hence as the gradient values approaches `0`, the network isn't really learning.

#### [Sofmax Function](https://en.wikipedia.org/wiki/Softmax_function)

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}{\sigma}_j(\mathbf{z}) = \frac{e^{z_j}}{\sum_{k=1}^{K} e^{z_k}}\ \ \forall j \in [0, K]" /><br>

The Softmax is a combination of multiple sigmoids, which each values return between `0` to `1`, expressing probabiltiies of a data point belonging to a particular class (hence used for binary classification problems). 

It is used for multiclass classification problems which returns the probability for a datapoint belonging to each individual class.

### [Tanh Function](https://en.wikipedia.org/wiki/Hyperbolic_functions)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17160043/tanh1.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17160351/tanh-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The tanh function is similar to the sigmoid function except that it is symmetric around the origin, with range of values from `-1` to `1`.

The mathematical function is, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}\textup{tanh}(x) = 2 \sigma(2x) - 1" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \textup{tanh}(x)" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = 1 - \textup{tanh}^{2}(x)\ \ \forall x" /><br>

The gradient of the tanh function is steeper compared to the sigmoid function. Since it is centered around `0` (symmetrical from `-1` to `1`), it is preferred as it does not restrict the gradients to move in a certain direction (e.g. only positive).


### [ReLU Function](https://en.wikipedia.org/wiki/Rectifier_(neural_networks))

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17160725/relu.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17160955/relu-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The Rectified Linear Unit (ReLU) function, unlike other Activation Functions, does not activate all Neurons at the same time, as the Neurons will only be deactivated if the output of the linear transformation is less than `0`. 

Since only a certain number of Neurons are activated, it makes the computation more efficient compared to the rest of the Activation Functions.

During the Backward Propagation process, the weights and biases for some Neurons will not be updated.

The mathematical function is, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}x, & x \geq 0 \\0, & x < 0\end{cases}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = \begin{cases}1, & x \geq 0 \\0, & x < 0\end{cases}" /><br>

#### Leaky ReLU Function

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17161552/leaky-relu.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17161626/leaky-relu-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The mathematical function is, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}x, & x \geq 0 \\0.01x, & x < 0\end{cases}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = \begin{cases}1, & x \geq 0 \\0.01, & x < 0\end{cases}" /><br>

Instead of defining `0` for negative values, it produces an extremely small linear component, which would no longer produce dead Neurons in that region (except less active).

#### Parameterised ReLU Function

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/prelu.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The mathematical function is, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}x, & x \geq 0 \\ax, & x < 0\end{cases}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = \begin{cases}1, & x \geq 0 \\a, & x < 0\end{cases}" /><br>

The "constant" value <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a" /> is a "trainable" parameter that can be learnt for faster and more optimum convergence.

#### Exponential ReLU Function

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/elu-and-relu.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

The mathematical function is, 

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}x, & x \geq 0 \\a(e^{-x} - 1), & x < 0\end{cases}" /><br>

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f^{'}(x) = \begin{cases}1, & x \geq 0 \\-ae^{-x}, & x < 0\end{cases}" /><br>

Compared to the Parametric and Leaky ReLU, instead of a straight line, it uses a log curve for defining the negative values, and is shown to obtain higher classification accuracy than ReLU.


## [Convolutional Neural Networks (CNN)](https://en.wikipedia.org/wiki/Convolutional_neural_network)

<img src="https://lilianweng.github.io/lil-log/assets/images/visual_cortex_system.png" width="550" height="auto" />

(Source: [Lilian Weng, 2017](https://lilianweng.github.io/lil-log/2017/06/21/an-overview-of-deep-learning.html))

CNN is a type of Feed-Forward ANN, which connectivity pattern between its neurons is inpsired by the organization of the [**visual cortex system**](https://en.wikipedia.org/wiki/Visual_cortex). 

The primary visual cortex (V1) does edge detection out of the raw visual input from the retina.

The secondary visual cortex (V2) receives the edge features from V1 and extracts simple visual properties such as orientation, spatial frequency and color.

The visual area (V4), like V2 handles orientation, spatial frequency and color, but is tuned for object features of intermediate complexity such as simple geometric shapes. It also receives direct input from V1.

The Inferior temporal Gyrus (IT) then processes and recognizes the information of "what" something is (such as faces).


### Convolution Layer

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-21-02.png" width="400" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-30-40.png" width="200" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

For example, like the V1, we want to detect the edges from the images. To do so, we take only 1-channel image (`6` × `6`), where grayscale pixels range from `0` (black) - `255` (white).

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-29-56.png" width="350" height="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-34-48.png" width="90" height="auto" /> 
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-39-14.png" width="90" height="auto" /> 

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-41-32.png" width="130" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

Next, we **convolve** this (`6` × `6`) matrix with a (`3` × `3`) **filter** (also known as the **kernel**), which would result in a (`4` × `4`) image. For example in above, we show only 2 steps of the process where each segment of the matrix is multiplied with the filter (blue matrices). Doing so for all the segments of the matrix should result in the above (last matrix).

<img src="https://miro.medium.com/max/1000/1*GcI7G-JLAQiEoCON7xFbhg.gif" width="250" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53) - _Animated idea of the convolution operation_)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-15-47-38.png" width="380" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

To understand how the above filter works, the higher pixel values represents the brighter portion of the image and the lower pixel values represents the darker portions. Using this derivation gives us the vertical edge in an image.

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-16-36-28.png" width="230" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-16-41-35.png" width="230" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

These are examples of several other filters that can be used to detect edges.

<img src="https://miro.medium.com/max/666/1*noYcUAa_P8nRilg3Lt_nuA.png" width="450" height="auto" />

(Source: [Ayeshmantha Perera, 2018](https://ayeshmanthaperera.medium.com/what-is-padding-in-cnns-71b21fb0dd7))

<img src="https://miro.medium.com/max/790/1*nYf_cUIHFEWU1JXGwnz-Ig.gif" width="200" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53))

From the above examples, we see that after the convolutional operation, the size of the image matrix shrinks, and the pixels present in the corner of the image are used only a few number of times during the operation as compared to the central pixels, which leads to information loss.

The solution is to append **paddings** (aka additional borders), such as adding 1-pixel all around the edges, making a (`8` × `8`) matrix which would result in the original (`6` × `6`) matrix size after the operation.

| Input | Padding | Filter size | Output |
| -- | -- | -- | -- |
| `n` × `n` | `p` | `f` × `f` | `(n + 2p - f + 1)` × `(n + 2p - f + 1)`

The common choice for padding `p` size can be `p = (f - 1) / 2`. Using padding is known as **Same** padding and no padding is **Valid** padding.

<img src="https://image.slidesharecdn.com/unsupervisedlearningrepresenationwithdcgan-170608192900/95/unsupervised-learning-represenation-with-dcgan-13-638.jpg?cb=1496950222" width="450" height="auto" />

(Source: [Shyam Krishna Khadka, 2017](https://www.slideshare.net/shyamkkhadka/unsupervised-learning-represenation-with-dcgan))

Another form of convolution is the **strided convolution**, we take `s + 1` steps instead of `1`, both in the horizontal and vertical directions separately, leading into,

| Input | Padding | Stride Step | Filter size | Output |
| -- | -- | -- | -- | -- |
| `n` × `n` | `p` | `s` | `f` × `f` | `[(n + 2p - f) / (s + 1)]` × `[(n + 2p - f) / (s + 1)]`

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-07-18-20-14.png" width="350" height="auto" />
<img src="https://miro.medium.com/max/1000/1*15yDvGKV47a0nkf5qLKOOQ.png" width="300" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/)) (Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53))

For scenarios where instead of a 2D-input image, we have a 3D-input image, we use a (`n` × `n` × `d`) filter.

For example of a (`6` × `6` × `3`) image, we use a (`3` × `3` × `3`) filter instead.

<img src="https://miro.medium.com/max/652/1*NsiYxt8tPDQyjyH3C08PVA@2x.png" width="150" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53))

Since there are 3 channels in the input, the filter will also have 3 channels, and it should result in a (`4` × `4`) matrix. 

The first element output is the sum of the element-wise product of the first 27 values from the input (`9` values from each channel) and `27` values from the filter. The subsequent operations is then done to the rest of the matrix.

<img src="https://miro.medium.com/max/1400/1*ciDgQEjViWLnCbmX-EeSrA.gif" width="550" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53) - _Animated idea of the convolution 3D operation_)

It can be represented as (where `nc` is the number of channels and `nf` the number of filters),

| Input | Padding | Stride Step | Filter size | Output |
| -- | -- | -- | -- | -- |
| `n` × `n` × `nc` | `p` | `s` | `f` × `f` × `nc` | `[(n + 2p - f) / (s + 1)]` × `[(n + 2p - f) / (s + 1)]` × `nf` |

These can be eventually formatted as a layer in the ANN where,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j = f_{act}(\mathbf{w} \cdot o_j + \mathbf{b})" />

Using the above example of (`6` × `6` × `3`) input <img src="https://latex.codecogs.com/svg.latex?\large\color{White}o_j" />, the (`3` × `3` × `3`) filters are the weights <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w}" />. These activations from layer 1 act as the input for layer 2 and so on. 

The number of parameters in the case of CNN is independent of the size of the image size, as it depends on the filter size instead.

Since we have 3 (`3` × `3`) filters, and there is a bias term for each filter, the total number of parameters is `3(3 * 3) + 3 = 30`.

The following is the hyperparameters for the layer,

- `f`: The filter size.
- `p`: The padding size.
- `s`: The stride step size.
- `nf`: The number of filters.

### Pooling Layer

<img src="https://miro.medium.com/max/792/1*uoWYsCV5vBU8SHFPAPao-w.gif" width="300" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53) - _Animation of pooling_)

Pooling layers are generally used to reduce the size of the inputs and hence speed up the computation. 

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-12-46-27.png" width="120" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-12-50-40.png" width="250" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/)) 

For the example above, for each consecutive (`2` × `2`) block, we take the max number (this is known as max pooling), and applied a filter of size `2` and stride size `2`.

<img src="https://miro.medium.com/max/1000/1*KQIEqhxzICU7thjaQBfPBQ.png" width="250" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53))

There are 2 types of pooling,

- **Max Pooling**: Returns the maximum value from the portion of the image covered by the kernel.
- **Average Pooling**: Returns the average of all the values from the portion of the image covered by the kernel.

Max pooling is generally preferred as it performs as a noise suppresent, since it discards the noisy activations altogether and performs de-noising along with dimensionality reduction. 

The following is the hyperparameters for the layer,

- `f`: The filter size.
- `s`: The stride step size.
- Using max or average pooling.

### Flattening Layer

<img src="https://miro.medium.com/max/1400/1*IWUxuBpqn2VuV-7Ubr01ng.png" width="450" height="auto" />

(Source: [Jiwon Jeong, 2019](https://towardsdatascience.com/the-most-intuitive-and-easiest-guide-for-convolutional-neural-network-3607be47480))

Before the data gets classified, the data needs to be converted into a 1-dimensional array to input to the next layer. It flattens the output of the convolutional layer to create a single long feature vector, and is connected to the final classification model (fully connected layer). Think of it as putting all the pixel data into one line to make connections with the final layer.


### Fully Connected Layer

<img src="https://miro.medium.com/max/1400/1*uAeANQIOQPqWZnnuH-VEyw.jpeg" width="550" height="auto" />

(Source: [Sumit Saha, 2018](https://towardsdatascience.com/a-comprehensive-guide-to-convolutional-neural-networks-the-eli5-way-3bd2b1164a53))

Putting it all together, the fully connected layer is the Neural network that translates into the category of classification (e.g. cat or dog?).


### Types of networks

These are the common types of networks,

#### [LeNet-5](https://en.wikipedia.org/wiki/LeNet)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-14-56-03.png" width="600" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/)) 

This takes a grayscale image as an input, and passes through a combination of convolution and pooling layers, which output will be passed through the fully connected layers and classified into the corresponding classes.

- **Parameters**: `60` k
- **Activation function**: Tanh

The example flow is,

```
1. Convolution
2. Pooling
3. Convolution
4. Pooling
5. Fully connected (L1)
6. Fully connected (L2)
7. Output
```

#### [AlexNet](https://en.wikipedia.org/wiki/AlexNet)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-09-20.png" width="600" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/)) 

Similar to LeNet except with more convolution and pooling layers.

- **Parameters**: `60` million
- **Activation function**: ReLu

#### [VGG-16](https://www.geeksforgeeks.org/vgg-16-cnn-model/)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-18-12.png" width="600" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/)) 

The underlying idea behind was to use a much simpler network by having convolution layers that have (`3` × `3`) filters with a stride of `1`. The max pool layer is used after each convolution layer with a filter size of `2` and a stride of `2`.

- **Parameters**: `138` million
- **Activation function**: ReLu

### [Residual Neural Network (ResNet)](https://en.wikipedia.org/wiki/Residual_neural_network)

<img src="https://miro.medium.com/max/868/0*sGlmENAXIZhSqyFZ" width="300" height="auto" />

(Source: [Connor Shorten, 2019](https://towardsdatascience.com/introduction-to-resnets-c0a830a288a4)) 

<img src="https://cdn-images-1.medium.com/max/1460/1*FWy4STsp8k0M5Yd8LifG_Q.png" width="500" height="auto" />

(Source: [@thebrownviking20, 2018](https://www.kaggle.com/thebrownviking20/intro-to-recurrent-neural-networks-lstm-gru))

There are problems like [vanishing gradient problem](https://en.wikipedia.org/wiki/Vanishing_gradient_problem), where some gradients through the process of repeated multiplication gets reduced and completely vanish, resulting in decay of information over time, as no learning is taking place with no gradients. To resolve this, whilst training deep networks, we can use **Residual blocks** to help in the training to reduce such problems.

For example, this the general flow of calculating activations,

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-35-36.png" width="230" height="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-43-30.png" width="500" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

To add residuals, we derive to,

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-48-18.png" width="500" height="auto" />

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-45-33.png" width="500" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

Which results in this equation,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j = f_{act}(\mathbf{w} \cdot o_j + \mathbf{b} + o_{j - 2})\ \ \forall j \geq 2" /><br>

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2018/12/Screenshot-from-2018-12-10-15-50-21.png" width="400" height="auto" />

(Source: [PULKIT SHARMA, 2018](https://www.analyticsvidhya.com/blog/2018/12/guide-convolutional-neural-network-cnn/))

The benefits of using such is that the training error does not increase as more layers are added (causing information loss).


## [Recurrent neural network (RNN)](https://en.wikipedia.org/wiki/Recurrent_neural_network)

<img src="https://miro.medium.com/max/627/1*go8PHsPNbbV6qRiwpUQ5BQ.png" width="450" height="auto" />

(Source: [Lilian Weng, 2017](https://aditi-mittal.medium.com/understanding-rnn-and-lstm-f7cdf6dfc14e))

The model's chain-like nature intuitively relates to sequences and lists. It processes one element in the sequence at one time step, which result is passed to the next to facilitate the compution of the next element.

In short, it uses their internal state (memory) to process sequences of inputs, which enables it to process long sequential data to tackle tasks with context spreading in time. 

One example is reading a Wikipedia article, where the model reads character by character and predicts the following words given the context.

<img src="https://cdn-images-1.medium.com/max/600/1*f3O3GIYIWRZB0PPpP0eb9g.gif" width="550" height="auto" />

(Source: [BAI3, 2021](https://www.analyticsvidhya.com/blog/2021/06/a-visual-guide-to-recurrent-neural-networks/))

Another example of its use-case is in NLP, where each sentence can have a variable number of tokens. For example, the sentence "Delightful place to have dinner" results in 5 token, but "Food was nice but service wasn’t’" is 6, resulting in a mismatch. Even using the maximum sentence token length may also create astronomically high number of parameters making it least performant.

Here's a basic idea of a RNN cell,

<img src="https://datascience-enthusiast.com/figures/rnn_step_forward.png" width="550" height="auto" />

(Source: [Fisseha Berhane, n.d.](https://datascience-enthusiast.com/DL/Building_a_Recurrent_Neural_Network-Step_by_Step_v1.html))

In RNN, you have multiple repetitions of the same cell. For example, a sentence "Delightful place to have dinner" becomes `x1 = "Delightful"`, `x2 = "place"`, `x3 = "to"`, `x4 = "have"`, `x5 = "dinner"` (means `4` time steps).

Below is an example,

<img src="https://cdn-images-1.medium.com/max/800/1*FDRQz1wcw-kyr55rA-0P4A.gif" width="500" height="auto" />

(Source: [BAI3, 2021](https://www.analyticsvidhya.com/blog/2021/06/a-visual-guide-to-recurrent-neural-networks/))

<img src="https://lilianweng.github.io/lil-log/assets/images/encoder-decoder-example.png" width="400" height="auto" />

(Source: [Lilian Weng, 2018](https://lilianweng.github.io/lil-log/2018/06/24/attention-attention.html))

One familar example can be used is translation, that is done using the [Encoder and Decoder model (e.g. Seq2seq)](https://en.wikipedia.org/wiki/Seq2seq), which contains 2 parts,

- **Encoder** that processes input sequence and compresses the information into a context vector (aka sentence embedding/"thought" vector) of a fixed length. It is expected to be a good summary of the meaning of the whole source sequence.
- **Decoder** that emits the transformed output.

(One disadvantage is that _it requires a fixed length_)

However, RNN suffers from short-term memory. If the sequence is long enough, there might be a problem carrying information from earlier time steps to later ones and it may leave out important information from the beginning - this is a result of vanishing gradient as mentioned earlier.

<img src="https://cdn-images-1.medium.com/max/800/1*d9cDMmLmqKYAAAKkI7eOjA.png" width="500" height="auto" />

(Source: [BAI3, 2021](https://www.analyticsvidhya.com/blog/2021/06/a-visual-guide-to-recurrent-neural-networks/))

The solution to tackle these vanishing gradient problem is to use LSTM and GRU RNN units.

### [Long Short-term Memory (LSTM)](https://en.wikipedia.org/wiki/Long_short-term_memory)

<img src="https://datascience-enthusiast.com/figures/LSTM.png" width="650" height="auto" />

(Source: [Fisseha Berhane, n.d.](https://datascience-enthusiast.com/DL/Building_a_Recurrent_Neural_Network-Step_by_Step_v1.html))

This contains the following components,

- **Forget gate**: Keeps track of the memory to forget. For example in a sentence, if the subject changes from a singular word to a plural word, get rid of the previously stored memory value.

- **Update gate**: Updates to reflect the latest state. For example in a sentence, if the new subject is plural, update the subject to become plural.

- **Output gate**: Decides what the output should be given out.

The previously factored importance would get reflected into the next subsequent time states.

### [Gated Recurrent Unit (GRU)](https://en.wikipedia.org/wiki/Gated_recurrent_unit)

<img src="https://www.researchgate.net/publication/339094287/figure/fig4/AS:855921337053186@1581078957497/The-structure-diagram-of-Gate-Recurrent-Unit-GRU-The-input-of-reset-gate-R-and.ppm" width="450" height="auto" />

(Source: [Liqing Wei et., 2020](https://www.researchgate.net/publication/339094287_Prediction_of_Driver's_Attention_Points_Based_on_Attention_Model))

This contains the following components,

- **Update gate**: Similar to the forget gate of an LSTM. It decides what information to throw away and add.

- **Reset gate**: Decides how much past information to forget.

## [Generative Adversarial Network (GAN)](https://developers.google.com/machine-learning/gan/gan_structure)

<img src="https://cdn-images-1.medium.com/max/1600/1*tUhgr3m54Qc80GU2BkaOiQ.gif" width="500" height="auto" />

<img src="https://cdn-images-1.medium.com/max/1600/1*5DG4hHjxAyWTfV1J3mRH_A.png" width="400" height="auto" />

(Source: [Ajay Uppili Arasanipalai, 2019](https://blog.floydhub.com/gans-story-so-far/) - _1st being the process of each epoch generating a new fake data, and 2nd a result of such_)

The idea is to use two neural networks, pitting one against the other (thus the "adversarial"), in order to generate new, synthetic instances of data that can pass for real data. They are used widely in image generation, video generation and voice generation.

These are the few ways GAN can be used too, such as translating text into images or faces into emoji,

<img src="https://editor.analyticsvidhya.com/uploads/37782text-image-translation.PNG" width="400" height="auto" />

<img src="https://editor.analyticsvidhya.com/uploads/12712photos-to-emoji.PNG" width="400" height="auto" />

(Source: [HARSH_DHAMECHA, 2021](https://www.analyticsvidhya.com/blog/2021/06/a-detailed-explanation-of-gan-with-implementation-using-tensorflow-and-keras/))

It is made up of 2 components, the **Generator** that generates new data instances, and the **Discriminator** that tries to distinguish the generated/fake data from the real dataset.

<img src="https://editor.analyticsvidhya.com/uploads/68909architecture.PNG" width="600" height="auto" /> 

(Source: [HARSH_DHAMECHA, 2021](https://www.analyticsvidhya.com/blog/2021/06/a-detailed-explanation-of-gan-with-implementation-using-tensorflow-and-keras/))

The Discriminator algorithm tries to classify the input data, and predict the label or category the data belongs. They are concerned soley with the correlation. The Generator algorithm does the opposite, it simply attempts to predict features based on a given label.

The Generator network is fed noise (e.g. random distribution) generates fake data from the noise before it is inputted to the Discrimator.

1. **Phase 1**: Generator is fed random data, and creates some random images given to the Discriminator, which then takes classifies these fake noises using the random images and actual iamges. The difference between the predicted and actual results are backpropagated through the network and the weights of the Disciminator is updated (note that the Generator is not trained or updated in this phase).

2. **Phase 2**: The produced fake images are then given to the Discrimator again and this time, real images are not given for comparison. The Generator learns by tricking the Discriminator into outputting false positives, and the Discriminator outputs probabilities which are assessed against the actual results and the weights updated from the prior backpropagation (note that the Discrimanator is not trained or updated in this phase).


<img src="https://www.researchgate.net/profile/Seiichi-Uchida/publication/333207236/figure/fig1/AS:760476535369728@1558323143100/Overview-of-the-GAN-framework.ppm" width="400" height="auto" />

(Source: [Seiichi Uchida et., 2019](https://www.researchgate.net/publication/333207236_Biosignal_Generation_and_Latent_Variable_Analysis_with_Recurrent_Generative_Adversarial_Networks))

However, in some cases, the Generator produces only a single sample, and learns to trick the Discriminator with a single image or a few images to believe as real image. 

Another involves the generator and discriminator oscillating during training, rather than converging to a fixed point. If one agent becomes much more powerful than the other, the learning signal to the other agent becomes useless, and the system does not learn. 

One of the methods to improve such is to use Deep Convolution GAN.


## [Autoencoders](https://blog.keras.io/building-autoencoders-in-keras.html)

<img src="https://miro.medium.com/max/600/1*nqzWupxC60iAH2dYrFT78Q.png" width="450" height="auto" />

(Source: [Deepak Birla, 2019](https://medium.com/@birla.deepak26/autoencoders-76bb49ae6a8f))

<img src="https://blog.keras.io/img/ae/autoencoder_schema.jpg" width="400" height="auto" />

(Source: [Francois Chollet, 2016](https://blog.keras.io/building-autoencoders-in-keras.html))

<img src="https://www.jeremyjordan.me/content/images/2018/03/Screen-Shot-2018-03-07-at-8.24.37-AM.png" width="450" height="auto" />

(Source: [JEREMY JORDAN, 2018](https://www.jeremyjordan.me/autoencoders/) - _ANN view_)

Auto-encoding is a data compression algorithm.

They are data-specific, meaning they will only be able to compress data similar to what they have been trained on. 

They are also lossy, which means that the decompressed outputs will be degraded compared to the original inputs (similar to MP3 or JPEG compression) as opposed to lossless compression.

They are learned automatically from data examples, and doesn't require any new engineering but just appropriate training data.

It consists of the **Encoder** that maps the input into the **Code** (see bottleneck), and the **Decoder** that maps the **Code** to a reconstruction of the input.

The practical applications of autoencoders are [data denoising](https://towardsdatascience.com/autoencoders-and-the-denoising-feature-from-theory-to-practice-db7f7ad8fc78) and [dimensionality reduction](https://towardsdatascience.com/dimensionality-reduction-pca-versus-autoencoders-338fcaf3297d) for data visualization.


## Deep Reinforcement Learning

In Q-learning, the formula is represented as such,

<img src="https://i2.wp.com/rubikscode.net/wp-content/uploads/2019/07/image-15.png?w=467&ssl=1" width="450" height="auto" />

(Source: [rubikscode.net, 2019](https://rubikscode.net/2019/07/08/deep-q-learning-with-python-and-tensorflow-2-0/))

With the Q-table matrix and model represented as such,

<img src="https://i2.wp.com/rubikscode.net/wp-content/uploads/2019/06/image-18.png?w=826&ssl=1" width="500" height="auto" />

<img src="https://i1.wp.com/rubikscode.net/wp-content/uploads/2019/07/Qtable.jpg?w=772&ssl=1" width="500" height="auto" />

(Source: [rubikscode.net, 2019](https://rubikscode.net/2019/07/08/deep-q-learning-with-python-and-tensorflow-2-0/))

In the case of Deep Q-Learning (DQL), it utilises ANN by creating the Q-Network that makes the action decision.

<img src="https://www.novatec-gmbh.de/wp-content/uploads/reinforcement_learning_loop-650x294.png" width="500" height="auto" />

(Source: [Philip Ossenkopp, 2018](https://www.novatec-gmbh.de/en/blog/deep-q-networks/))

<img src="https://i1.wp.com/rubikscode.net/wp-content/uploads/2019/07/networks-1.jpg?w=627&ssl=1" width="500" height="auto" />

(Source: [rubikscode.net, 2019](https://rubikscode.net/2019/07/08/deep-q-learning-with-python-and-tensorflow-2-0/))
