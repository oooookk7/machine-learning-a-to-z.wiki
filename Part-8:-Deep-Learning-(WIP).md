## What is [Deep Learning (DL)](https://en.wikipedia.org/wiki/Deep_learning)?

<img src="https://www.datacatchup.com/wp-content/uploads/2019/05/image.png" width="350" height="auto" />

(Source: [fashion99.top, n.d.](https://www.fashion99.top/ProductDetail.aspx?iid=113057877&pr=44.99))

DL is a branch of ML that is implementing through large Artificial Neural Networks (ANN) of over 100 layers, and training such networks requires lots of labeled data and computational power. Its methods are based on learning data representations as opposed to task-specific algorithms, and learnings can be supervised, semi-supervised or unsupervised (and can be implemented in NLP or Reinforcement Learning).

### Why Deep Learning?

<img src="https://blog.bismart.com/hs-fs/hubfs/02-MachinelearningVSDeeplearning_Mesa%20de%20trabajo%201%20copia%202_Mesa%20de%20trabajo%201%20copia%202.jpg?width=3509&name=02-MachinelearningVSDeeplearning_Mesa%20de%20trabajo%201%20copia%202_Mesa%20de%20trabajo%201%20copia%202.jpg" width="430" height="auto" />

(Source: [blog.bismart.com, n.d.](https://blog.bismart.com/en/difference-between-machine-learning-deep-learning))

The need for DL comes when the volume of data increases, and ML techniques no matter how optimized becomes inefficient in terms of performance and accuracy. It is used in [image classification](https://www.analyticsvidhya.com/blog/2020/10/create-image-classification-model-python-keras/), [NLP](https://medium.com/dair-ai/deep-learning-for-nlp-an-overview-of-recent-trends-d0d8f40a776d), [speech recognition](https://www.analyticsvidhya.com/blog/2021/01/introduction-to-automatic-speech-recognition-and-natural-language-processing/) and [recommendation systems](https://towardsdatascience.com/deep-learning-based-recommender-systems-3d120201db7e) for example.

As described by [Yann LeCun, Yoshua Bengio & Geoffrey Hinton, Deep Learning, Nature](https://www.nature.com/articles/nature14539),

> Deep learning allows computational models that are composed of multiple processing layers to learn representations of data with multiple levels of abstraction. These methods have dramatically improved the state-of-the-art in speech recognition, visual object recognition, object detection and many other domains such as drug discovery and genomics. Deep learning discovers intricate structure in large data sets by using the backpropagation algorithm to indicate how a machine should change its internal parameters that are used to compute the representation in each layer from the representation in the previous layer. Deep convolutional nets have brought about breakthroughs in processing images, video, speech and audio, whereas recurrent nets have shone light on sequential data such as text and speech.

The **distinct differences between ML** is that DL is that in ML, features are provided manually whereas DL learns features directly from the data (remember the definition of a feature as an individual measurable property or characteristic of a phenomenon - e.g. age, sex, height etc.).


## How does it work?

<img src="https://www.researchgate.net/profile/Facundo-Bre/publication/321259051/figure/fig1/AS:614329250496529@1523478915726/Artificial-neural-network-architecture-ANN-i-h-1-h-2-h-n-o.png" width="400" height="auto" />

(Source: [Facundo Bre et., 2017](https://www.researchgate.net/publication/321259051_Prediction_of_wind_pressure_coefficients_on_building_surfaces_using_Artificial_Neural_Networks))

### Understanding the Network

#### Neural Network

It starts with the **Neural Network**, that forms the backbone of DL, and its goal is to find an approximation of the unknown function. It is formed by interconnected neurons. The Neural Network can be described by [DISHASHREE GUPTA in Analytics Vidhya](https://www.analyticsvidhya.com/blog/2017/05/25-must-know-terms-concepts-for-beginners-in-deep-learning/) as, 

> Neural networks are made up of numerous interconnected conceptualized artificial Neurons, which pass data between themselves, and which have associated weights which are tuned based upon the network’s “experience.” Neurons have activation thresholds which, if met by a combination of their associated weights and data passed to them, are fired; combinations of fired neurons result in “learning”.

The network could be visualised as a "brain" consisting of interconnected "neurons" communicating with each other.

#### Neuron

<img src="https://editor.analyticsvidhya.com/uploads/36797d11.jpg" width="435" height="auto" />
<img src="https://3.bp.blogspot.com/-aJO1rNOyXSA/Whb4igsgG4I/AAAAAAAACdk/iI4sGpUX72UQfOS7dmD38U8kdgGz-km_wCLcBGAs/s1600/Neuron-Machine%2Blearning-Shivlu%2BJain.JPG" width="450" height="auto" />

(Source: [SION, 2021](https://www.analyticsvidhya.com/blog/2021/05/a-comprehensive-tutorial-on-deep-learning-part-1/)) (Source: [Shivlu Jain, 2017](http://www.mplsvpn.info/2017/11/what-is-neuron-and-artificial-neuron-in.html))

Then in each **Neuron**, just like it's biological counterpart, it forms the basic element of the "brain" (the network). It receives an input, processes it and generates an output which is either sent to other Neurons for further processing or it becomes the final output.

Each input gets multiplied by a **Weight**, which is initialized randomly and updated during the model training process. After training, the network assigns higher Weight to the input it considers more important as compared to the ones which are less important.

In addition to the Weights, another linear component is applied to the input called the **Bias**, to change the range of weight multiplied input. The **Activation Function** then takes in the sum of the Weights applied to previous computed output (or initial input) and the bias to return its current Neuron output.

Say for example, you want weight > 10, so you might want some bias to make it greater than 10 to be activated, so add a bias to deactivate. The bias tells how much the weighted sum needs to be, before meaningfully activated.

Update the weight and biases to get the lowest cost.

<img src="https://ars.els-cdn.com/content/image/3-s2.0-B9780444528551500155-f14-14-9780444528551.jpg" width="300" height="auto" />

(Source: [M. Kounelakis et., 2007](https://www.sciencedirect.com/topics/veterinary-science-and-veterinary-medicine/multilayer-perceptron))

A [Multi-Layer Perceptron (MLP)](https://en.wikipedia.org/wiki/Multilayer_perceptron), is when stacks of Neurons generate generate desired output. In short, each layer has multiple Neurons and all Neurons in each layer are connected to all Neurons in the next layer (known as fully connected networks).

### Putting it together

<img src="https://www.researchgate.net/publication/303744090/figure/fig3/AS:368958596239360@1464977992159/Feedforward-Backpropagation-Neural-Network-architecture.png" width="330" height="auto" />
<img src="https://st11.ning.com/topology/rest/1.0/file/get/3388408048?profile=RESIZE_710x" width="450" height="auto" />

(Source: [Jacinta Chan et., 2016](https://www.researchgate.net/publication/303744090_Forecasting_East_Asian_Indices_Futures_via_a_Novel_Hybrid_of_Wavelet-PCA_Denoising_and_Artificial_Neural_Network_Models)) (Source: [Ajit Jaokar, 2019](https://www.datasciencecentral.com/profiles/blogs/an-elegant-way-to-represent-forward-propagation-and-back))

> Recall the terminologies and concepts covered [here](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#training-validation-and-test-datasets), and remember the [gradient descent algorithm](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#gradient-descent-algorithm).

The steps to [making a Neural Networks starts with](https://towardsdatascience.com/neural-net-from-scratch-using-numpy-71a31f6e3675),

1. Defining Network structure, such as the number of input, hidden and output layers, and neurons per layers.
2. Initialise the model’s parameters, such as the weight and the biases randomly. _Do not set large initial weight as it will lead to slower learning._
3. For each epoch,
   1. Implement **Forward Propagation**, the process which a Neural Network takes input data and keeps producing another value through all the subsequent layers, which implies that the network is "connected". For each Forward Propagation in each Neuron <img src="https://latex.codecogs.com/svg.latex?\large\color{White}j" /> and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}n" /> prior outputs (or inputs),<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}a_j(t) = f_{act}\left(\sum_{i=1}^{n} (w_{(i,j)} \times o_i(t)) + b\right)" /><br>
      Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f" /> is the Activation Function, <img src="https://latex.codecogs.com/svg.latex?\large\color{White}o_i(t)" /> the output for the previous computed output (or initial input), <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_i" /> the weight applied and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}b" /> the bias.
   2. Compute the loss using the output into a loss function. For example, using the [Binary Cross-Entropy loss function](https://gombru.github.io/2018/05/23/cross_entropy_loss/) (log-likelihood method for error estimate) for the Sigmoid Activation Function, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}m" /> is the number of training examples,<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}J(\mathbf{w}, \mathbf{b}) = - \frac{1}{m} \left( \sum_{i=0}^{m} y_i \times log(a_i(t)) + (1- y_i) \times log(1 - a_i(t)) \right)" /><br>

      For the Softmax Activiation Function, the Categorial Cross-Entropy loss function is used as,

      <img src="https://gombru.github.io/assets/cross_entropy_loss/softmax_CE_pipeline.png" width="400" height="auto"/>

      (Source: [Raúl Gómez, 2018](https://gombru.github.io/2018/05/23/cross_entropy_loss/))

      For ReLU and other Activation Functions, [Mean Squared Error (MSE) loss function might be used instead](https://towardsdatascience.com/deep-learning-which-loss-and-activation-functions-should-i-use-ac02f1c56aa8).

   3. Implement **Backward Propagation**, the process where the gradients - derivative of loss computed with regards to weights and parameters of the Neural Network are computed. It starts with computing the gradient of the parameters of the last layer, which computed gradient is used to compute the gradients of the prior layer and so on. In summary, the information flows from right to left, compared to the Forward Propogation which starts from left to right. As the gradients of the layer is found, the subsequent weight also gets updated by the gradient descent process (algorithms such as [Adaptive Moment Estimation (AdaM) is usually preferred over the Stocashtic Gradient Descent (SGD)](https://medium.com/mdr-inc/from-sgd-to-adam-c9fce513c4bb), for [more read here](https://ruder.io/optimizing-gradient-descent/)). For each Backward Propagation, where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\alpha" /> is the learning rate (slope of descent),<br><br>
      <img src="https://latex.codecogs.com/svg.latex?\large\color{White}\mathbf{w} := \mathbf{w} - \alpha \frac{\partial J(\mathbf{w}, \mathbf{b})}{\partial(\mathbf{w}, \mathbf{b})}" /><br>


## Types of [Activation Functions](https://en.wikipedia.org/wiki/Activation_function)

### [Binary Step Function](https://en.wikipedia.org/wiki/Heaviside_step_function)

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153604/step2.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153723/step-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

This could be used as a threshold based classifier if the neuron should be activated based on the value from the linear transformation. This function is useful for creating a binary classifier.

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

During the Backward Propagation process, the updating factor for all the weights and biases will be the same as the gradient is a constant which does not depend on the input value at all, hence the Neural Network will not really improve as the gradient is the same for every iteration and not be able to train well and capture complex patterns from the data. This would be ideal for simple tasks where [interpretability](https://en.wikipedia.org/wiki/Interpretability) is desired.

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

The Softmax is a combination of multiple sigmoids, which each values return between `0` to `1`, expressing probabiltiies of a data point belonging to a particular class (hence used for binary classification problems). The Softmax function is used for multiclass classification problems which returns the probability for a datapoint belonging to each individual class.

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

The Rectified Linear Unit (ReLU) function, unlike other Activation Functions, does not activate all Neurons at the same time, as the Neurons will only be deactivated if the output of the linear transformation is less than `0`. Since only a certain number of Neurons are activated, it makes the computation more efficient compared to the rest of the Activation Functions.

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


## [Artifical Neural Network (ANN)](https://en.wikipedia.org/wiki/Artificial_neural_network)

<img src="https://editor.analyticsvidhya.com/uploads/28366d2.png" width="400" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))



...


https://lilianweng.github.io/lil-log/2017/06/21/an-overview-of-deep-learning.html

https://www.analyticsvidhya.com/blog/2021/05/a-comprehensive-tutorial-on-deep-learning-part-1/


## Convolutional Neural Networks (CNN)

...

## Recurrent neural network (RNN)

...