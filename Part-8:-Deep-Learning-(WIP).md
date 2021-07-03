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

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}p(t) = f\left(\sum_{i=1}^{n} (w_{(i,j)} \times o_i(t)) + b\right)" /><br>

Where <img src="https://latex.codecogs.com/svg.latex?\large\color{White}f" /> is the Activation Function, <img src="https://latex.codecogs.com/svg.latex?\large\color{White}o_i(t)" /> the output for the previous computed output (or initial input), <img src="https://latex.codecogs.com/svg.latex?\large\color{White}w_i" /> the weight applied and <img src="https://latex.codecogs.com/svg.latex?\large\color{White}b" /> the bias.

### Putting it together

> Recall the terminologies and concepts covered [here](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#training-validation-and-test-datasets), and remember the [gradient descent algorithm](https://github.com/oooookk7/machine-learning-a-to-z/wiki/Part-1:-Data-Preprocessing#gradient-descent-algorithm).



Define Network structure ( # of input units, # of hidden units, etc).
Initialise the model’s parameters
Perform the below steps in loop until we get minimum cost/optimal parameters.
Implement forward propagation
Compute loss
Implement backward propagation to get the gradients
Update parameters
Then merge all the above steps into one function we call `nn_model()`.
Once we built `nn_model()` and learnt the right parameters,we can make predictions on new data.


In simple terms: We will be randomly initializing the weights and the biases for the neurons in the hidden layers just because we do not know how important a feature is. During forward propagation the network computes the loss based on the initialized weights. And only during back propagation it tries to update the weights and biases based on the gradients it has computed against the loss (This is where the actual learning happens). You will be repeating these steps for multiple iterations for improving the accuracy of the network. This is the major difference between a Machine Learning model like SVM, Random Forest etc.., and a Neural Network.

Forward and backward propagation are the basic processes by the means of which a Neural Network is able to predict/classify something.

FORWARD PROPAGATION - This is the process by means of which a neural network takes input data and keeps on producing another value, which is fed into the subsequent layer of neural network. This implies that the network is 'Connected'.Finally, the output is put into a loss function and used to find the loss. Here, ends your forward propagation.
Equations -

Z_l = W_l * A_l-1 + b_l
A_l = Activation_func (Z_l)
Note:- Here 'l' stands for the lth layer in the deep neural network.
BACKWARD PROPAGATION - This is the process wherein, gradients (derivative of loss computed wrt weights/parameters of neural network) are computed. First, the gradient of parameters of last layer is computed. Now, this computed gradient is used to compute the gradients of penultimate layer and so on. Basically in back prop, information flows from right to left (output layer to input layer) as against left to right (input to output layer) in forward prop.
And, remember, as and when gradients of a particular layer are found, its weights are also simultaneously updated by the formula -
parameter = parameter - learning_rate* parameter_gradient.

Again, as the information(by backpropagating) reaches the 1st layer, weights of all layers have been updated by now, so again starts the process of forward prop. This, way the neural network keeps updating parameters and makes better and better predictions.

<img src="https://ars.els-cdn.com/content/image/3-s2.0-B9780444528551500155-f14-14-9780444528551.jpg" width="400" height="auto" />

(Source: [M. Kounelakis et., 2007](https://www.sciencedirect.com/topics/veterinary-science-and-veterinary-medicine/multilayer-perceptron))


### Types of Activation Functions

#### Binary Step Function

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153604/step2.png" width="300" height="auto" />
<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153723/step-derivative.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))

This could be used as a threshold based classifier if the neuron should be activated based on the value from the linear transformation. This function is useful for creating a binary classifier.

The mathematical function is,

<img src="https://latex.codecogs.com/svg.latex?\large\color{White}f(x) = \begin{cases}0, & x < 0 \\1, & x \geq 0\end{cases}" /><br>

During the back propagation 

Gradients are calculated to update the weights and biases during the backprop process. Since the gradient of the function is zero, the weights and biases don’t update.


Moreover, the gradient of the step function is zero which causes a hindrance in the back propagation process. That is, if you calculate the derivative of f(x) with respect to x, it comes out to be 0.




#### Binary Step Function

<img src="https://cdn.analyticsvidhya.com/wp-content/uploads/2017/10/17153604/step2.png" width="300" height="auto" />

(Source: [DISHASHREE GUPTA, 2020](https://www.analyticsvidhya.com/blog/2020/01/fundamentals-deep-learning-activation-functions-when-to-use-them/))


https://lilianweng.github.io/lil-log/2017/06/21/an-overview-of-deep-learning.html

https://www.analyticsvidhya.com/blog/2021/05/a-comprehensive-tutorial-on-deep-learning-part-1/


## [Artifical Neural Network (ANN)](https://en.wikipedia.org/wiki/Artificial_neural_network)

...



## Convolutional Neural Networks (CNN)

...

## Recurrent neural network (RNN)

...