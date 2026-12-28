# Brief RNN Investigation
Recurrent Neural Networks (RNNs) developed around the 1980s with the adoption of backpropagation as an official algorithm for training neural networks. The core idea of an RNN is to allow previous inputs to affect the current one through learnt representations called hidden states. Assuming an input vector $x_t$ and a previous hidden state $h_{t-1}$, the goal is to map the given vectors to the new/current hidden state: $h_t$. Which will be later mapped onto the output $y_t$, and impact the next hidden $h_{t+1}$. By doing this, vanilla RNNs can discover relationships over time, and gain some level of memory over their inputs.

In order to map the input vector and previous hidden state to the *new* hidden state. Traditional RNNs use the dot product of said vectors and two learnt weight matrices $W_{xh}$ and $W_{hh}$, on top of a bias $b_h$. The new hidden state is calculated via the the sum of the dot products, $W_{xh} x_t$ + $W_{hh} h_{t-1}$, passed through some nonlinearity $\sigma_h$.  As to obtain the following equation: 

$h_t = \sigma_h(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$

The new hidden state $h_t$ is then mapped onto the output $y_t$, by another learnt matrix $W_{hy}$, another nonlinear function $\sigma_y$, and an output bias $b_y$. Resulting in the following equation:

$y_t = \sigma_y(W_{hy} h_t + b_y)$


## Sources

* [Recurrent Neural Networks (RNNs):
A gentle Introduction and Overview](https://arxiv.org/pdf/1912.05911) – (Robin M. Schmidt, November 23, 2019).
* [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) – (Andrej Karpathy, May 21, 2015).