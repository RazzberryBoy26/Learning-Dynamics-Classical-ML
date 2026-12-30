# Training Dynamics of a NumPy Neural Network

This notebook implements a feedforward neural network for MNIST classification from scratch in NumPy. It uses two ReLU hidden layers and a softmax output. The forward pass, backpropagation, and single-example SGD updates are implemented explicitly. The notebook can be run in Google Colab.

## Alpha-divergence and KL gradients

Let $p_y$ be the model’s predicted probability of the true class $y$. For a one-hot target, forward KL is the usual cross-entropy, $L_{\mathrm{KL}}=-\log p_y$. The alpha-divergence used here is

$$
L_\alpha=\frac{1-p_y^{1-\alpha}}{\alpha(1-\alpha)},
\qquad 0<\alpha<1.
$$

Both losses depend on the network parameters $\theta$ through $p_y$. Their derivatives with respect to $p_y$ are $-p_y^{-\alpha}/\alpha$ and $-1/p_y$, respectively. The chain rule gives

$$
\boxed{\nabla_\theta L_\alpha
=\frac{p_y^{1-\alpha}}{\alpha}\,\nabla_\theta L_{\mathrm{KL}}.}
$$

For the same example at the same parameters, alpha-divergence scales the gradient of every layer by the same positive factor. In single-example SGD, this is equivalent to using cross-entropy with a step size that depends on the model’s confidence in the true class.

The loss is a rescaled form of [generalized cross-entropy](https://arxiv.org/abs/1805.07836) with $q=1-\alpha$.
