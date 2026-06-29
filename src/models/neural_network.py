"""
neural_network.py
A simple multi-layer perceptron implemented from scratch with NumPy.

Architecture: input -> hidden1 -> hidden2 -> output
Activation  : sigmoid (hidden), softmax (output)
Loss        : cross-entropy
Optimizer   : mini-batch SGD
"""

import numpy as np


# activation functions
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)


def softmax(z):
    z_shift = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z_shift)
    return exp / exp.sum(axis=1, keepdims=True)


# loss
def cross_entropy_loss(y_pred_proba, y_true_onehot):
    n = y_true_onehot.shape[0]
    log_proba = np.log(y_pred_proba + 1e-12)
    return -np.sum(y_true_onehot * log_proba) / n


# one-hot encoding helper
def to_one_hot(y, n_classes):
    one_hot = np.zeros((len(y), n_classes))
    one_hot[np.arange(len(y)), y] = 1
    return one_hot


# NumPy MLP
class NumpyMLP:
    """
    A 3-layer MLP (2 hidden layers) trained with backpropagation.

    Parameters
    ----------
    input_size    : number of input features
    hidden1       : neurons in hidden layer 1
    hidden2       : neurons in hidden layer 2
    output_size   : number of output classes
    lr            : learning rate
    epochs        : training epochs
    batch_size    : mini-batch size
    random_state  : seed for reproducibility
    """

    def __init__(
        self,
        input_size: int,
        hidden1: int = 64,
        hidden2: int = 32,
        output_size: int = 3,
        lr: float = 0.01,
        epochs: int = 300,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_classes = output_size
        self.history = []

        rng = np.random.default_rng(random_state)

        # Xavier initialization
        def xavier(fan_in, fan_out):
            scale = np.sqrt(2.0 / (fan_in + fan_out))
            return rng.normal(0, scale, (fan_in, fan_out))

        self.W1 = xavier(input_size, hidden1)
        self.b1 = np.zeros((1, hidden1))
        self.W2 = xavier(hidden1, hidden2)
        self.b2 = np.zeros((1, hidden2))
        self.W3 = xavier(hidden2, output_size)
        self.b3 = np.zeros((1, output_size))

    # forward pass
    def _forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)

        self.z3 = self.a2 @ self.W3 + self.b3
        self.a3 = softmax(self.z3)          # output probabilities
        return self.a3

    # backward pass
    def _backward(self, X, y_oh):
        n = X.shape[0]

        # output layer delta
        d3 = (self.a3 - y_oh) / n          # (n, output_size)

        dW3 = self.a2.T @ d3
        db3 = d3.sum(axis=0, keepdims=True)

        # hidden layer 2 delta
        d2 = (d3 @ self.W3.T) * sigmoid_deriv(self.z2)

        dW2 = self.a1.T @ d2
        db2 = d2.sum(axis=0, keepdims=True)

        # hidden layer 1 delta
        d1 = (d2 @ self.W2.T) * sigmoid_deriv(self.z1)

        dW1 = X.T @ d1
        db1 = d1.sum(axis=0, keepdims=True)

        # SGD update
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    # training loop
    def fit(self, X_train, y_train):
        n = X_train.shape[0]
        y_oh = to_one_hot(y_train, self.n_classes)

        for epoch in range(1, self.epochs + 1):
            # shuffle
            idx = np.random.permutation(n)
            X_sh, y_sh = X_train[idx], y_oh[idx]

            # mini-batches
            for start in range(0, n, self.batch_size):
                Xb = X_sh[start : start + self.batch_size]
                yb = y_sh[start : start + self.batch_size]
                self._forward(Xb)
                self._backward(Xb, yb)

            # full-dataset loss for this epoch
            proba = self._forward(X_train)
            loss = cross_entropy_loss(proba, y_oh)
            self.history.append(loss)

        return self

    # inference
    def predict_proba(self, X):
        return self._forward(X)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))
