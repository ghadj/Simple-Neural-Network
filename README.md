# Simple Neural Network

A feedforward neural network with backpropagation and momentum, written from scratch in Java with an object-oriented design of neurons, synapses and layers.

**Course project** · 2019 · Java · MIT · Archived

## Overview

A multilayer feedforward network trained with backpropagation [1] is the classic supervised neural network. This project builds one from first principles, with each neuron, synapse and layer as its own class, to make the algorithm explicit.

The goals were to understand the algorithm in depth, see how its parameters affect performance, and track that performance with clear metrics.

## Method

### Network

- An input layer, two hidden layers and an output layer; the input and hidden layers each include a bias neuron.
- Sigmoid activation in the hidden and output layers.

### Training

After each pattern, the error signal (δ) is computed for the output layer and propagated back through the hidden layers. Weights are updated by gradient descent with a momentum term, which adds a fraction of the previous update to the current one.

For each epoch the program records the mean squared error and the success rate, for the training and the test set.

## Getting started

### Requirements

- A Java JDK

### Run

From the repository root:

```bash
javac -d ./bin ./src/io/github/ghadj/simpleneuralnetwork/*.java
java -cp ./bin io.github.ghadj.simpleneuralnetwork.SimpleNeuralNetworkDriver <parameters file>
```

No dataset or parameters file is included. The parameters file has nine lines, each a name and a value separated by a space. The values are read in this order:

```
numHiddenLayerOneNeurons <integer>
numHiddenLayerTwoNeurons <integer>
numInputNeurons <integer>
numOutputNeurons <integer>
learningRate <double>
momentum <double>
maxIterations <integer>
trainFile <path to txt file>
testFile <path to txt file>
```

The errors per epoch are written to `errors.txt` and the success rates to `successrate.txt`.

## Repository structure

```
src/io/github/ghadj/simpleneuralnetwork/
  NeuralNetwork.java               the network: training and evaluation
  Layer.java                       a layer of neurons
  Neuron.java                      base neuron
  InputNeuron.java, SigmoidNeuron.java, BiasNeuron.java   neuron types
  Synapse.java                     a weighted connection
  SimpleNeuralNetworkDriver.java   reads parameters, runs, writes results
```

## Context

Developed in 2019 as a course project.

## References

1. D. E. Rumelhart, G. E. Hinton and R. J. Williams. Learning representations by back-propagating errors. *Nature*, 323(6088):533–536, 1986. [doi:10.1038/323533a0](https://doi.org/10.1038/323533a0)

## License

[MIT](LICENSE) © 2019 Georgios Hadjiantonis
