# Machine Learning Algorithms from Scratch

A collection of classical machine learning implementations exploring the mathematics behind common models. Core algorithms are implemented independently, with scikit-learn used for datasets, evaluation and reference comparisons.

## Implementations

| Algorithm | Mathematical concepts | Source |
| --- | --- | --- |
| Decision trees | Entropy, Gini impurity, information gain, recursive splits and stopping criteria | [DecisionTree_Scratch.py](DecisionTree_Scratch.py) |
| K-nearest neighbors regression | Minkowski distance, uniform and distance-weighted prediction, hyperparameter selection | [KNN_Scratch.py](KNN_Scratch.py) |
| Multiclass logistic regression | Softmax, cross-entropy, gradients, L1/L2 regularization | [Logistic_Regression_Scratch.py](Logistic_Regression_Scratch.py) |
| Multinomial Naive Bayes | Conditional probability, additive smoothing and bag-of-words spam classification | [Naive_Bayes_Scratch.py](Naive_Bayes_Scratch.py) |

## Mathematical foundations

- Decision trees select splits that maximize the reduction in weighted impurity.
- KNN uses Minkowski distance: $d(x,y)=(\sum_i|x_i-y_i|^p)^{1/p}$.
- Softmax regression minimizes multiclass cross-entropy, optionally with regularization.
- Multinomial Naive Bayes estimates class and token probabilities with additive smoothing.

## Getting started

Install the dependencies in a Python virtual environment:

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn
```

Try an individual script from the repository directory:

```bash
python KNN_Scratch.py
python DecisionTree_Scratch.py
python Logistic_Regression_Scratch.py
```

The Naive Bayes script requires a local tab-separated SMS dataset named `sms.tsv.txt` containing label and message columns. Supply that dataset before running it; it is not included in this repository.

## Evaluation

The scripts include train/test splitting, model evaluation and comparisons with scikit-learn implementations. Metrics vary by task and include classification metrics and regression error measures. These are educational implementations, not a packaged ML library. The scripts have not been independently rerun for this README.
