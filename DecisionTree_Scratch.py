
## <font color='blue'>**Task 1: Load and Inspect the Classification Dataset**</font> 

import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score,mean_squared_error, mean_absolute_error, r2_score
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor


data = load_breast_cancer()
X = data.data
y = data.target
df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y
print(df.head())
print("Shape of the dataset is:", df.shape)
print("Target names are:", data.target_names)
print("\nFeature names:")
print(data.feature_names)

counts = np.bincount(data.target)
for i, count in enumerate(counts):
  percentage = count / len(data.target) * 100
  print(data.target_names[i], count, f"{percentage:.2f}%")
print(df.isnull().sum())
print("Total missing values:", df.isnull().sum().sum())
majority_index = np.argmax(counts)
print("Majority class:", data.target_names[majority_index])

"""## <font color='blue'>**Task 2: Train–Validation–Test Split**</font> 

Create **stratified** partitions:

$$
70\% : 15\% : 15\%.
$$

Report:

- number of observations in each set;
- class proportions in each set.

In one or two sentences, explain why standardization is generally unnecessary for an ordinary Decision Tree.
"""

X_train,X_temp,y_train,y_temp = train_test_split(X,y,test_size = 0.30,stratify = y,random_state = 42)
X_val,X_test,y_val,y_test = train_test_split(X_temp,y_temp,test_size = 0.50,stratify = y_temp,random_state = 42)
print("Training samples  :", len(y_train))
print("Validation samples:", len(y_val))
print("Test samples      :", len(y_test))

def class_proportions(y_set):
    return pd.Series(y_set).value_counts(normalize=True).sort_index() * 100

print("\nClass proportions(%):")
print("\nTraining:")
print(class_proportions(y_train))
print("\nValidation:")
print(class_proportions(y_val))
print("\nTest:")
print(class_proportions(y_test))

"""Standardization is generally unnecessary for Decision Trees because they split data using feature thresholds. Scaling changes the numerical values but does not change the ordering of observations, so the tree can make equivalent splits.

## <font color='blue'>**Task 3: Gini, Entropy and Information Gain from Scratch**</font> 

Without using a tree library, implement:

1. class-probability calculation;
2. Gini impurity;
3. Entropy;
4. weighted child impurity;
5. Gini impurity reduction;
6. Information Gain.

Use

$$
G(S)=1-\sum_kp_k^2,
$$

$$
H(S)=-\sum_kp_k\log_2p_k,
$$

and

$$
IG
=
H(S)
-
\frac{|S_L|}{|S|}H(S_L)
-
\frac{|S_R|}{|S|}H(S_R).
$$

Verify the functions using at least:

- one **pure** manually created label vector;
- one **mixed** manually created label vector.

Show the calculated results.
"""

# Task 3
# Write your code here.
def c_probs(y):
  if len(y) == 0:
    return np.array([])
  _,counts = np.unique(y,return_counts = True)
  return counts/counts.sum()

def entropy(y):
    p = c_probs(y)
    if len(p) == 0:
        return 0.0
    return -np.sum(p * np.log2(p))

def gini_impurity(y):
    p = c_probs(y)
    if len(p) == 0:
        return 0.0
    return 1.0 - np.sum(p ** 2)

def weighted_child_impurity(y_left, y_right, impurity_func):
    n = len(y_left) + len(y_right)
    if n == 0:
        return 0.0
    weighted_impurity = (
        (len(y_left) / n) * impurity_func(y_left)
        + (len(y_right) / n) * impurity_func(y_right)
    )

    return weighted_impurity

def gini_reduction(y_parent, y_left, y_right):
    p_gini = gini_impurity(y_parent)
    c_gini = weighted_child_impurity(y_left,y_right,gini_impurity)
    return p_gini - c_gini


def information_gain(y_parent, y_left, y_right):
    p_entropy = entropy(y_parent)
    c_entropy = weighted_child_impurity(y_left,y_right,entropy)

    return p_entropy - c_entropy

pure_y = np.array([1, 1, 1, 1])
mixed_y = np.array([0, 0, 1, 1])

print("PURE VECTOR:", pure_y)
print("Probabilities:", c_probs(pure_y))
print("Gini:", gini_impurity(pure_y))
print("Entropy:", entropy(pure_y))

print("\nMIXED VECTOR:", mixed_y)
print("Probabilities:", c_probs(mixed_y))
print("Gini:", gini_impurity(mixed_y))
print("Entropy:", entropy(mixed_y))

parent = np.array([0, 0, 1, 1])

left = np.array([0, 0])
right = np.array([1, 1])

print("\nParent Gini:", gini_impurity(parent))
print("Weighted child Gini:",weighted_child_impurity(left, right, gini_impurity))
print("Gini Reduction:",gini_reduction(parent, left, right))

print("\nParent Entropy:", entropy(parent))
print("Weighted child Entropy:",weighted_child_impurity(left, right, entropy))
print("Information Gain:",information_gain(parent, left, right))

"""## <font color='blue'>**Task 4: Implement a Numerical Decision Tree Classifier from Scratch**</font> 

Implement your own binary Decision Tree classifier.

It must support both:

```python
criterion="gini"
```

and

```python
criterion="information_gain"
```

For `information_gain`, use Entropy as the node impurity.

Your implementation must:

1. generate candidate thresholds for numerical features;
2. examine feature-threshold pairs;
3. calculate split quality;
4. select the best split;
5. recursively create child nodes;
6. stop at pure nodes;
7. support `max_depth`;
8. support `min_samples_split`;
9. support `min_samples_leaf`;
10. use majority class prediction at a leaf;
11. implement `fit(X, y)`;
12. implement `predict(X)`.

You may create helper structures/functions such as:

```python
Node
_best_split()
_grow_tree()
_traverse_tree()
```

or equivalent components.
"""

# Task 4
# Implement a Numerical Decision Tree Classifier from Scratch

class Node:
    def __init__(self,feature=None,threshold=None,left=None,right=None,value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class MyDecisionTreeClassifier:
    def __init__(self,criterion="gini",max_depth=None,min_samples_split=2,min_samples_leaf=1):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None


    def _majority_class(self, y):
        classes, counts = np.unique( y,return_counts=True)
        return classes[np.argmax(counts)]


    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_feature = None
        best_threshold = None
        best_gain = -1
        for feature in range(n_features):
            feature_values = X[:, feature]
            unique_values = np.unique(feature_values)
            if len(unique_values) <= 1:
                continue
            thresholds = (unique_values[:-1]+ unique_values[1:]) / 2

            for threshold in thresholds:
                left_mask = (feature_values <= threshold)
                right_mask = (feature_values > threshold)
                y_left = y[left_mask]
                y_right = y[right_mask]

                if (len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf):
                    continue

                if self.criterion == "gini":
                    gain = gini_reduction(y,y_left,y_right)

                elif self.criterion == "information_gain":
                    gain = information_gain(y,y_left,y_right)

                else:
                    raise ValueError("criterion must be 'gini' or 'information_gain'")

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        return(best_feature,best_threshold,best_gain)


    def _grow_tree(self, X, y, depth=0):
        n_samples = len(y)
        if len(np.unique(y)) == 1:
            return Node(value=y[0])
        if (self.max_depth is not None and depth >= self.max_depth):
            return Node(value=self._majority_class(y))
        if n_samples < self.min_samples_split:
            return Node(value=self._majority_class(y))

        feature, threshold, gain = (self._best_split(X, y))
        if feature is None or gain <= 0:
            return Node(value=self._majority_class(y))

        left_mask = (X[:, feature] <= threshold)
        right_mask = (X[:, feature] > threshold)

        left_child = self._grow_tree(X[left_mask],y[left_mask],depth + 1)
        right_child = self._grow_tree(X[right_mask],y[right_mask],depth + 1)
        return Node(feature=feature,threshold=threshold,left=left_child,right=right_child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.root = self._grow_tree(X,y)
        return self

    def _traverse_tree(self, x, node):

        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x,node.left)

        return self._traverse_tree(x,node.right)


    def predict(self, X):
        X = np.asarray(X)
        predictions = [self._traverse_tree(x,self.root)for x in X]
        return np.array(predictions)

"""## <font color='blue'>**Task 5: Compare Gini and Information Gain**</font>

Using the same training data and the same pre-pruning settings, train:

```python
criterion="gini"
```

and

```python
criterion="information_gain"
```

Report for both models:

- training accuracy;
- validation accuracy;
- validation Macro F1-score.

Also report:

- number of validation predictions on which the two models disagree.

Briefly discuss whether changing the criterion materially changes the predictions.
"""

# Task 5
# Write your code here.
gini_tree = MyDecisionTreeClassifier(criterion="gini",max_depth=5,min_samples_split=2,min_samples_leaf=1)
ig_tree = MyDecisionTreeClassifier(criterion="information_gain", max_depth=5,min_samples_split=2,min_samples_leaf=1)


gini_tree.fit(X_train, y_train)
ig_tree.fit(X_train, y_train)


gini_train_pred = gini_tree.predict(X_train)
gini_val_pred = gini_tree.predict(X_val)

ig_train_pred = ig_tree.predict(X_train)
ig_val_pred = ig_tree.predict(X_val)

gini_train_acc = accuracy_score(y_train, gini_train_pred)
gini_val_acc = accuracy_score(y_val, gini_val_pred)
gini_f1 = f1_score(y_val, gini_val_pred, average="macro")


ig_train_acc = accuracy_score(y_train, ig_train_pred)
ig_val_acc = accuracy_score(y_val, ig_val_pred)
ig_f1 = f1_score(y_val, ig_val_pred, average="macro")


print("Gini:")
print("Training Accuracy:", gini_train_acc)
print("Validation Accuracy:", gini_val_acc)
print("Validation Macro F1:", gini_f1)

print("\nInformation Gain:")
print("Training Accuracy:", ig_train_acc)
print("Validation Accuracy:", ig_val_acc)
print("Validation Macro F1:", ig_f1)

disagreements = np.sum(gini_val_pred != ig_val_pred)
print("\nNumber of disagreements:", disagreements)

"""Both criteria achieved the same training accuracy of 0.9950.However Information Gain performed better on the validation set achieving 0.9882 accuracy and 0.9875 macro F1 compared with 0.9529 and 0.9505 for Gini.The models disagreed on only 3 validation samples so changing the criterion did not change most predictions although Information Gain performed better on these validation data.

## <font color='blue'>**Task 6: Pre-Pruning Experiment**</font> 

Using your scratch tree, study

$$
\texttt{max\_depth}
\in
\{1,2,3,4,5,6,7,8\}.
$$

For each depth, report:

- training accuracy;
- validation accuracy.

Plot both curves.

Then perform **one additional pre-pruning experiment** using either:

- `min_samples_split`, or
- `min_samples_leaf`.

Select the final pre-pruning settings using validation data only.

Explain briefly:

- where underfitting appears;
- whether deeper trees show signs of overfitting;
- why training accuracy alone should not be used for model selection.
"""

# Task 6
# Write your code here.

depths = range(1, 9)

train_accuracies = []
val_accuracies = []

for depth in depths:
    tree = MyDecisionTreeClassifier(criterion="information_gain",max_depth=depth,min_samples_split=2,min_samples_leaf=1)
    tree.fit(X_train, y_train)
    train_pred = tree.predict(X_train)
    val_pred = tree.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print("Depth:", depth,"| Training Accuracy:", round(train_acc, 4),"| Validation Accuracy:", round(val_acc, 4))
    best_depth = list(depths)[np.argmax(val_accuracies)]

print("\nBest max_depth based on validation accuracy:", best_depth)

plt.figure(figsize=(8, 5))

plt.plot(depths,train_accuracies,marker="o",label="Training Accuracy")
plt.plot(depths,val_accuracies,marker="o",label="Validation Accuracy")

plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy vs Max Depth")
plt.xticks(depths)
plt.legend()
plt.grid()

plt.show()

leaf_values = [1, 2, 3, 5, 10]

leaf_train_accuracies = []
leaf_val_accuracies = []

for leaf in leaf_values:
    tree = MyDecisionTreeClassifier(criterion="information_gain",max_depth=best_depth,min_samples_split=2,min_samples_leaf=leaf)
    tree.fit(X_train, y_train)
    train_pred = tree.predict(X_train)
    val_pred = tree.predict(X_val)
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    leaf_train_accuracies.append(train_acc)
    leaf_val_accuracies.append(val_acc)
    print("min_samples_leaf:", leaf,"| Training Accuracy:", round(train_acc, 4),"| Validation Accuracy:", round(val_acc, 4))

"""Underfitting:At smaller max_depth values the tree is too simple resulting in comparatively lower training and validation accuracy.This indicates underfitting.

Overfitting:As max_depth increases training accuracy increases.If validation accuracy stops improving or decreases while training accuracy continues to increase the deeper trees show signs of overfitting.

Model Selection:Training accuracy alone should not be used because a complex tree may fit the training data very well but perform poorly on unseen data. Therefore the final max_depth and min_samples_leaf are selected based on validation accuracy.

## <font color='blue'>**Task 7: Categorical Split to Leaf Nodes**</font>

Use the following categorical dataset.
"""

categorical_assignment_df = pd.DataFrame({
    "Weather": [
        "Sunny", "Sunny", "Cloudy", "Rainy",
        "Rainy", "Cloudy", "Sunny", "Rainy"
    ],
    "Wind": [
        "Weak", "Strong", "Weak", "Weak",
        "Strong", "Strong", "Weak", "Strong"
    ],
    "Traffic": [
        "High", "High", "Low", "Low",
        "High", "Low", "Low", "High"
    ],
    "Go_Out": [
        "No", "No", "Yes", "Yes",
        "No", "Yes", "Yes", "No"
    ]
})

categorical_assignment_df

"""Without using a Decision Tree library:

1. Calculate the parent Entropy.
2. Calculate Information Gain for every categorical feature.
3. Select the root feature.
4. Inspect each branch.
5. Split every impure branch again when possible.
6. Draw the final tree using Markdown/text.
7. Clearly identify all leaf predictions.

Show all intermediate calculations.
"""

y_parent = categorical_assignment_df["Go_Out"].values
parent_entropy = entropy(y_parent)
print("\nParent Entropy:", round(parent_entropy, 4))

features = ["Weather", "Wind", "Traffic"]
information_gains = {}
for feature in features:
    print("\nFeature:", feature)
    weighted_entropy = 0
    for value in categorical_assignment_df[feature].unique():
        subset = categorical_assignment_df[categorical_assignment_df[feature] == value]
        y_subset = subset["Go_Out"].values
        branch_entropy = entropy(y_subset)
        weight = len(subset) / len(categorical_assignment_df)
        weighted_entropy += weight * branch_entropy
        print(
            "Value:", value,
            "| Samples:", len(subset),
            "| Class Counts:",
            subset["Go_Out"].value_counts().to_dict(),
            "| Entropy:", round(branch_entropy, 4),
            "| Weight:", round(weight, 4)
        )

    gain = parent_entropy - weighted_entropy
    information_gains[feature] = gain
    print("Weighted Entropy:", round(weighted_entropy, 4))
    print("Information Gain:", round(gain, 4))

root_feature = max(information_gains,key=information_gains.get)
print("Information Gains:")
for feature, gain in information_gains.items():
    print(feature, ":", round(gain, 4))
print("\nSelected Root Feature:", root_feature)

for value in categorical_assignment_df[root_feature].unique():
    subset = categorical_assignment_df[categorical_assignment_df[root_feature] == value]
    classes = subset["Go_Out"].unique()
    print("\nBranch:", root_feature, "=", value)
    print("Target values:",subset["Go_Out"].tolist())
    if len(classes) == 1:
        print("Pure branch")
        print("Leaf Prediction:", classes[0])
    else:
        print("Impure branch")
        print("Further splitting is required")


### Intermediate Calculations

#### 1. Parent Entropy

The target variable `Go_Out` contains:

- Yes = 4
- No = 4
- Total = 8

$$
H(S) =
-\frac{4}{8}\log_2\left(\frac{4}{8}\right)
-\frac{4}{8}\log_2\left(\frac{4}{8}\right)
$$

$$
H(S) = 1.0000
$$

---

#### 2. Information Gain for Weather

For **Sunny**:

- No = 2
- Yes = 1

$$
H(Sunny) =
-\frac{2}{3}\log_2\left(\frac{2}{3}\right)
-\frac{1}{3}\log_2\left(\frac{1}{3}\right)
= 0.9183
$$

For **Cloudy**:

- Yes = 2
- No = 0

Since all samples belong to the same class:

$$
H(Cloudy) = 0
$$

For **Rainy**:

- No = 2
- Yes = 1

$$
H(Rainy) = 0.9183
$$

Weighted Entropy:

$$
H(S|Weather)
=
\frac{3}{8}(0.9183)
+
\frac{2}{8}(0)
+
\frac{3}{8}(0.9183)
$$

$$
H(S|Weather)=0.6887
$$

Therefore,

$$
IG(Weather)
=
1.0000-0.6887
=
\mathbf{0.3113}
$$

---

#### 3. Information Gain for Wind

For **Weak**:

- Yes = 3
- No = 1

$$
H(Weak)
=
-\frac{3}{4}\log_2\left(\frac{3}{4}\right)
-\frac{1}{4}\log_2\left(\frac{1}{4}\right)
=0.8113
$$

For **Strong**:

- No = 3
- Yes = 1

$$
H(Strong)=0.8113
$$

Weighted Entropy:

$$
H(S|Wind)
=
\frac{4}{8}(0.8113)
+
\frac{4}{8}(0.8113)
$$

$$
H(S|Wind)=0.8113
$$

Therefore,

$$
IG(Wind)
=
1.0000-0.8113
=
\mathbf{0.1887}
$$

---

#### 4. Information Gain for Traffic

For **High**:

- No = 4
- Yes = 0

This branch is pure:

$$
H(High)=0
$$

For **Low**:

- Yes = 4
- No = 0

This branch is also pure:

$$
H(Low)=0
$$

Weighted Entropy:

$$
H(S|Traffic)
=
\frac{4}{8}(0)
+
\frac{4}{8}(0)
=0
$$

Therefore,

$$
IG(Traffic)
=
1.0000-0
=
\mathbf{1.0000}
$$

---

### Root Feature Selection

The Information Gain values are:

| Feature | Information Gain |
|---|---:|
| Weather | 0.3113 |
| Wind | 0.1887 |
| Traffic | 1.0000 |

`Traffic` has the highest Information Gain.

$$
\boxed{\text{Root Feature = Traffic}}
$$

---

### Branch Inspection

For `Traffic = High`, all target values are `No`. Therefore, this branch is pure and becomes a leaf predicting **No**.

For `Traffic = Low`, all target values are `Yes`. Therefore, this branch is pure and becomes a leaf predicting **Yes**.

Both branches are pure, so **no further splitting is required**.

---

### Final Decision Tree

                    Traffic
                   /       \
                High       Low
                 |          |
                No         Yes
              (Leaf)      (Leaf)

### Leaf Predictions

- `Traffic = High` → `Go_Out = No`
- `Traffic = Low` → `Go_Out = Yes`

## <font color='blue'>**Task 8: Post-Pruning with Cost Complexity**</font>
"""
Now Scikit-learn may be used.

Train an initially unrestricted `DecisionTreeClassifier`.

Obtain:

```python
cost_complexity_pruning_path()
```

Then train models across candidate `ccp_alpha` values.

Plot:

- training accuracy versus `ccp_alpha`;
- validation accuracy versus `ccp_alpha`.

Select an appropriate `ccp_alpha` using validation performance.

Report the selected tree's:

- depth;
- number of leaves;
- validation accuracy.
"""

# Task 8
# Write your code here.

base_tree = DecisionTreeClassifier(random_state=42)
base_tree.fit(X_train, y_train)

path = base_tree.cost_complexity_pruning_path(X_train,y_train)
ccp_alphas = path.ccp_alphas

train_accuracies_ccp = []
val_accuracies_ccp = []
trees_ccp = []

for alpha in ccp_alphas:
    tree = DecisionTreeClassifier(random_state=42,ccp_alpha=alpha)
    tree.fit(X_train, y_train)
    train_pred = tree.predict(X_train)
    val_pred = tree.predict(X_val)
    train_acc = accuracy_score(y_train,train_pred)
    val_acc = accuracy_score(y_val,val_pred)

    train_accuracies_ccp.append(train_acc)
    val_accuracies_ccp.append(val_acc)
    trees_ccp.append(tree)

    print(
        "ccp_alpha:", round(alpha, 6),
        "| Training Accuracy:", round(train_acc, 4),
        "| Validation Accuracy:", round(val_acc, 4)
    )

plt.figure(figsize=(8, 5))

plt.plot(ccp_alphas,train_accuracies_ccp,marker="o",label="Training Accuracy")
plt.plot(ccp_alphas,val_accuracies_ccp,marker="o",label="Validation Accuracy")

plt.xlabel("ccp_alpha")
plt.ylabel("Accuracy")
plt.title("Accuracy vs ccp_alpha")
plt.legend()
plt.grid()

plt.show()

best_index = np.argmax(val_accuracies_ccp)
best_alpha = ccp_alphas[best_index]
best_tree = trees_ccp[best_index]
best_val_accuracy = val_accuracies_ccp[best_index]

print("Selected ccp_alpha:", best_alpha)
print("Validation Accuracy:", round(best_val_accuracy, 4))

print("\nSelected Tree Details:")
print("ccp_alpha =", best_alpha)
print("Tree Depth =", best_tree.get_depth())
print("Number of Leaves =", best_tree.get_n_leaves())
print("Validation Accuracy =", round(best_val_accuracy, 4))

"""## <font color='blue'>**Task 9: Regression Tree**</font> 

Use `load_diabetes()`.

1. Create 70% / 15% / 15% train-validation-test partitions.
2. Train `DecisionTreeRegressor` for several values of `max_depth`.
3. Select the depth using validation RMSE.
4. Evaluate the selected model on the untouched test set.

Report:

- RMSE;
- MAE;
- $R^2$;
- fitted depth;
- number of leaves.

Also explain why the squared-error Regression Tree typically predicts the **mean target value** at a leaf.
"""

# Task 9
# Write your code here.
diabetes = load_diabetes()

X_reg = diabetes.data
y_reg = diabetes.target
X_train_reg, X_temp_reg, y_train_reg, y_temp_reg = train_test_split(X_reg,y_reg,test_size=0.30,random_state=42)
X_val_reg, X_test_reg, y_val_reg, y_test_reg = train_test_split(X_temp_reg, y_temp_reg,test_size=0.50,random_state=42)

print("Training samples:", len(y_train_reg))
print("Validation samples:", len(y_val_reg))
print("Test samples:", len(y_test_reg))

depths_reg = range(1, 11)

train_rmse = []
val_rmse = []

for depth in depths_reg:
    reg_tree = DecisionTreeRegressor(max_depth=depth,random_state=42)
    reg_tree.fit(X_train_reg, y_train_reg)
    train_pred = reg_tree.predict(X_train_reg)
    val_pred = reg_tree.predict(X_val_reg)
    train_error = np.sqrt(mean_squared_error(y_train_reg, train_pred))
    val_error = np.sqrt(mean_squared_error(y_val_reg, val_pred))
    train_rmse.append(train_error)
    val_rmse.append(val_error)
    print(
        "Depth:", depth,
        "| Training RMSE:", round(train_error, 4),
        "| Validation RMSE:", round(val_error, 4)
    )

best_index_reg = np.argmin(val_rmse)
best_depth_reg = list(depths_reg)[best_index_reg]

print("Best max_depth based on validation RMSE:",best_depth_reg)
print("Best Validation RMSE:",round(val_rmse[best_index_reg], 4))

final_reg_tree = DecisionTreeRegressor(max_depth=best_depth_reg,random_state=42)
final_reg_tree.fit(X_train_reg,y_train_reg)

test_pred_reg = final_reg_tree.predict(X_test_reg)

rmse = np.sqrt(mean_squared_error(y_test_reg,test_pred_reg))
mae = mean_absolute_error(y_test_reg,test_pred_reg)

r2 = r2_score(y_test_reg,test_pred_reg)
tree_depth = final_reg_tree.get_depth()
n_leaves = final_reg_tree.get_n_leaves()

print("Final Test Results:")
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))
print("R²:", round(r2, 4))
print("Fitted Depth:", tree_depth)
print("Number of Leaves:", n_leaves)

"""In a regression tree using squared error each leaf predicts one constant value for all samples that reach that leaf.The mean target value minimizes the sum of squared errors within the leaf.Therefore the optimal prediction for a leaf is the average of the target values of its training samples.



|  | **Total** | **20** |
"""

