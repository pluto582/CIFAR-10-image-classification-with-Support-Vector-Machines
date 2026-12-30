# CIFAR-10 image classification with Support Vector Machines

## 1. Summary

In this project, Support Vector Machines were trained to separate all 10 classes of CIFAR-10. I wrote the linear SVM without a ready-made SVM library. For the polynomial and the RBF kernel, the kernel functions are written in the code, while the optimization problem is solved by scikit-learn.

- The best SVM is the **RBF, with 47.5%** on the 10,000 test samples. Next are the polynomial with 45.6% and my own linear one with 39.5%.
- The MLP with one hidden layer and hinge loss reached 47.6%, practically the same as the RBF. (In my previous project, with a different setup, I had reached 52.1% with my own implementation, but on all the data instead of 10,000)
- All the SVMs beat 1-NN (31.1%), 3-NN (30.8%) and the nearest class centroid (27.6%). Random guessing gives about 10%.

## 2. Data and preparation

CIFAR-10 has 50,000 training images and 10,000 test images, in 10 classes. Each image has 32×32 pixels and 3 colors, so 3072 numbers.

- **Scaling:** all values were divided by 255, so they are between 0 and 1. Without this, the slopes become huge and the training is not stable.
- **Split:** to choose the parameters, 5,000 training images were used, and another 5,000 for validation. The test images were not used for any choice.
- **PCA:** 91% of the variance was kept. This way each image is described by 108 numbers instead of 3072. The PCA was computed only from the training images, so that no information leaks from the validation or the test set.
- **Final training:** with the chosen parameters, all the models were trained again on 10,000 images (110 numbers per image after PCA) and measured on all 10,000 test images.

I did not use all 50,000 images for comparing the models and choosing hyperparameters, because an SVM with a kernel compares the training images with each other. Time and memory grow at least with the square of their number. At the end I ran one training with all the images for the RBF (the best of all), to see how much better it can generalize with more images. However, it is not fair to compare this result with the other methods. The RBF with 50,000 gave 55.4%!

## 3. The algorithm

### 3.1 Linear SVM for two classes

Each sample x has a class y = +1 or −1. The SVM looks for a hyperplane w·x + b = 0 that separates the classes with the largest possible margin. The width of the margin is 2/‖w‖, so a large margin means a small ‖w‖. Because the classes overlap, mistakes are allowed at a cost. The function we minimize is:

$$
J(w,b)=\tfrac12\lVert w\rVert^2+C\sum_i \xi_i,\qquad \xi_i=\max\bigl(0,\;1-y_i(w\cdot x_i+b)\bigr)
$$

ξᵢ shows how much sample i is missing to be outside the margin, on the correct side. The parameter C is the "price" of each mistake: a large C means fewer mistakes in training but a narrower margin.
J is convex, as a sum of convex functions, so every local minimum is also a global one. If V is the set of samples with ξᵢ > 0, then:

$$
\frac{\partial J}{\partial w}=w-C\sum_{i\in V}y_i x_i,\qquad \frac{\partial J}{\partial b}=-C\sum_{i\in V}y_i
$$

In each step, w and b move opposite to the slope. The step size gets smaller over time: lr / (1 + 0.01·t). The base of the code is:

```python
for t in range(steps):
    scores = X @ w + b
    xi = np.maximum(0, 1 - y * scores)
    costs.append(0.5 * w @ w + C * xi.sum())

    broken = xi > 0 # rule
    slope_w = w - C * (y[broken] @ X[broken])
    slope_b = -C * y[broken].sum()

    step = lr / (1 + 0.01 * t)
    w = w - slope_w*step
    b = b - slope_b * step
```

As a check, I trained the function on only two points, x = 2 (class −1) and x = 8 (class +1). The solution by hand is w = 1/3 and b = −5/3, and the program ended up at the same solution (final cost 0.056).

### 3.2 From 2 to 10 classes

At first I tried "one class against all the others" (10 SVMs). Each SVM had about 500 samples of the one class and 4,500 of the rest. In this problem, answering "no" to everything costs on average 2 · 500 · C, which is 10 for C = 0.01. As a result, the model prefers to say no instead of yes. That's why I switched to **one SVM for each pair of classes**: 45 SVMs with balanced data, where each SVM votes and the class with the most votes wins.

Linear SVM, validation accuracy with the two ways. In the first way the validation set had 2,000 images, in the second 5,000.

| C     | one against all | per pair of classes |
| :---- | :-------------: | :-----------------: |
| 0.001 |      0.314      |        0.362        |
| 0.01  |      0.362      |        0.378        |
| 0.1   |      0.326      |        0.376        |
| 1     |      0.298      |        0.374        |

### 3.3 Kernels

When the classes are not separated well linearly, the data is mapped to a space with more dimensions, Φ(x). In the dual form of the problem the data appears only as dot products, so the kernel K(a, b) = Φ(a)·Φ(b) is enough and Φ does not need to be computed. We maximize:

$$
\sum_i\alpha_i-\tfrac12\sum_i\sum_j\alpha_i\alpha_j y_i y_j K(x_i,x_j),\qquad 0\le\alpha_i\le C,\qquad \sum_i\alpha_i y_i=0
$$

The samples with αᵢ > 0 are the support vectors. Two non-linear kernels were used:

- **Polynomial:** K(a, b) = (a·b + 1)ᵈ
- **RBF:** K(a, b) = exp(−‖a − b‖² / 2σ²). A small σ means that each sample affects only its close neighbours.

The two kernels are written as functions in the program and are given to scikit-learn's `SVC`, which finds the αᵢ.

## 4. Choosing the parameters

The parameters were tested one by one, or in pairs when one affects the other. The learning rate and the steps were chosen by the **cost**, because they only decide how well we reach the minimum. The rest were chosen by the **validation accuracy**. With 5,000 images, differences below about 0.01 were considered a tie, and then the smaller C was preferred. All the measurements are in the appendix.

### 4.1 Linear SVM

![Figure 1](images/linear_lr_steps.png)

- **lr = 0.01:** gives the lowest cost (4.618). With 0.001 the training doesn't have time to reach the minimum, while with 0.1 the steps are too big.
- **300 steps:** the cost is 4.625 in 1.2 s, versus 4.618 in 3.8 s for 1000 steps. The accuracy is practically the same.

![Figure 2](images/linear_C.png)

**C = 0.01:** has the best validation (0.378). For a larger C the training accuracy goes up, but the validation accuracy doesn't (overfitting).

### 4.2 Polynomial kernel

![Figure 3](images/poly_degree_C.png)

- **d = 2, C = 0.0001:** degree 2 is better than 3 and 4, which memorize the training data more. C = 0.001 gave 0.412 versus 0.406, so a tie, but with 98% training accuracy, which shows overfitting. That's why the smaller C was chosen.

### 4.3 RBF kernel

![Figure 4](images/rbf_sigma_C.png)

- **Effect of σ:** with σ = 3 the SVM memorizes the images (99.9% in training, 27.2% in validation). With σ = 40 it is very "smooth" and looks like a linear one. The best is somewhere in between.
- **σ = 7, C = 1:** four combinations gave from 0.443 to 0.447, so a tie. The one with the smallest C was chosen (0.446).

## 5. Final results

Final results. Training on 10,000 images, testing on 10,000 images.

| Method | Training | Test | Training time (s) | Prediction time (s) |
|:---|:---:|:---:|:---:|:---:|
| Linear SVM, my implementation (C = 0.01) | 0.441 | 0.395 | 2.63 | 0.03 |
| Polynomial SVM (d = 2, C = 0.0001) | 0.735 | 0.456 | 1.80 | 0.91 |
| **RBF SVM (σ = 7, C = 1)** | **0.799** | **0.475** | **1.57** | **1.18** |
| 1 nearest neighbour | 1.000 | 0.311 | 0.00 | 0.16 |
| 3 nearest neighbours | 0.573 | 0.308 | 0.00 | 0.15 |
| Nearest class centroid | 0.274 | 0.276 | 0.01 | 0.00 |
| MLP, 1024 hidden neurons, hinge loss | 0.953 | 0.476 | 3.64 | 0.03 |

![Figure 5](images/final_accuracy.png)

**Accuracy of each method in training and in testing.**

![Figure 6](images/final_time.png)

**Training time and prediction time for 10,000 images, on my personal computer.**

## 6. Examples of correct and wrong classification

![Figure 7](images/examples.png)

**Figure 7:** Random test images and the predictions of the SVM with the RBF kernel. Top: correct. Bottom: wrong.

Many mistakes are explained by the colors and the background. The deer in the snow, with a light blue and white background, was classified as an airplane. Intuitively I would say that PCA also plays a role in this, since it may have given more weight to the background as more important. The ship with the red bottom was classified as a truck. The dog that was classified as a cat is the most common kind of mistake, as the confusion matrix shows, which is expected.

![Figure 8](images/confusion_matrix.png)

- **Easiest classes:** ship (65.6%), frog (55.8%), airplane (55.4%).
- **Hardest classes:** cat (32.9%), dog (35.9%), deer (37.0%), bird (37.5%).
- **Most common mistakes:** dog as cat (215), deer as bird (200), automobile as truck (181), cat as dog (180), airplane as ship (177). These are classes with a similar shape or a similar background.

## 7. Conclusions

The SVMs with a non-linear kernel beat the linear SVM and the simple methods, and the RBF was equivalent to an MLP with one hidden layer. With all the images the RBF reached 55.4%, but the models still see only pixel values and not shapes. A possible improvement is better features, for example from a convolutional network.

## Appendix: all the tests

Training on 5,000 images, validation on another 5,000. Where there is a "–", the value was not measured. The chosen values are in bold.

| Settings | Training | Validation | Training time (s) | Support vectors | Final cost |
|:---|:---:|:---:|:---:|:---:|:---:|
| Linear, C=0.01, 1000 steps, lr=0.001 | 0.425 | 0.377 | 3.94 | – | 4.857 |
| Linear, C=0.01, 1000 steps, lr=0.003 | 0.444 | 0.381 | 3.83 | – | 4.657 |
| **Linear, C=0.01, 1000 steps, lr=0.01** | **0.454** | **0.378** | **3.78** | **–** | **4.618** |
| Linear, C=0.01, 1000 steps, lr=0.03 | 0.454 | 0.380 | 3.77 | – | 4.619 |
| Linear, C=0.01, 1000 steps, lr=0.1 | 0.443 | 0.358 | 3.67 | – | 4.793 |
| Linear, C=0.01, lr=0.01, steps=100 | 0.442 | 0.379 | 0.41 | – | 4.664 |
| **Linear, C=0.01, lr=0.01, steps=300** | **0.452** | **0.380** | **1.19** | **–** | **4.625** |
| Linear, C=0.01, lr=0.01, steps=1000 | 0.454 | 0.378 | 3.83 | – | 4.618 |
| Linear, C=0.01, lr=0.01, steps=3000 | 0.455 | 0.379 | 11.44 | – | 4.617 |
| Linear, 1000 steps, C=0.0001 | 0.285 | 0.263 | 4.67 | – | 0.07761 |
| Linear, 1000 steps, C=0.001 | 0.400 | 0.362 | 4.14 | – | 0.5888 |
| **Linear, 1000 steps, C=0.01** | **0.454** | **0.378** | **3.80** | **–** | **4.618** |
| Linear, 1000 steps, C=0.1 | 0.469 | 0.376 | 3.64 | – | 40.06 |
| Linear, 1000 steps, C=1 | 0.472 | 0.374 | 3.65 | – | 389.0 |
| Polynomial, d=2, C=10⁻⁵ | 0.433 | 0.323 | 0.37 | 4873 | – |
| **Polynomial, d=2, C=0.0001** | **0.769** | **0.406** | **0.54** | **4700** | **–** |
| Polynomial, d=2, C=0.001 | 0.981 | 0.412 | 1.11 | 4643 | – |
| Polynomial, d=3, C=10⁻⁷ | 0.561 | 0.313 | 0.59 | 4779 | – |
| Polynomial, d=3, C=10⁻⁶ | 0.895 | 0.372 | 0.80 | 4646 | – |
| Polynomial, d=3, C=10⁻⁵ | 0.992 | 0.374 | 0.98 | 4533 | – |
| Polynomial, d=4, C=10⁻⁹ | 0.593 | 0.267 | 0.63 | 4801 | – |
| Polynomial, d=4, C=10⁻⁸ | 0.878 | 0.334 | 0.79 | 4674 | – |
| Polynomial, d=4, C=10⁻⁷ | 0.983 | 0.354 | 0.90 | 4579 | – |
| RBF, σ=3, C=1 | 0.999 | 0.272 | 0.65 | 4998 | – |
| RBF, σ=5, C=1 | 0.945 | 0.429 | 0.59 | 4926 | – |
| **RBF, σ=7, C=1** | **0.818** | **0.446** | **0.46** | **4869** | **–** |
| RBF, σ=10, C=1 | 0.646 | 0.435 | 0.38 | 4790 | – |
| RBF, σ=20, C=1 | 0.460 | 0.397 | 0.34 | 4813 | – |
| RBF, σ=40, C=1 | 0.388 | 0.354 | 0.35 | 4907 | – |
| RBF, σ=7, C=0.1 | 0.419 | 0.342 | 0.36 | 4952 | – |
| RBF, σ=7, C=10 | 0.998 | 0.443 | 0.72 | 4915 | – |
| RBF, σ=7, C=100 | 1.000 | 0.440 | 0.73 | 4914 | – |
| RBF, σ=10, C=0.1 | 0.394 | 0.340 | 0.38 | 4933 | – |
| RBF, σ=10, C=10 | 0.967 | 0.443 | 0.75 | 4785 | – |
| RBF, σ=10, C=100 | 1.000 | 0.434 | 0.87 | 4817 | – |
| RBF, σ=14, C=0.1 | 0.358 | 0.327 | 0.36 | 4948 | – |
| RBF, σ=14, C=1 | 0.534 | 0.418 | 0.36 | 4784 | – |
| RBF, σ=14, C=10 | 0.840 | 0.447 | 0.61 | 4651 | – |
| RBF, σ=14, C=100 | 0.994 | 0.427 | 1.10 | 4694 | – |
