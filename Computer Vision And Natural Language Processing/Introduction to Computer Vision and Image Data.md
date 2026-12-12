---
title: "Introduction to Computer Vision and Image Data"
description: "Study notes covering the ML-to-Deep-Learning progression, image representation, CNN mechanics, convolution math, and core CNN layers."
layout: single
toc: true
toc_sticky: true
---

# Introduction to Computer Vision and Image Data

## 1. Learning Journey So Far

### From Classical Machine Learning to Deep Learning
* **Machine Learning (ML):**
  * Relies heavily on domain-driven **feature engineering** (crafting good features manually from raw data).
  * Broadly includes **Supervised Learning** (labeled inputs/outputs) and **Unsupervised Learning** (discovering structure/patterns in unlabeled data).
* **Deep Learning (DL):**
  * Shines when **crafting good features is tough**—such as raw pixels, audio, text, or complex spatial patterns.
  * Built on **Neural Networks**, starting with **Feed-Forward Neural Networks** trained via **Backpropagation** and non-linear **Activation Functions**.
  * Learns compact representations through **Embeddings** and **Autoencoders**.

### Why Deep Learning Fits Vision & Non-Tabular Data
* Handles **messy, raw data**, **non-tabular data** (images, audio, text, graphs), and **multi-modal data** (combining text, images, and other signals).
* **MNIST** serves as a classic entry-point benchmark dataset of handwritten digits ($28 \times 28$ grayscale images) for practicing image classification pipelines before moving to larger, more complex visual datasets.

---

## 2. How a Computer Represents an Image

* **Pixels:** An image is a 2D grid of picture elements (**pixels**). Each pixel holds numeric intensity value(s) representing brightness or color.
* **Channels:** Depth layers stacked across the spatial grid:
  * **Grayscale:** `1` channel—a 2D matrix of height $H$ and width $W$ ($H \times W \times 1$), typically values from `0` (black) to `255` (white) in 8-bit images.
  * **RGB Color:** `3` channels (**Red**, **Green**, **Blue**), giving a 3D tensor of shape $H \times W \times 3$.
* **Image as a Tensor:** A batch of $N$ RGB images is represented as a 4D tensor: $(N, H, W, C)$ (channels-last) or $(N, C, H, W)$ (channels-first).

---

## 3. What a CNN Is and Why It Is Useful for Images

* **Plain-Language Definition:** A **Convolutional Neural Network (CNN)** is a neural network designed to scan small local patches of an image at a time using shared detectors, gradually building from simple edges to complex shapes and objects.
* **Why Standard Feed-Forward (Dense) Networks Struggle on Images:**
  * Flattening even a modest image (e.g., $200 \times 200 \times 3 = 120{,}000$ inputs) into a dense layer creates massive weight matrices, causing high memory usage and overfitting.
  * Flattening discards 2D spatial neighborhood structure—adjacent pixels strongly relate to one another.
* **Key Advantages of CNNs:**
  * **Local connectivity:** Each neuron looks at a small local patch (receptive field) rather than every pixel at once.
  * **Parameter (weight) sharing:** The same small detector slides across the entire image, drastically cutting parameters compared to fully connected layers.
  * **Translation equivariance / approximate invariance:** A feature detector can spot a pattern (like an edge or curve) regardless of where it shifts in the frame.

---

## 4. Filters, Convolution, and Feature Maps

* **Filter (Kernel):** A small grid of learnable weights (e.g., $3 \times 3$ or $5 \times 5$) spanning the input channel depth ($C_{\text{in}}$). Different filters act as specialized pattern detectors (edges, corners, textures).
* **Convolution:** Sliding a filter across the input grid step-by-step (**stride**), computing the element-wise product (dot product) between the filter weights and the overlapping input patch, summing them, and adding a **bias**.
* **Feature Map (Activation Map):** The 2D (or multi-channel 3D) output grid produced by applying a filter across the spatial dimensions. High values indicate strong matches for that filter's pattern at those locations. Stacking $K$ filters produces a feature map with $K$ output channels.

---

## 5. Calculating Parameters and Output Size of a Convolution Layer

### Notation
* $H_{\text{in}}, W_{\text{in}}$: Input height and width
* $K_h, K_w$ (or $K \times K$ for square kernels): Filter height and width
* $C_{\text{in}}$: Number of input channels
* $C_{\text{out}}$ (or $K$): Number of filters / output channels
* $P$: Padding on each side (assuming symmetric padding $P$ on top/bottom and left/right)
* $S$: Stride (step size when sliding the filter)

### Output Spatial Dimensions
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P - K_h}{S} \right\rfloor + 1$$

$$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P - K_w}{S} \right\rfloor + 1$$

The output feature map shape for a single image is $(H_{\text{out}}, W_{\text{out}}, C_{\text{out}})$ (channels-last).

### Number of Learnable Parameters
Each individual filter has $K_h \times K_w \times C_{\text{in}}$ weights plus `1` bias term. For $C_{\text{out}}$ filters:

$$\text{Parameters} = C_{\text{out}} \times (K_h \times K_w \times C_{\text{in}} + 1)$$

### Quick Worked Example
Suppose we have a $32 \times 32 \times 3$ input, apply $16$ filters of size $3 \times 3$, with padding $P = 1$ and stride $S = 1$:
* **Output size:** $\lfloor (32 + 2(1) - 3) / 1 \rfloor + 1 = 32 \rightarrow 32 \times 32 \times 16$
* **Parameters:** $16 \times (3 \times 3 \times 3 + 1) = 16 \times 28 = 448$

---

## 6. Roles of ReLU, Pooling, and the Classifier in a Basic CNN

| Component | Primary Role | Key Effect in the Network |
| :--- | :--- | :--- |
| **ReLU** ($\max(0, x)$) | Non-linear activation | Introduces non-linearity after linear convolutions so the network can learn complex functions; zeros out negative values, speeding up training and reducing vanishing gradients compared to saturating activations. |
| **Pooling** (e.g., Max Pooling) | Spatial downsampling | Shrinks width and height (commonly $2 \times 2$ with stride $2$), lowers compute and memory in deeper layers, and adds small spatial translation tolerance. Contains **no learnable parameters**. |
| **Classifier** (Flatten/GAP + Dense + Output) | Task prediction | Converts spatial feature maps into a 1D vector (via flattening or Global Average Pooling) and passes it through linear/fully connected layers to output class logits or probabilities (e.g., softmax). |