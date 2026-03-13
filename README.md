# Physics-Guided Neural Network for Young’s Modulus Identification

A **Physics-Constrained Machine Learning pipeline** for identifying the **Young’s modulus of multilayer hyperelastic structures** from indentation experiments.

This repository implements a **Physics-Guided Neural Network (PGNN)** that integrates **analytical contact mechanics** with **deep learning** to solve an inverse mechanical problem.

The method combines:

- experimental force–indentation measurements
- physics-based stiffness modelling
- neural network parameter estimation

The neural network predicts material properties while the **embedded physics model evaluates the mechanical response**, ensuring physically consistent learning.

---

# Associated Publication

**Rekatsinas et al. (2025)**  
*A Physics Constrained Machine Learning Pipeline for Young’s Modulus Prediction in Multimaterial Hyperelastic Cylinders Guided by Contact Mechanics*  
Advanced Intelligent Discovery. :contentReference[oaicite:1]{index=1}

---

# Motivation

Identifying material properties from mechanical experiments is a classical **inverse problem in computational mechanics**.

Traditional approaches rely on:

- Finite Element Model Updating
- Gradient-based optimization
- Bayesian calibration
- Global search algorithms

However these methods often suffer from:

- high computational cost
- slow convergence
- sensitivity to noise
- difficulty handling nonlinear material behavior

Physics-guided machine learning offers a **data-efficient alternative**, combining physical modelling with neural networks.

This repository implements such a **hybrid physics–ML framework**.

---

# Method Overview

The proposed framework integrates **machine learning with analytical mechanics**.

Instead of predicting forces directly, the neural network predicts **material parameters**, which are evaluated using a **contact mechanics model**.

## Pipeline
Experimental Data
(F, δ)
│
▼
Physics-Guided Neural Network
│
▼
Predicted Young's Moduli
[E1, E2, E3]
│
▼
Contact Mechanics Model
│
▼
Predicted Force
F_pred
│
▼
Loss Evaluation
(MSE + Physics Constraints)
│
▼
Optimization


---

# Neural Network Architecture

The PGNN architecture is designed for **stable and physically consistent training**.
Input Layer
(F, δ)

Hidden Layers
Dense(72) + BatchNorm + Tanh
Dense(72) + BatchNorm + Tanh
Dense(72) + BatchNorm + Tanh

Output Layer
Dense(3)

Custom Physics Activation
→ bounded Young’s modulus predictions


Outputs represent the Young's modulus of **three structural layers**:
E1,E2,E3


---

# Physics Model

The predicted material parameters are inserted into a **layered cylindrical indentation model**.

The predicted force follows a nonlinear indentation relation:
F = k_eff · δ^exp


where:

- `k_eff` is the effective stiffness of the layered structure
- `δ` is indentation depth
- `exp` depends on the indentation regime

The stiffness is computed using:

- Hertzian contact mechanics
- layer bending stiffness
- hyperelastic corrections

This physics model acts as a **differentiable constraint during training**.

---

# Loss Function

Training minimizes a hybrid physics-constrained loss:
Loss = DataLoss + PhysicsConstraint


## Data term
MSE(F_obs − F_pred)


## Physics constraint

A hinge penalty ensures structural stiffness ordering:
E2 ≥ E3


This prevents physically unrealistic parameter solutions.

---

# Training Strategy

The model is optimized using:

- **Adam optimizer**
- **Cosine annealing learning rate scheduling**
- **Gradient clipping**
- **Deterministic training**

Early stopping occurs when:

1. the loss stops improving, or
2. the predicted Young's moduli stabilize.

---


This ensures reproducible training results.

---

# Applications

This framework can be applied to a wide range of **inverse mechanics problems**, including:

- soft biological tissue characterization
- multilayer composite materials
- polymer indentation experiments
- soft robotics materials
- structural health monitoring

---

# Future Work

Potential extensions include:

- Physics-informed neural operators
- Bayesian inference for uncertainty quantification
- multi-scale material modelling
- integration with finite element simulations

---

# Citation

If you use this code, please cite:
@article{rekatsinas2025pgnn,
title={A Physics Constrained Machine Learning Pipeline for Young’s Modulus Prediction in Multimaterial Hyperelastic Cylinders Guided by Contact Mechanics},
author={Rekatsinas, Christoforos and others},
journal={Advanced Intelligent Discovery},
year={2025}
}


---

# Contact

Christoforos Rekatsinas  
Institute of Informatics and Telecommunications  
NCSR Demokritos

For questions or collaborations feel free to open an issue.
