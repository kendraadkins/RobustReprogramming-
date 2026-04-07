# Robustness Reprogramming for Representation Learning

## About This Project
This work was presented at Undergraduate Research Day at the Capitol (2026).

This project was completed as part of undergraduate research in machine learning and explores improving neural network robustness without modifying model weights.

I worked on implementing and experimenting with robustness reprogramming techniques across multiple architectures, including MLPs, convolutional networks, and ResNets. This includes running adversarial robustness evaluations, analyzing model behavior under input perturbations, and comparing different reprogramming paradigms.

Key contributions:
- Implemented training and evaluation pipelines for CIFAR-10 and MNIST models  
- Applied robustness reprogramming techniques across multiple model architectures  
- Integrated adversarial attack methods (AutoAttack) to evaluate model robustness  
- Analyzed performance trade-offs between robustness and computational cost  

## Technologies Used
- Python  
- PyTorch  
- NumPy  
- Adversarial Machine Learning (AutoAttack)  
- CIFAR-10 / MNIST datasets  

---

This repository contains code and experiments based on the paper:  
**Robustness Reprogramming for Representation Learning**  
[[arXiv](https://arxiv.org/abs/2410.04577)]

This work explores whether a well-trained deep learning model can be reprogrammed to improve robustness against adversarial or noisy inputs without modifying its parameters. A nonlinear robust pattern matching approach is introduced as an alternative to traditional feature transformations, along with three reprogramming paradigms that balance robustness and computational efficiency.

## Vanilla Linear Pattern Matching (LPM) vs. Nonlinear Robust Pattern Matching (NRPM)
![](./model_comparison.png)

## Robustness Reprogramming via Three Paradigms
![](./paradigm.png)

### Paradigm 1
No fine-tuning required; improves robustness with minimal computational cost.

### Paradigm 2
Partial fine-tuning; achieves stronger robustness with moderate cost.

### Paradigm 3
Full fine-tuning; provides the highest robustness with increased computational cost.

---

## Running the Project

### MLP (MNIST)
```bash
python mnist_mlp.py

### Convolutional Model (MNIST)
python mnist_lenet.py

### ResNet(CIFAR-10)
python train_cifar10_resnet.py   # training
python test_cifar10_resnet.py    # testing

## Citation

If you find this work helpful, please consider citing:

@misc{hou2024robustnessreprogrammingrepresentationlearning,
      title={Robustness Reprogramming for Representation Learning}, 
      author={Zhichao Hou and MohamadAli Torkamani and Hamid Krim and Xiaorui Liu},
      year={2024},
      eprint={2410.04577},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.04577}, 
}
