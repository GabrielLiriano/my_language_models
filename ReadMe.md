# My Language Models

With this project, I aim to explore different AI architectures used for language modeling.
Starting from basic vanilla RNNs, I will move to better models like LSTMs, GRUs, Transformers and SSMs. At the present moment, I have only a basic grasp over linear algebra and calculus. So I hope to build a strong understanding of the mathematics that make the models work, as my math skills progress in tandem with the project.

**When AI is used**:

AI is used to clear doubts about the code, suggest improvements, and/or investigate useful resources to build the mathematical understanding/intution required to make a working implementation of the model.

It is also used to check if manually typed code fits Python programming conventions and good practices.

**When it is NOT used**:

AI-generated code will not be used for first implementations. I should struggle a little bit writing them myself so that I have a clear picture of how the math transfers onto code.

## Techstack:

NumPy for: initial implementation of the architecture.

JAX for: final implementation + autograd vs manual gradient comparisons.

NiceGUI for: Chat UI Experience. (late stages of the project)

## General Workflow

1. Initial investigation.
2. Define architecture and expectations.
3. Make a small toy Python implementation (restricted to scalar math when possible).
4. Make a working NumPy implementation. (transition to matrix/vector math)
5. Make a final, complete implementation in JAX.
6. Compare the models and revise the code.
7. Create a summary of the findings 

Throughout this project, I will do my best attempt at keeping scientific documentation of the models and code (i.e. architecture, performance, tradeoffs, etc...).