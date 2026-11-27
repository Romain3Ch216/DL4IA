# What do Convolutional Neural Networks and Vision Transformers see?


*In this tutorial, you will compare how Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) work. You will implement techniques to interpret / get insights on the models' inner working from simple visualisation of attention (ViTs) and activation (CNNs) maps, to more sophisticated metrics based on recent literature (see references below).*

#### TODO 1

Complete the function `n_params`. Iterate over the model parameters, and return the total number of parameters.

#### Question 1

How many parameters does the ViT have?

#### Question 2

What will be the size of the attention maps?

#### TODO 2

Complete the functions `apply_self_attention` and `get_self_attention`.

#### Question 3

How many skip connections are there in one layer of the ViT?

#### TODO 3

Complete the function `prepare_CLS_attention`, and plot the attention of the [CLS] token with respect to the patches for the first and last layer of the ViT.

#### Question 4

What can you tell about the attention maps?