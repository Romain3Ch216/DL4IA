# What do Convolutional Neural Networks and Vision Transformers see?


*In this tutorial, you will compare how Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) work. You will implement techniques to interpret / get insights on the models' inner working from simple visualisation of attention (ViTs) and activation (CNNs) maps, to more sophisticated metrics based on recent literature (see references below).*

#### TODO 1

Complete the function `n_params`. Iterate over the model parameters with the `parameters` method, and return the total number of parameters.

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

#### TODO 4

Complete the functions `apply_bottleneck` and `get_activation_map` in order to compute the activation maps of the ResNet.

#### Question 5

What can you tell about the activation maps in regards to the ViT attention maps?

#### TODO 5

Complete the function `get_activation_score`, and plot the first 10 images that most strongly activate the 2nd and 40th convolutional kernels of the last layer. Try other kernels.

#### Question 6

Which features do the 2nd and 40th convolutional kernels of the last layer of the ResNet activate?

#### TODO 6

Complete the function `get_attention_score`, and plot the first 5 images that most strongly activate the attention heads of the last layer.

#### Question 7

Comment the difference between ViTs and CNNs. Remember that neither one of them was trained on ImageNet, or on a supervised data set!

#### TODO 7

Complete the functions `centered_gram_matrix`, `hilbert_schmidt_independence_criterion`, and `CKA`. 

#### Question 7

What is the value of the Centered Kernal Alignment between representations of the ViT and of the ResNet?

#### TODO 8

Complete the `get_vit_int_embs` and `get_cnn_int_embs` functions. How can you obtain image-level embeddings with a reasonable dimension?

#### Question 8

Comment the similarity of embeddings across layers. Are there differences between the ViT and the ResNet? Is the figure similar to the figure of the paper?

#### TODO / Question 9

How can we further compare the ViT and the ResNet?

#### TODO 10

Complete the function `resnet_receptive_field` to reproduce the Figure 6 of [], following the defintion of the effective receptive field in []. Then, do the same for ViTs by completing the functions `get_vit_center_embs`and `vit_receptive_field`. 

#### Question 10

What can you tell about the effective receptive fields of ResNets and ViTs?

#### Bonus questions

Are CNNs / ViTs sensitive to colors?