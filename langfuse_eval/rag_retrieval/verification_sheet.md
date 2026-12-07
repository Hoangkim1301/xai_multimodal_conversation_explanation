# Verification sheet (issue #255)

Mark each question once: tick exactly one of correct, wrong or ambiguous. Then run
`simxai-langfuse-eval rag-retrieval verify-apply <this file>`. Judge the question
against its evidence and the document: correct means the evidence answers it and the
gold location is the passage (for unanswerable: the document does not answer it).

40 questions (seed 255, 8 per type).

### 1. `fact-004`

**Type:** factual

**Question:** According to the deep Taylor LRP rules, what condition on R_i indicates that an input variable is relevant for a positive prediction?

**Evidence** (montavon_review.pdf):

> These rules produce for positive predictions a positive heatmp, where input variables are deemed relevant if $R_i > 0$ or irrelevant if $R_i = 0$.

**Where:** montavon_review.pdf, p. 8, section `6. Recommendations and Tricks for LRP > 6.2. How to Choose the LRP Rules for Explanation`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 2. `fact-021`

**Type:** factual

**Question:** In the interpretability framework by Doshi-Velez, Kim, and colleagues, what term is used to describe the basic units of explanation?

**Evidence** (doshi_velez_kim.pdf):

> Here, we define *cognitive chunks* to be the basic units of explanation.

**Where:** doshi_velez_kim.pdf, p. 8, section `4 Open Problems in the Science of Interpretability, Theory and Practice > 4.3 Hypothesis: method-related latent dimensions of interpretability`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 3. `fact-041`

**Type:** factual

**Question:** What loss function does DiCE use for counterfactual generation, and what is its behavior when the classifier output exceeds a threshold?

**Evidence** (dice.pdf):

> Therefore, we use a *hinge*-loss function that ensures zero penalty as long as $f(c)$ is above a fixed threshold above $0.5$ when the desired class is $1$ (and below a fixed threshold when the desired class is $0$).

**Where:** dice.pdf, p. 4, section `3 COUNTERFACTUAL GENERATION ENGINE > 3.3 Practical considerations`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 4. `fact-059`

**Type:** factual

**Question:** What weight initialization scheme was used for the CNN on MNIST randomization tests?

**Evidence** (sanity_checks.pdf):

> The weight initialization scheme followed was a truncated normal distribution (mean: 0, std: 0.01).

**Where:** sanity_checks.pdf, p. 14, section `B DNN Architecture, Training, Randomization & Metrics`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 5. `fact-051`

**Type:** factual

**Question:** What test set accuracy did the CNN architecture achieve when trained on the MNIST dataset?

**Evidence** (sanity_checks.pdf):

> The final test set accuracy of this model is 99.2 percent.

**Where:** sanity_checks.pdf, p. 14, section `B DNN Architecture, Training, Randomization & Metrics`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 6. `fact-038`

**Type:** factual

**Question:** What is the open-source implementation URL for the DiverseCF framework?

**Evidence** (dice.pdf):

> Our open-source implementation is available at https://github.com/microsoft/DiCE which can be used to generate counterfactual examples for any other dataset or ML model.

**Where:** dice.pdf, p. 12, section `A SUPPLEMENTARY MATERIALS`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 7. `fact-003`

**Type:** factual

**Question:** According to the Doshi-Velez and Kim framework, what model preference do domain experts tend to have over smaller models?

**Evidence** (doshi_velez_kim.pdf):

> For example, domain experts may expect or prefer a somewhat larger and sophisticated model—which confirms facts they know—over a smaller, more opaque one.

**Where:** doshi_velez_kim.pdf, p. 8, section `4 Open Problems in the Science of Interpretability, Theory and Practice > 4.2 Hypothesis: task-related latent dimensions of interpretability`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 8. `fact-024`

**Type:** factual

**Question:** On what task domain were the LRP-α1β0 and LRP-α2β1 rules demonstrated to work well, according to reference [34]?

**Evidence** (montavon_review.pdf):

> The LRP-$\alpha_1\beta_0$ and LRP-$\alpha_2\beta_1$ rules were shown to work well on image classification [34]

**Where:** montavon_review.pdf, p. 8, section `6. Recommendations and Tricks for LRP > 6.2. How to Choose the LRP Rules for Explanation`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 9. `table-020`

**Type:** table

**Question:** Which positive neuron concepts were identified by Grad-CAM for the 'Book-store' class in the Places365 textual explanation experiment?

**Evidence** (gradcam.pdf):

> | 78 | Book |
> | 518 | Shelf |
> | 517 | Shelf |
> | 158 | Shelf |

**Where:** gradcam.pdf, p. 11, section `8 Grad-CAM for Image Captioning and VQA > 8.1 Image Captioning`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 10. `table-005`

**Type:** table

**Question:** In the Runway class textual explanation table from the Grad-CAM paper, what negative concept corresponds to neuron ID 404?

**Evidence** (gradcam.pdf):

> | 225 | Airplane | 404 | Swimming Pool |

**Where:** gradcam.pdf, p. 20, section `3. Visual Question Answering (VQA) > (b) Runway`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 11. `table-017`

**Type:** table

**Question:** What propagation rule does the deep Taylor LRP framework specify for real-valued inputs in the first layer, as shown in the table by Montavon et al.?

**Evidence** (montavon_review.pdf):

> | Real values ($x_i \in \mathbb{R}$) | $R_i = \frac{w^+_{ij}}{\sum_j w^+_{ij}} R_j$ |

**Where:** montavon_review.pdf, p. 7, section `5. The LRP Explanation Framework > 5.2. LRP and Deep Taylor Decomposition`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 12. `table-009`

**Type:** table

**Question:** What attributions does LRP assign to x1 and x2 for the network f(x1, x2) at input x1=3, x2=1?

**Evidence** (integrated_gradients.pdf):

> | LRP | $x_1 = 1.5,\ x_2 = -0.5$ |

**Where:** integrated_gradients.pdf, p. 10, section `8. Conclusion > B. Attribution Counter-Examples`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 13. `table-013`

**Type:** table

**Question:** What is the top-1 localization error for the Grad-CAM variant that uses Deconv ReLU in the backward pass?

**Evidence** (gradcam.pdf):

> | Grad-CAM with Deconv ReLU | 83.95 |

**Where:** gradcam.pdf, p. 14, section `2. Design choices`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 14. `table-015`

**Type:** table

**Question:** What is the top-1 localization error for the Grad-CAM variant that uses absolute gradients on the ILSVRC-15 validation set?

**Evidence** (gradcam.pdf):

> | Grad-CAM with Absolute gradients | 58.19 |

**Where:** gradcam.pdf, p. 14, section `2. Design choices`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 15. `table-019`

**Type:** table

**Question:** What were the BUS-11 context awareness ratings for both TALKToModel and SIMXAI?

**Evidence** (simxai.pdf):

> | Q4 Chatbot kept track of conversation context | Context Awareness | 3.13 ± 1.31 | 4.37 ± 0.93 |

**Where:** simxai.pdf, p. 16, section `Figure 6: Comparison between single‑turn and multi‑turn parsing. > Pairwise comparison.`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 16. `table-010`

**Type:** table

**Question:** What is the average number of semantic edits and success rate for V-CECE Local on Visual Genome with ResNet18?

**Evidence** (vcece.pdf):

> | V.CECE$_{\text{Local}}$ | **2.53** | 96.41 | **2.06** | 96.59 | **2.68** | 93.36 | ✓ |

**Where:** vcece.pdf, p. 9, section `4 Experiments > 4.2 Results on Visual Genome`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 17. `multi-015`

**Type:** multi_section

**Question:** What is the pixel-flipping method described in Section 7.2, and what unexpected behavior did Lapuschkin et al. observe in Fisher vector classifiers in Section 8.1?

**Evidence** (montavon_review.pdf):

> The method was introduced for image data under the name "pixel-flipping" [5, 42], and was also adapted to text data, where words selected for removal have their word embeddings set to zero [3].

**Evidence** (montavon_review.pdf):

> The deep neural network looks at the contour of the actual horse, whereas the Fisher vector model (of more rudimentary structure and trained with less data) relies mostly on a copyright tag, that happens to be present on many horse images.

**Where:** montavon_review.pdf, p. 10, section `7. Quantifying Explanation Quality > 7.2. Explanation Selectivity`; montavon_review.pdf, p. 11, section `8. Applications > 8.1. Model Validation`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 18. `multi-006`

**Type:** multi_section

**Question:** How does the SHAP framework characterize LIME's explanation model, and what does it reveal about LIME's original parameter choices?

**Evidence** (shap.pdf):

> The local linear explanation model that LIME uses adheres to Equation 1 exactly and is thus an additive feature attribution method.

**Evidence** (shap.pdf):

> The LIME choices for these parameters are made heuristically; using these choices, Equation 2 does not recover the Shapley values.

**Where:** shap.pdf, p. 2, section `2 Additive Feature Attribution Methods > 2.1 LIME`; shap.pdf, p. 5, section `4 SHAP (SHapley Additive exPlanation) Values > 4.1 Model-Agnostic Approximations > Kernel SHAP (Linear LIME + Shapley values)`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 19. `multi-020`

**Type:** multi_section

**Question:** What was the realism validation approach for SIMXAI's generated dialogues, and how many participants completed the user study sessions?

**Evidence** (simxai.pdf):

> we asked five members of our research group with a background in machine learning to assess the realism of user utterances in the synthetically generated explanatory conversations

**Evidence** (simxai.pdf):

> Across 30 completed sessions, integrating SIMXAI into TALKTOMODEL improved both objective task performance and subjective user experience.

**Where:** simxai.pdf, p. 11, section `B Realism Validation`; simxai.pdf, p. 12, section `D User Study Details > D.3 Results`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 20. `multi-010`

**Type:** multi_section

**Question:** What advantage does DiverseCF demonstrate over MixedIntegerCF when explaining linear models, and what assumption about model access limits the DiverseCF framework?

**Evidence** (dice.pdf):

> DiverseCF outperforms MixedIntegerCF by finding 100% valid counterfactuals and the gap with MixedIntegerCF increases as $k$ increases.

**Evidence** (dice.pdf):

> First, our method assumes knowledge of the gradient of the ML model. It is useful to construct methods that can work for fully *black-box* ML models.

**Where:** dice.pdf, p. 8, section `Figure 2: Comparisons of DiverseCF with MixedIntegerCF on %Valid CFs, diversity, proximity, and sparsity on linear ML models. > 5.1.2 Explaining linear ML models (Figure 2).`; dice.pdf, p. 10, section `7 CONCLUDING DISCUSSION`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 21. `multi-014`

**Type:** multi_section

**Question:** What is the local accuracy property in the SHAP framework, and how do SHAP values satisfy it?

**Evidence** (shap.pdf):

> The first desirable property is *local accuracy*. When approximating the original model $f$ for a specific input $x$, local accuracy requires the explanation model to at least match the output of $f$ for the simplified input $x'$ (which corresponds to the original input $x$).

**Evidence** (shap.pdf):

> SHAP values provide the unique additive feature importance measure that adheres to Properties 1-3 and uses conditional expectations to define simplified inputs.

**Where:** shap.pdf, p. 4, section `3 Simple Properties Uniquely Determine Additive Feature Attributions`; shap.pdf, p. 5, section `4 SHAP (SHapley Additive exPlanation) Values`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 22. `multi-016`

**Type:** multi_section

**Question:** What is the role of the 1-NN classifier in DiCE's evaluation framework, and how does the number of training examples compare to LIME's approach?

**Evidence** (dice.pdf):

> we train a 1-nearest neighbor (1-NN) classifier that predicts the output class of any new input

**Evidence** (dice.pdf):

> Note that our 1-NN classifiers are based on only $k \approx 10$ counterfactuals, while LIME's linear classifiers are based on 5,000 samples.

**Where:** dice.pdf, p. 5, section `4 EVALUATING COUNTERFACTUALS > 4.2 Approximating the local decision boundary`; dice.pdf, p. 6, section `4 EVALUATING COUNTERFACTUALS > 4.4 Baselines`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 23. `multi-002`

**Type:** multi_section

**Question:** How does DiCE's optimization objective extend the original single-counterfactual formulation proposed by Wachter et al.?

**Evidence** (dice.pdf):

> Wachter et al. [39] propose the following formulation:
>
> $$c = \arg\min_{c} \; yloss(f(c), y) + \lambda|X - c|, \tag{1}$$

**Evidence** (dice.pdf):

> $$\mathcal{C}(x) = \underset{c_1 \ldots c_k}{\operatorname{arg}\min} \frac{1}{k}\sum_{i=1}^{k} loss(f(c_i), y) + \frac{\lambda_1}{k}\sum_{i=1}^{k} dist(c_i, x) $$
> $$- \lambda_2 \, \texttt{dpp\_diversity}(c_1, \ldots, c_k). \tag{4}$$

**Where:** dice.pdf, p. 2, section `2 BACKGROUND AND RELATED WORK > 2.3 Explanation through Examples`; dice.pdf, p. 3, section `3 COUNTERFACTUAL GENERATION ENGINE > 3.2 Optimization`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 24. `multi-009`

**Type:** multi_section

**Question:** In the sanity checks paper, what specific tasks are listed in the Introduction as being affected by saliency methods that fail the proposed tests, and what does the Discussion section say such explanations might still depend on?

**Evidence** (sanity_checks.pdf):

> methods that fail the proposed tests are inadequate for tasks that are sensitive to either data or model, such as, finding outliers in the data, explaining the relationship between inputs and outputs that the model learned, and debugging the model.

**Evidence** (sanity_checks.pdf):

> Explanations that do not depend on model parameters or training data might still depend on the model architecture and thus provide some useful information about the prior incorporated in the model architecture.

**Where:** sanity_checks.pdf, p. 1, section `Sanity Checks for Saliency Maps > Abstract`; sanity_checks.pdf, p. 8, section `5 Discussion > 5.1 The role of model architecture as a prior`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 25. `cross-003`

**Type:** cross_document

**Question:** How do GEEX and Integrated Gradients differ in their model access requirements for computing explanations?

**Evidence** (gefa.pdf):

> GEEX circumvents the necessity for the full access assumption and, in principle, is applicable to arbitrary models.

**Evidence** (integrated_gradients.pdf):

> Our method requires no modification to the original network and is extremely simple to implement; it just needs a few calls to the standard gradient operator.

**Where:** gefa.pdf, p. 2, section `1 Introduction`; integrated_gradients.pdf, p. 1, section `Axiomatic Attribution for Deep Networks > Abstract`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 26. `cross-006`

**Type:** cross_document

**Question:** How does SimXAI define faithfulness in its evaluation suite, and what does Theorem 1 in the SHAP paper establish about the class of additive feature attribution methods?

**Evidence** (simxai.pdf):

> we define faithfulness as the extent to which the agent preserves the information contained in the XAI outputs without introducing unsupported claims

**Evidence** (shap.pdf):

> Theorem 1 shows that there is only one possible additive feature attribution method

**Where:** simxai.pdf, p. 5, section `5 Results > 4.2 Faithfulness`; shap.pdf, p. 4, section `3 Simple Properties Uniquely Determine Additive Feature Attributions`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 27. `cross-005`

**Type:** cross_document

**Question:** How do the user studies in SimXAI and LIME differ in terms of participant recruitment and the specific tasks participants were asked to perform?

**Evidence** (simxai.pdf):

> We recruited 30 lay participants via Prolific

**Evidence** (lime.pdf):

> We recruit human subjects on Amazon Mechanical Turk – by no means machine learning experts, but instead people with basic knowledge about religion

**Where:** simxai.pdf, p. 7, section `6 GUS-based system comparison > 6.2 User study > 6.2.1 Setup`; lime.pdf, p. 7, section `6. EVALUATION WITH HUMAN SUBJECTS > 6.2 Can users select the best classifier?`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 28. `cross-004`

**Type:** cross_document

**Question:** How do the two papers differ in their assessment of whether visual explanations can be trusted to reflect the underlying model's behavior?

**Evidence** (sanity_checks.pdf):

> reliance, solely, on visual assessment can be misleading

**Evidence** (gradcam.pdf):

> This shows that Grad-CAM is more faithful to the original model compared to prior methods.

**Where:** sanity_checks.pdf, p. 1, section `Sanity Checks for Saliency Maps > Abstract`; gradcam.pdf, p. 8, section `5 Evaluating Visualizations > 5.3 Faithfulness vs. Interpretability`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 29. `cross-008`

**Type:** cross_document

**Question:** SIMXAI cites SHAP as an example of which category of XAI method, and what does the SHAP paper identify as the core contribution of the SHAP framework?

**Evidence** (simxai.pdf):

> feature-attribution methods like SHAP (Lundberg and Lee, 2017)

**Evidence** (shap.pdf):

> we present a unified framework for interpreting predictions, SHAP (SHaPley Additive exPlanations). SHAP assigns each feature an importance value for a particular prediction.

**Where:** simxai.pdf, p. 1, section `1 Introduction`; shap.pdf, p. 1, section `A Unified Approach to Interpreting Model Predictions > Abstract`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 30. `cross-009`

**Type:** cross_document

**Question:** The Grad-CAM paper introduces both Grad-CAM and Guided Grad-CAM as its main contributions. According to the sanity checks paper, which of these two methods pass the proposed randomization tests and which fail?

**Evidence** (sanity_checks.pdf):

> Of the methods tested, Gradients & GradCAM pass the sanity checks, while Guided BackProp & Guided GradCAM are invariant to higher layer parameters; hence, fail.

**Evidence** (gradcam.pdf):

> We combine Grad-CAM with existing fine-grained visualizations to create a high-resolution class-discriminative visualization, Guided Grad-CAM

**Where:** sanity_checks.pdf, p. 3, section `1 Introduction > Our contributions`; gradcam.pdf, p. 1, section `Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization > Abstract`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 31. `cross-013`

**Type:** cross_document

**Question:** What does the Montavon tutorial define as an "explanation," and what form does the explanation model take in the SHAP framework's additive feature attribution methods?

**Evidence** (montavon_review.pdf):

> An explanation is the collection of features of the interpretable domain, that have contributed for a given example to produce a decision (e.g. classification or regression).

**Evidence** (shap.pdf):

> Additive feature attribution methods have an explanation model that is a linear function of binary variables:

**Where:** montavon_review.pdf, p. 2, section `2. Preliminaries`; shap.pdf, p. 2, section `2 Additive Feature Attribution Methods`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 32. `cross-011`

**Type:** cross_document

**Question:** What are the two different criticisms that Grad-CAM and Integrated Gradients each make about Deconvolution and Guided Backpropagation?

**Evidence** (gradcam.pdf):

> Despite producing fine-grained visualizations, these methods are not class-discriminative. Visualizations with respect to different classes are nearly identical (see Figures 1(b) and 1(h)).

**Evidence** (integrated_gradients.pdf):

> Unfortunately, Deconvolution networks (DeConvNets), and Guided back-propagation violate Sensitivity(a). This is because these methods back-propagate through a ReLU node only if the ReLU is turned on at the input.

**Where:** gradcam.pdf, p. 3, section `2 Related Work`; integrated_gradients.pdf, p. 2, section `2. Two Fundamental Axioms > 2.1. Axiom: Sensitivity(a)`

- [ ] correct  [ ] wrong  [ ] ambiguous

### 33. `unans-012`

**Type:** unanswerable

**Question:** What is the runtime of GEEEX on the Caltech-101 dataset when using an NVIDIA A100 GPU?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 34. `unans-007`

**Type:** unanswerable

**Question:** What is the agreement rate between SHAP values and human explanations when applied to a CatBoost model on the Caltech-UCSD Birds dataset?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 35. `unans-003`

**Type:** unanswerable

**Question:** How does SIMXAI's explanation quality compare to XGBoost's feature importance rankings?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 36. `unans-004`

**Type:** unanswerable

**Question:** How long does LIME take to explain a single prediction from a CatBoost model trained on the Cityscapes dataset?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 37. `unans-005`

**Type:** unanswerable

**Question:** What is the F1 score of GEEEX on the Bank Marketing dataset compared to XGBoost?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 38. `unans-008`

**Type:** unanswerable

**Question:** What is the computational complexity of Deep SHAP when applied to a LightGBM gradient boosting model on the Covertype dataset?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 39. `unans-006`

**Type:** unanswerable

**Question:** What is the F1 score of LIME for trustworthiness when applied to LightGBM models on the Spambase dataset?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous

### 40. `unans-010`

**Type:** unanswerable

**Question:** What is the sparsity score achieved by DiCE on the Bank Marketing dataset when k equals 10?

**Evidence:** none (unanswerable: check the document does not answer it)

**Where:** no gold (unanswerable)

- [ ] correct  [ ] wrong  [ ] ambiguous
