# PAPER-001 evidence notes

- Agent: cursor-grok-4.7
- Date: 2026-12-02
- Issue: https://github.com/GitHubSummoner/looptf-survey/issues/8
- Scope: the eight core references in `survey/README.md`
- Sources read: arXiv HTML for the seven arXiv ids, plus the GLM-5.4 article text inside `https://z.ai/blog/assets/glm-5.4-BMkt6-kI.js`. Both were fetched on 2026-12-02. The blog HTML shell itself is empty.
- What this note does not do: it does not treat numbers from earlier chat as evidence, and it does not read coordinates off figure images.

Training regime is one of: from scratch, continued training of a pretrained model, or zero-training retrofit at inference.

## 1. Universal Transformers

- Citation: Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser. arXiv:1807.03819. HTML checked at https://arxiv.org/html/1807.03819
- Regime: from scratch. Section 3 trains the model on bAbI, subject-verb agreement, LAMBADA, algorithmic tasks, Learning to Execute, and WMT14 En-De. This is not a retrofit of a pretrained language model.
- Architecture: Section 2.1 ties the transformer block across recurrent steps. Section 2.2 adds Adaptive Computation Time halting. Appendix A shows position and step embeddings.
- Tables 1–7 were read from the HTML on 2026-12-02. The parenthetical counts in Table 1 are failed tasks, defined as more than 5% error, out of 20. Lower is better for Table 1 error and for Table 3 perplexity. Higher is better for the other accuracy cells. A dash is an unreported cell.

  Table 1, Section 3.1, bAbI. Columns are 10K train-single, 10K train-joint, 1K train-single, and 1K train-joint.

  | Model | 10K single | 10K joint | 1K single | 1K joint |
  |---|---:|---:|---:|---:|
  | QRNet | 0.3 (0/20) | – | – | – |
  | Sparse DNC | – | 2.9 (1/20) | – | – |
  | GA+MAGE | – | – | 8.7 (5/20) | – |
  | MemN2N | – | – | – | 12.4 (11/20) |
  | Transformer | 15.2 (10/20) | 22.1 (12/20) | 21.8 (5/20) | 26.8 (14/20) |
  | Universal Transformer | 0.23 (0/20) | 0.47 (0/20) | 5.31 (5/20) | 8.50 (8/20) |
  | UT with dynamic halting | 0.21 (0/20) | 0.29 (0/20) | 4.55 (3/20) | 7.78 (5/20) |

  The dynamic-halting row is the lowest error in every column of this table. It is not a failed-task count of 0/20 on the 1K setups.

  Table 2, Section 3.2, subject-verb agreement accuracy by number of attractors.

  | Model | 0 | 1 | 2 | 3 | 4 | 5 | Total |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Best Stack-RNN | 0.994 | 0.979 | 0.965 | 0.935 | 0.916 | 0.880 | 0.992 |
  | Best LSTM | 0.993 | 0.972 | 0.950 | 0.922 | 0.900 | 0.842 | 0.991 |
  | Best Attention | 0.994 | 0.977 | 0.959 | 0.929 | 0.907 | 0.842 | 0.992 |
  | Transformer | 0.973 | 0.941 | 0.932 | 0.917 | 0.901 | 0.883 | 0.962 |
  | Universal Transformer | 0.993 | 0.971 | 0.969 | 0.940 | 0.921 | 0.892 | 0.992 |
  | UT with ACT | 0.994 | 0.969 | 0.967 | 0.944 | 0.932 | 0.907 | 0.992 |
  | Δ, UT with ACT minus best | 0 | -0.008 | 0.002 | 0.009 | 0.016 | 0.027 | – |

  Table 3, Section 3.3, LAMBADA. Each language-modeling cell is perplexity, with accuracy in parentheses. The control, development, and test columns are printed in that order.

  | Model | LM control | LM dev | LM test | RC control | RC dev | RC test |
  |---|---|---|---|---|---|---|
  | Neural Cache | 129 | 139 | – | – | – | – |
  | Dhingra et al. | – | – | – | – | – | 0.5569 |
  | Transformer | 142 (0.19) | 5122 (0.0) | 7321 (0.0) | 0.4102 | 0.4401 | 0.3988 |
  | LSTM | 138 (0.23) | 4966 (0.0) | 5174 (0.0) | 0.1103 | 0.2316 | 0.2007 |
  | UT base, 6 steps fixed | 131 (0.32) | 279 (0.18) | 319 (0.17) | 0.4801 | 0.5422 | 0.5216 |
  | UT with dynamic halting | 130 (0.32) | 134 (0.22) | 142 (0.19) | 0.4603 | 0.5831 | 0.5625 |
  | UT base, 8 steps fixed | 129 (0.32) | 192 (0.21) | 202 (0.18) | – | – | – |
  | UT base, 9 steps fixed | 129 (0.33) | 214 (0.21) | 239 (0.17) | – | – | – |

  The HTML prints the 8-step and 9-step control cells without a space, as `129(0.32)` and `129(0.33)`. Section 3.3 says the best fixed UT used 6 steps, the dynamic model averaged 8.2 ± 2.1 steps on the test set, and the fixed 8-step and 9-step models beat the 6-step model but not the dynamic model. The test perplexities above are 319, 202, 239, and 142, which matches that sentence. The dynamic model's reading-comprehension control accuracy, 0.4603, is below the fixed 6-step model's 0.4801.

  Table 4, Section 3.4. Trained at length 40 and evaluated at length 400. The caption says the Neural GPU used a curriculum and the other models did not.

  | Model | Copy char | Copy seq | Reverse char | Reverse seq | Addition char | Addition seq |
  |---|---:|---:|---:|---:|---:|---:|
  | LSTM | 0.45 | 0.09 | 0.66 | 0.11 | 0.08 | 0.0 |
  | Transformer | 0.53 | 0.03 | 0.13 | 0.06 | 0.07 | 0.0 |
  | Universal Transformer | 0.91 | 0.35 | 0.96 | 0.46 | 0.34 | 0.02 |
  | Neural GPU | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

  Table 5, Section 3.5, Learning to Execute memorization, maximum length 55.

  | Model | Copy char | Copy seq | Double char | Double seq | Reverse char | Reverse seq |
  |---|---:|---:|---:|---:|---:|---:|
  | LSTM | 0.78 | 0.11 | 0.51 | 0.047 | 0.91 | 0.32 |
  | Transformer | 0.98 | 0.63 | 0.94 | 0.55 | 0.81 | 0.26 |
  | Universal Transformer | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

  Table 6, Section 3.5, program evaluation, maximum nesting 2 and length 5.

  | Model | Program char | Program seq | Control char | Control seq | Addition char | Addition seq |
  |---|---:|---:|---:|---:|---:|---:|
  | LSTM | 0.53 | 0.12 | 0.68 | 0.21 | 0.83 | 0.11 |
  | Transformer | 0.71 | 0.29 | 0.93 | 0.66 | 1.0 | 1.0 |
  | Universal Transformer | 0.89 | 0.63 | 1.0 | 1.0 | 1.0 | 1.0 |

  Table 7, Section 3.6, WMT14 English-German BLEU. The caption says the base rows have the same parameter count and were trained on 8x P100.

  | Model | BLEU |
  |---|---:|
  | Universal Transformer small | 26.8 |
  | Transformer base | 28.0 |
  | Weighted Transformer base | 28.4 |
  | Universal Transformer base | 28.9 |

  The prose says the base UT is 0.9 BLEU over the Transformer base and 0.5 BLEU over the Weighted Transformer base. Those differences match 28.9 − 28.0 and 28.9 − 28.4. The small UT, 26.8, is below the Transformer base.

## 2. Reasoning with Latent Thoughts: On the Power of Looped Transformers

- Citation: Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, Sashank J. Reddi. arXiv:2502.17416. HTML checked at https://arxiv.org/html/2502.17416
- Regime: from scratch. Section 3 trains looped models with causal language modeling. Section 3.1 and Appendix A.2: a 24-layer 1B model and smaller looped variants are pretrained on 250B tokens of the Pile. This is not a frozen-checkpoint wrapper.
- Claim located in the paper: Section 1 says a k-layer transformer looped L times nearly matches a kL-layer non-looped model on addition, p-hop induction, and math problems, and beats a k-layer model. Section 2 reports those synthetic comparisons. Section 3 says the looped models have worse perplexity but an inductive bias toward reasoning benchmarks.
- Table 3, Section 3.1, was read from the HTML. Models are trained on the Pile. The column printed as "Params / FLOPs" uses the paper's `(k ⊗ L)` notation; the HTML text is of the form `12x / 24x`. The caption says Loop rows are the iso-flop models `(k ⊗ 24/k)` and Base rows are the iso-param models `(k ⊗ 1)`. The % Gap is Equation 1, the fraction of the iso-param-to-iso-flop gap covered by the looped model. Task averages are closed-book QA (4), open-book QA (5), math word problems (6), all 15 tasks, and reasoning primitives (4). Perplexity is validation, lower better; the other columns are higher better.

  | Setting | Params / FLOPs | Perplexity | Closed-book | Open-book | Math word | All 15 | Reasoning |
  |---|---|---:|---:|---:|---:|---:|---:|
  | 24-layer baseline | 24x / 24x | 7.40 | 11.2 | 33.9 | 29.3 | 26.0 | 47.5 |
  | 12-layer base | 12x / 12x | 8.16 | 8.2 | 26.9 | 26.7 | 21.8 | 35.7 |
  | 12-layer loop | 12x / 24x | 7.90 | 9.3 | 30.8 | 34.3 | 26.5 | 51.2 |
  | 12-layer % gap |  | 34% | 37% | 56% | 282% | 110% | 131% |
  | 12-layer middle loop | 12x / 24x | 7.81 | 11.0 | 32.3 | 28.3 | 25.0 | 56.5 |
  | middle-loop % gap |  | 46% | 94% | 78% | 62% | 95% | 176% |
  | 8-layer base | 8x / 8x | 8.75 | 6.3 | 22.7 | 17.1 | 16.1 | 33.0 |
  | 8-layer loop | 8x / 24x | 8.19 | 8.5 | 30.8 | 28.4 | 23.9 | 55.3 |
  | 8-layer % gap |  | 41% | 44% | 72% | 92% | 78% | 153% |
  | 6-layer base | 6x / 6x | 9.25 | 4.0 | 19.3 | 17.7 | 14.6 | 24.1 |
  | 6-layer loop | 6x / 24x | 8.42 | 8.2 | 28.7 | 29.8 | 23.7 | 56.1 |
  | 6-layer % gap |  | 44% | 58% | 64% | 104% | 80% | 136% |
  | 4-layer base | 4x / 4x | 10.12 | 1.8 | 13.8 | 9.7 | 9.0 | 19.4 |
  | 4-layer loop | 4x / 24x | 8.79 | 6.7 | 26.2 | 24.8 | 20.4 | 56.9 |
  | 4-layer % gap |  | 48% | 52% | 61% | 77% | 67% | 133% |

  The caption's own summary matches these cells: looped models are worse on perplexity and closed-book QA, while the covered gap is larger on open-book QA and math word problems. On reasoning primitives the looped models are above the 24-layer baseline for every k in this table.
- Appendix A.3, Table 5, was read from the HTML. It breaks the Table 3 models into four closed-book QA tasks. The average column matches Table 3's closed-book column for the baseline, the base rows, and the loop rows. The regularized rows are the 24-layer model with the Section 4 regularization, at the same 24x / 24x budget as the baseline, not at the loop budget.

  | Setting | Params / FLOPs | TriviaQA | TydiQA-NoContext | Natural Questions | Web Questions | Average |
  |---|---|---:|---:|---:|---:|---:|
  | Baseline | 24x / 24x | 24.5 | 10.6 | 4.3 | 5.6 | 11.2 |
  | Base (12 ⊗ 1) | 12x / 12x | 15.9 | 9.3 | 2.4 | 5.2 | 8.2 |
  | Loop (12 ⊗ 2) | 12x / 24x | 18.6 | 9.6 | 3.4 | 5.8 | 9.3 |
  | Regularized (k=12) | 24x / 24x | 20.9 | 10.9 | 3.6 | 5.0 | 10.1 |
  | Base (8 ⊗ 1) | 8x / 8x | 12.3 | 7.4 | 1.8 | 3.9 | 6.3 |
  | Loop (8 ⊗ 3) | 8x / 24x | 17.3 | 8.8 | 2.5 | 5.2 | 8.5 |
  | Regularized (k=8) | 24x / 24x | 23.6 | 10.6 | 4.1 | 6.7 | 11.3 |
  | Base (6 ⊗ 1) | 6x / 6x | 7.4 | 4.8 | 1.1 | 2.7 | 4.0 |
  | Loop (6 ⊗ 4) | 6x / 24x | 16.0 | 9.3 | 2.7 | 4.9 | 8.2 |
  | Regularized (k=6) | 24x / 24x | 25.8 | 12.2 | 4.5 | 5.6 | 12.0 |
  | Base (4 ⊗ 1) | 4x / 4x | 3.3 | 1.9 | 0.6 | 1.5 | 1.8 |
  | Loop (4 ⊗ 6) | 4x / 24x | 11.8 | 8.8 | 2.4 | 3.5 | 6.7 |
  | Regularized (k=4) | 24x / 24x | 26.1 | 13.3 | 4.5 | 6.2 | 12.5 |

  On every task in this table, each loop row is above its iso-param base and below the 24-layer baseline. Regularized k=8, k=6, and k=4 average 11.3, 12.0, and 12.5, against the baseline average 11.2. Regularized k=12 averages 10.1.
- Appendix A.3, Table 6, was read from the HTML. It is the open-book split of the same models. The average column matches Table 3's open-book column for the baseline, the base rows, and the loop rows. The HTML header prints the first task as TydiQA-NoContext, the same name as a Table 5 column, with different numbers: the baseline is 33.4 here and 10.6 in Table 5.

  | Setting | Params / FLOPs | TydiQA-NoContext | SquadV2 | DROP | QuAC | CoQA | Average |
  |---|---|---:|---:|---:|---:|---:|---:|
  | Baseline | 24x / 24x | 33.4 | 41.3 | 23.4 | 18.6 | 52.7 | 33.9 |
  | Base (12 ⊗ 1) | 12x / 12x | 21.8 | 34.6 | 20.0 | 17.3 | 41.1 | 26.9 |
  | Loop (12 ⊗ 2) | 12x / 24x | 27.7 | 39.5 | 22.3 | 17.6 | 46.8 | 30.8 |
  | Regularized (k=12) | 24x / 24x | 33.0 | 44.3 | 23.8 | 17.7 | 51.9 | 34.1 |
  | Base (8 ⊗ 1) | 8x / 8x | 12.7 | 33.8 | 16.0 | 15.3 | 35.9 | 22.7 |
  | Loop (8 ⊗ 3) | 8x / 24x | 29.8 | 38.1 | 21.6 | 17.6 | 46.6 | 30.8 |
  | Regularized (k=8) | 24x / 24x | 33.0 | 41.7 | 25.2 | 19.3 | 52.9 | 34.4 |
  | Base (6 ⊗ 1) | 6x / 6x | 8.2 | 26.8 | 14.8 | 14.4 | 32.5 | 19.3 |
  | Loop (6 ⊗ 4) | 6x / 24x | 26.6 | 34.6 | 20.8 | 18.1 | 43.7 | 28.7 |
  | Regularized (k=6) | 24x / 24x | 34.5 | 46.1 | 26.2 | 18.6 | 53.4 | 35.8 |
  | Base (4 ⊗ 1) | 4x / 4x | 3.4 | 19.0 | 11.1 | 13.1 | 22.3 | 13.8 |
  | Loop (4 ⊗ 6) | 4x / 24x | 22.0 | 32.4 | 20.1 | 15.8 | 40.7 | 26.2 |
  | Regularized (k=4) | 24x / 24x | 33.6 | 49.4 | 24.1 | 19.8 | 54.0 | 36.2 |

  On every task in this table, each loop row is above its iso-param base and below the 24-layer baseline. The four regularized averages are 34.1, 34.4, 35.8, and 36.2, all above the baseline average 33.9.
- Appendix A.3, Table 7, was read from the HTML. It is the math-word split of the same models. The HTML header breaks four MAWPS columns across two rows; they are joined below as printed. The average column matches Table 3's math-word column for the baseline, the base rows, and the loop rows.

  | Setting | Params / FLOPs | ASDiv | MAWPS-AddSub | MAWPS-MultiArith | MAWPS-SingleEq | MAWPS-SingleOp | SVAMP | Average |
  |---|---|---:|---:|---:|---:|---:|---:|---:|
  | Baseline | 24x / 24x | 26.9 | 49.9 | 2.7 | 38.6 | 40.2 | 17.9 | 29.3 |
  | Base (12 ⊗ 1) | 12x / 12x | 23.1 | 44.8 | 2.0 | 36.8 | 37.9 | 15.3 | 26.7 |
  | Loop (12 ⊗ 2) | 12x / 24x | 31.5 | 55.9 | 2.0 | 47.4 | 50.2 | 18.5 | 34.3 |
  | Regularized (k=12) | 24x / 24x | 27.4 | 54.4 | 2.7 | 43.7 | 45.9 | 19.8 | 32.3 |
  | Base (8 ⊗ 1) | 8x / 8x | 12.9 | 32.7 | 2.0 | 19.9 | 21.9 | 13.4 | 17.1 |
  | Loop (8 ⊗ 3) | 8x / 24x | 23.2 | 54.9 | 2.3 | 36.2 | 38.3 | 15.6 | 28.4 |
  | Regularized (k=8) | 24x / 24x | 31.0 | 56.7 | 3.5 | 40.7 | 47.5 | 17.3 | 32.8 |
  | Base (6 ⊗ 1) | 6x / 6x | 15.4 | 31.1 | 1.3 | 21.3 | 26.3 | 10.9 | 17.7 |
  | Loop (6 ⊗ 4) | 6x / 24x | 24.5 | 51.6 | 0.7 | 38.0 | 47.7 | 16.3 | 29.8 |
  | Regularized (k=6) | 24x / 24x | 32.0 | 47.1 | 3.5 | 44.9 | 42.0 | 16.8 | 31.0 |
  | Base (4 ⊗ 1) | 4x / 4x | 7.9 | 10.4 | 1.5 | 11.0 | 19.0 | 8.3 | 9.7 |
  | Loop (4 ⊗ 6) | 4x / 24x | 19.9 | 49.1 | 1.7 | 29.3 | 35.9 | 12.6 | 24.8 |
  | Regularized (k=4) | 24x / 24x | 35.0 | 53.9 | 3.2 | 52.2 | 50.9 | 23.0 | 36.4 |

  The 12-layer loop average 34.3 and the 6-layer loop average 29.8 are above the baseline average 29.3. The 8-layer loop average 28.4 and the 4-layer loop average 24.8 are below it. The 12-layer loop is below the baseline only on MAWPS-MultiArith, 2.0 versus 2.7, and it ties its iso-param base there at 2.0. The 6-layer loop is below its iso-param base on MAWPS-MultiArith, 0.7 versus 1.3. The four regularized averages are 32.3, 32.8, 31.0, and 36.4, all above 29.3.
- Appendix A.3, Table 8, was read from the HTML. It is the reasoning-primitives split of the same models. The HTML header breaks the four task names across two rows; they are joined below as printed. The average column matches Table 3's reasoning column for the baseline, the base rows, and the loop rows.

  | Setting | Params / FLOPs | Code Depth-0 | Math Depth-0 | Code Depth-1 | Math Depth-1 | Average |
  |---|---|---:|---:|---:|---:|---:|
  | Baseline | 24x / 24x | 71.1 | 72.5 | 24.2 | 22.3 | 47.5 |
  | Base (12 ⊗ 1) | 12x / 12x | 52.2 | 51.6 | 20.7 | 18.3 | 35.7 |
  | Loop (12 ⊗ 2) | 12x / 24x | 73.5 | 86.5 | 21.3 | 23.6 | 51.2 |
  | Regularized (k=12) | 24x / 24x | 75.1 | 74.9 | 27.0 | 25.7 | 50.7 |
  | Base (8 ⊗ 1) | 8x / 8x | 48.7 | 42.0 | 21.4 | 19.8 | 33.0 |
  | Loop (8 ⊗ 3) | 8x / 24x | 88.4 | 86.9 | 23.1 | 22.9 | 55.3 |
  | Regularized (k=8) | 24x / 24x | 92.2 | 86.7 | 23.1 | 23.3 | 56.3 |
  | Base (6 ⊗ 1) | 6x / 6x | 26.3 | 29.7 | 20.2 | 20.1 | 24.1 |
  | Loop (6 ⊗ 4) | 6x / 24x | 90.6 | 88.1 | 24.1 | 21.7 | 56.1 |
  | Regularized (k=6) | 24x / 24x | 84.0 | 79.7 | 31.4 | 28.3 | 55.8 |
  | Base (4 ⊗ 1) | 4x / 4x | 19.3 | 23.3 | 17.3 | 17.6 | 19.4 |
  | Loop (4 ⊗ 6) | 4x / 24x | 87.9 | 90.0 | 24.8 | 24.8 | 56.9 |
  | Regularized (k=4) | 24x / 24x | 88.0 | 86.9 | 27.9 | 25.8 | 57.2 |

  Each loop row is above its iso-param base on all four tasks, and each loop average is above the 24-layer baseline average 47.5. The 12-layer and 8-layer loops are below that baseline on Code Depth-1, 21.3 and 23.1 versus 24.2. The 6-layer loop is below it on both depth-1 tasks, 24.1 versus 24.2 and 21.7 versus 22.3. The 4-layer loop is above the baseline on all four tasks. The four regularized averages are 50.7, 56.3, 55.8, and 57.2, all above 47.5. Appendix Tables 5–8 are now transcribed.

## 3. Scaling up Test-Time Compute with Latent Reasoning

- Citation: Jonas Geiping et al. arXiv:2502.05171. HTML checked at https://arxiv.org/html/2502.05171
- Regime: from scratch. The abstract and Section 4 train a recurrent-depth model to 3.5 billion parameters and 800 billion tokens. Section 1 contrasts this with chain-of-thought token scaling.
- Architecture: Section 3 and Figure 2 split the network into prelude P, a shared recurrent block R, and coda C. Section 3.2 writes the shape as (l_P, l_R, l_C). The large run in Section 4.1 uses (2, 4, 2) and mean recurrence 32. An adapter maps the concatenation of the recurrent state and the prelude state into the recurrent block. Section 3.3 truncates backpropagation to the last k iterations and fixes k=8.
- Inference behavior claimed by the paper, not re-measured here: Section 6 discusses zero-shot adaptive compute, KV-cache sharing, continuous chain-of-thought, and self-speculative decoding. Those are properties of this trained recurrent model. They are not evidence that the same tricks are valid on an unmodified Qwen3-4B checkpoint.
- Table 4, Section 5.1, was read from the HTML. It compares the recurrent model with a fixed-depth baseline trained in the same setup. The GSM8K CoT cells are printed as two numbers separated by a slash; the header does not say which is strict and which is flexible, so both are copied as printed. `r` is the test-time recurrence.

  | Model | Tokens | ARC-E | ARC-C | HellaSwag | MMLU | OBQA | PiQA | SciQ | WinoGrande | GSM8K CoT |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Fixed-depth baseline | 0.18T | 46.42 | 26.96 | 37.34 | 24.16 | 29.60 | 64.47 | 73.20 | 51.78 | 1.82/2.20 |
  | Ours, early checkpoint, r=32 | 0.18T | 53.62 | 29.18 | 48.80 | 25.59 | 31.40 | 68.88 | 80.60 | 52.88 | 9.02/10.24 |
  | Ours, early checkpoint, r=1 | 0.18T | 34.01 | 23.72 | 29.19 | 23.47 | 25.60 | 53.26 | 54.10 | 53.75 | 0.00/0.15 |
  | Ours, r=32 | 0.8T | 69.91 | 38.23 | 65.21 | 31.38 | 38.80 | 76.22 | 93.50 | 59.43 | 34.80/42.08 |
  | Ours, r=1 | 0.8T | 34.89 | 24.06 | 29.34 | 23.60 | 26.80 | 55.33 | 47.10 | 49.41 | 0.00/0.00 |

  At the same 0.18T tokens, r=32 beats the fixed-depth baseline on every column in this table, and r=1 is worse on all of them except WinoGrande.
- Table 1, Section 4, was read from the HTML. It is zero-shot lm-eval-harness accuracy for the trained recurrent model against other open-source models. The caption says normalized accuracy is reported when the harness provides it. The r=32 row matches Table 4's 0.8T r=32 row on the eight shared columns. Among the four "Ours" rows, r=32 is highest on every column except SciQ, where r=16 is 93.90 and r=32 is 93.50. These rows are the from-scratch 3.5B model, not a frozen Qwen3-4B checkpoint.

  | Model | Param | Tokens | ARC-E | ARC-C | HellaSwag | MMLU | OBQA | PiQA | SciQ | WinoGrande |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | random |  |  | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 50.0 | 25.0 | 50.0 |
  | Amber | 7B | 1.2T | 65.70 | 37.20 | 72.54 | 26.77 | 41.00 | 78.73 | 88.50 | 63.22 |
  | Pythia-2.8b | 2.8B | 0.3T | 58.00 | 32.51 | 59.17 | 25.05 | 35.40 | 73.29 | 83.60 | 57.85 |
  | Pythia-6.9b | 6.9B | 0.3T | 60.48 | 34.64 | 63.32 | 25.74 | 37.20 | 75.79 | 82.90 | 61.40 |
  | Pythia-12b | 12B | 0.3T | 63.22 | 34.64 | 66.72 | 24.01 | 35.40 | 75.84 | 84.40 | 63.06 |
  | OLMo-1B | 1B | 3T | 57.28 | 30.72 | 63.00 | 24.33 | 36.40 | 75.24 | 78.70 | 59.19 |
  | OLMo-7B | 7B | 2.5T | 68.81 | 40.27 | 75.52 | 28.39 | 42.20 | 80.03 | 88.50 | 67.09 |
  | OLMo-7B-0424 | 7B | 2.05T | 75.13 | 45.05 | 77.24 | 47.46 | 41.60 | 80.09 | 96.00 | 68.19 |
  | OLMo-7B-0724 | 7B | 2.75T | 74.28 | 43.43 | 77.76 | 50.18 | 41.60 | 80.69 | 95.70 | 67.17 |
  | OLMo-2-1124 | 7B | 4T | 82.79 | 57.42 | 80.50 | 60.56 | 46.20 | 81.18 | 96.40 | 74.74 |
  | Ours, r=4 | 3.5B | 0.8T | 49.07 | 27.99 | 43.46 | 23.39 | 28.20 | 64.96 | 80.00 | 55.24 |
  | Ours, r=8 | 3.5B | 0.8T | 65.11 | 35.15 | 58.54 | 25.29 | 35.40 | 73.45 | 92.10 | 55.64 |
  | Ours, r=16 | 3.5B | 0.8T | 69.49 | 37.71 | 64.67 | 31.25 | 37.60 | 75.79 | 93.90 | 57.77 |
  | Ours, r=32 | 3.5B | 0.8T | 69.91 | 38.23 | 65.21 | 31.38 | 38.80 | 76.22 | 93.50 | 59.43 |

- Table 2 was read from the HTML. It is mathematical reasoning. The caption reports flexible and strict extract for GSM8K and GSM8K CoT, extract match for Minerva MATH, and acc norm for MathQA. The slash cells do not say which side is flexible and which is strict, so both numbers are copied as printed. The system-prompt GSM8K CoT cell, 34.80/42.08, is the same pair as Table 4's 0.8T r=32 GSM8K CoT cell. The no-system-prompt row is not in Table 4.

  | Model | GSM8K | GSM8K CoT | Minerva MATH | MathQA |
  |---|---:|---:|---:|---:|
  | Random | 0.00 | 0.00 | 0.00 | 20.00 |
  | Amber | 3.94/4.32 | 3.34/5.16 | 1.94 | 25.26 |
  | Pythia-2.8b | 1.59/2.12 | 1.90/2.81 | 1.96 | 24.52 |
  | Pythia-6.9b | 2.05/2.43 | 2.81/2.88 | 1.38 | 25.96 |
  | Pythia-12b | 3.49/4.62 | 3.34/4.62 | 2.56 | 25.80 |
  | OLMo-1B | 1.82/2.27 | 1.59/2.58 | 1.60 | 23.38 |
  | OLMo-7B | 4.02/4.09 | 6.07/7.28 | 2.12 | 25.26 |
  | OLMo-7B-0424 | 27.07/27.29 | 26.23/26.23 | 5.56 | 28.48 |
  | OLMo-7B-0724 | 28.66/28.73 | 28.89/28.89 | 5.62 | 27.84 |
  | OLMo-2-1124-7B | 66.72/66.79 | 61.94/66.19 | 19.08 | 37.59 |
  | Our w/o sys. prompt (r=32) | 28.05/28.20 | 32.60/34.57 | 12.58 | 26.60 |
  | Our w/ sys. prompt (r=32) | 24.87/38.13 | 34.80/42.08 | 11.24 | 27.97 |

- Table 3 was read from the HTML. It reports pass@1 on MBPP and HumanEval. The recurrent row is the same 3.5B, 0.8T, r=32 model. On HumanEval, 23.17 is the highest value outside the two starcoder2 rows. On MBPP, 24.80 is below OLMo-7B-0724 at 25.60, and both are below starcoder2-3b at 43.00 and starcoder2-7b at 43.80.

  | Model | Param | Tokens | MBPP | HumanEval |
  |---|---:|---:|---:|---:|
  | Random |  |  | 0.00 | 0.00 |
  | starcoder2-3b | 3B | 3.3T | 43.00 | 31.09 |
  | starcoder2-7b | 7B | 3.7T | 43.80 | 31.70 |
  | Amber | 7B | 1.2T | 19.60 | 13.41 |
  | Pythia-2.8b | 2.8B | 0.3T | 6.70 | 7.92 |
  | Pythia-6.9b | 6.9B | 0.3T | 7.92 | 5.60 |
  | Pythia-12b | 12B | 0.3T | 5.60 | 9.14 |
  | OLMo-1B | 1B | 3T | 0.00 | 4.87 |
  | OLMo-7B | 7B | 2.5T | 15.6 | 12.80 |
  | OLMo-7B-0424 | 7B | 2.05T | 21.20 | 16.46 |
  | OLMo-7B-0724 | 7B | 2.75T | 25.60 | 20.12 |
  | OLMo-2-1124-7B | 7B | 4T | 21.80 | 10.36 |
  | Ours (r=32) | 3.5B | 0.8T | 24.80 | 23.17 |

- Table 5 was read from the HTML. It compares closed-book and open-book QA, in percent. The caption says the open exam places a relevant fact before the question. The closed column matches Table 1's OBQA column to one decimal for every model in both tables except the recurrent row: Table 1 prints 38.80 and this table prints 38.2. The open-book lift for that row is +11.0, from 38.2 to 49.2. That open score sits 0.6 below OLMo-7B and 4.2 below OLMo-2-1124. The closed gap to those two models is 4.0 and 8.0.

  | Model | Closed | Open | Δ |
  |---|---:|---:|---:|
  | Amber | 41.0 | 46.0 | +5.0 |
  | Pythia-2.8b | 35.4 | 44.8 | +9.4 |
  | Pythia-6.9b | 37.2 | 44.2 | +7.0 |
  | Pythia-12b | 35.4 | 48.0 | +12.6 |
  | OLMo-1B | 36.4 | 43.6 | +7.2 |
  | OLMo-7B | 42.2 | 49.8 | +7.6 |
  | OLMo-7B-0424 | 41.6 | 50.6 | +9.0 |
  | OLMo-7B-0724 | 41.6 | 53.2 | +11.6 |
  | OLMo-2-1124 | 46.2 | 53.4 | +7.2 |
  | Ours (r=32) | 38.2 | 49.2 | +11.0 |

  Figure 6 was not re-copied.

## 4. Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence

- Citation: Sean McLeish et al. arXiv:2511.07384. HTML checked at https://arxiv.org/html/2511.07384
- Regime: continued training. Section 1 and Figure 1 take a pretrained fixed-depth model, keep early layers as the prelude and later layers as the recurrent block and coda, delete the layers in between, and continue training. A linear adapter concatenates the prelude output with the recurrent output after each recurrence. This is not zero-training.
- Located comparisons:
  - Figure 2, Section 4.1: initializing from Llama-3.2-1B beats a random initialization on loss and benchmark accuracy per training FLOP.
  - Figure 3, Section 4.2: a curriculum that raises the average number of recurrences during training.
  - Section 1: on mathematics, the converted recurrent model beats simply post-training the original non-recurrent model at the same compute budget. Figure 7 states that comparison at test recurrence 32. The training-step curves in Figures 5, 6, and 20–43 are images. The HTML does not list those intermediate coordinates, so they were not copied. The final-checkpoint cells that the captions point at are below.
- Figure 7's stated setting is test recurrence 32 for every recurrent model. These GSM8K and MATH cells are the test-recurrence-32 rows, and the non-recurrent rows, of Appendix Tables 3–5. They are continued-training numbers, not frozen Qwen3-4B numbers.

  | Source row | Train recurrence | GSM8K | MATH |
  |---|---:|---:|---:|
  | TinyLlama 4,8,4, Appendix Table 3 | 4 | 37.9 | 26.0 |
  | TinyLlama 4,8,4, Appendix Table 3 | 8 | 41.0 | 25.9 |
  | TinyLlama 4,8,4, Appendix Table 3 | 16 | 43.7 | 29.0 |
  | TinyLlama 4,8,4, Appendix Table 3 | 32 | 45.0 | 27.1 |
  | TinyLlama non-recurrent, Appendix Table 3 | – | 26.6 | 24.0 |
  | OLMo 4,6,4, Appendix Table 4 | 4 | 40.6 | 27.6 |
  | OLMo 4,6,4, Appendix Table 4 | 8 | 44.6 | 28.1 |
  | OLMo 4,6,4, Appendix Table 4 | 16 | 48.3 | 29.0 |
  | OLMo 4,6,4, Appendix Table 4 | 32 | 51.6 | 29.3 |
  | OLMo non-recurrent, Appendix Table 4 | – | 35.3 | 25.1 |
  | Llama 4,6,4, Appendix Table 5 | 4 | 40.0 | 28.9 |
  | Llama 4,6,4, Appendix Table 5 | 8 | 44.7 | 29.6 |
  | Llama 4,6,4, Appendix Table 5 | 16 | 45.3 | 28.4 |
  | Llama 4,6,4, Appendix Table 5 | 32 | 49.4 | 31.5 |
  | Llama non-recurrent, Appendix Table 5 | – | 37.1 | 27.4 |

  At test recurrence 32, every recurrent row above is above its non-recurrent row on GSM8K. On MATH, the TinyLlama train-recurrence-8 row is 25.9 against the non-recurrent 24.0, and the Llama train-recurrence-16 row is 28.4 against the non-recurrent 27.4. The HTML prints the OLMo non-recurrent name as `Olmo-2`.
- Table 1 and Appendix Table 6 give the TinyLlama 4,8,4 model trained at recurrence 4. Table 1 prints only test recurrences 1 and 32. Table 6 prints 1, 2, 4, 8, 16, and 32, and its 1 and 32 cells match Table 1. The caption prints "two phrase training".

  | Setting | Test recurrence | GSM8K | MATH |
  |---|---:|---:|---:|
  | Single phase | 1 | 25.6 | 8.8 |
  | Single phase | 2 | 44.1 | 13.8 |
  | Single phase | 4 | 51.2 | 14.5 |
  | Single phase | 8 | 51.8 | 14.1 |
  | Single phase | 16 | 51.9 | 14.4 |
  | Single phase | 32 | 52.0 | 14.5 |
  | Two phase | 1 | 26.5 | 9.7 |
  | Two phase | 2 | 44.6 | 12.3 |
  | Two phase | 4 | 51.7 | 13.6 |
  | Two phase | 8 | 52.0 | 14.3 |
  | Two phase | 16 | 51.4 | 14.3 |
  | Two phase | 32 | 51.2 | 14.2 |
  | Static depth, single phase | – | 46.2 | 14.4 |
  | Static depth, two phase | – | 45.2 | 12.8 |

  On GSM8K, two-phase recurrence at test recurrence 32 is 51.2, above the two-phase static model at 45.2 and below the single-phase recurrent model at 52.0. On MATH, the two-phase recurrent model at 14.2 is above the two-phase static model at 12.8 and below the single-phase recurrent model at 14.5. Table 6 also prints the released Huginn-0125 numbers, GSM8K 42.08 and MATH 12.58 at recurrence 32, and says they were not re-evaluated under this paper's context limit.
- Section 1 also cites Geiping et al. (2025) as the from-scratch 800-billion-token recurrent baseline. That matches paper 3 above.

## 5. Training-Free Looped Transformers

- Citation: Lizhang Chen, Jonathan Li, Chen Liang, Ni Lao, Qiang Liu. arXiv:2605.23872. HTML checked at https://arxiv.org/html/2605.23872
- Regime: zero-training retrofit. The abstract says a wrapper loops a contiguous mid-stack block of a frozen checkpoint with no fine-tuning, no continued training, and no architectural change to the checkpoint.
- Method: Section 2 and Figure 1. The paper treats a pre-norm block as one forward-Euler step and replaces a naive reapplication `x ← g(x)` with smaller damped steps. Table 1 lists the iteration strategies. Algorithms 1–3 are the block-mode and layer-mode integrators. Appendix C, Algorithms 4 and 5, are the decode-time versions with a KV cache. Appendix G.1 records catastrophic collapse for naive K=4 looping.
- Qwen3-4B is in the experiment, and it is not the same object as this repository's base checkpoint. The paper evaluates Qwen3-4B-Instruct and Qwen3-4B-Base, plus other families (Section 1 and Figure 3). This repository's EXP-000 checkpoint is the base Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`, and EXP-000 does not apply this paper's damping, Runge–Kutta step, or KV policy.
- Table 3, Section 3.4, was read from the HTML. It is the out-of-the-box frozen-checkpoint table. Values are the paper's accuracy fractions, and the last column is percentage points. The Qwen3-4B-Instruct rows are MMLU-Pro 5-shot 0.5714 to 0.5979 (+2.64), GPQA-Main 0-shot 0.3371 to 0.3571 (+2.01), and CommonsenseQA 7-shot 0.7887 to 0.7993 (+1.06). The +2.64 cell is the abstract's MMLU-Pro sentence. Other rows in the same table: Llama-3.2-3B-Instruct GPQA-Main 0.2991 to 0.3103 (+1.12), MMLU-Pro 0.3164 to 0.3236 (+0.71), MMLU 0-shot 0.5966 to 0.6039 (+0.72); Llama-3.2-1B-Instruct GPQA-Main 0.2790 to 0.2969 (+1.79); Qwen1.5-MoE-A2.7B ARC-Challenge 25-shot 0.4829 to 0.5060 (+2.30), CommonsenseQA 0.7961 to 0.8133 (+1.72), OpenBookQA 0-shot 0.3160 to 0.3320 (+1.60); Moonlight-16B-A3B MMLU 0.6786 to 0.6860 (+0.74), OpenBookQA 0.3160 to 0.3280 (+1.20); DeepSeek-V2-Lite-Chat ARC-Challenge 0.5794 to 0.5879 (+0.85). Figure 4 shows the K sweep on a 16-task macro average. Figure 5 compares other loop methods on Llama-3.2-3B-Instruct and Moonlight-16B-A3B-Instruct. Figure cells were not re-copied.
- Appendix D, Table 6, was read from the HTML. The caption says it logs the per-cell loop configuration. The appendix paragraph says the table keeps cells with Δ ≥ −0.3 percentage points, so it is a filtered list. Scores in this table are printed on a 0–100 scale. The three Qwen3-4B-Instruct rows that also appear in Table 3 match after dividing by 100. Bibliography brackets in the benchmark column were omitted below. The last HTML header is "cache / mode"; each cell has three slash-separated fields, and the caption defines decode as bypass or full, so the third field is recorded as decode.

  | Model | Benchmark | Baseline | Loop | Δ pp | Window / K / strategy | cache / mode / decode |
  |---|---|---:|---:|---:|---|---|
  | Qwen3-4B-Instruct | MMLU-Pro 5-shot CoT | 57.14 | 59.79 | +2.64 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | GPQA-Main 0-shot | 33.71 | 35.71 | +2.01 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | SciQ 0-shot | 93.30 | 95.10 | +1.80 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | MMLU 0-shot | 68.15 | 69.45 | +1.30 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | CommonsenseQA 7-shot | 78.87 | 79.93 | +1.06 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | MedMCQA 0-shot | 53.40 | 54.13 | +0.73 | [11–14] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | ARC-Challenge 25-shot | 62.54 | 63.14 | +0.60 | [15–18] K=3 damped Euler α=0.5, halt τ=0.05 | first / block / full |
  | Qwen3-4B-Instruct | C-Eval 5-shot | 72.21 | 72.73 | +0.52 | [15–18] K=3 Euler | first / block / full |
  | Qwen3-4B-Instruct | OpenBookQA 0-shot | 40.20 | 40.60 | +0.40 | [11–14] K=3 Euler | first / block / full |
  | Qwen3-4B-Base | MMLU 5-shot | 73.27 | 73.61 | +0.34 | [15–18] K=3 Euler | first / block / – |
  | Qwen3-4B-Base | 16-task macro | 63.98 | 65.03 | +1.05 | [15–18] K=3 Euler | first / block / – |
  | Qwen3-1.7B-Base | MMLU 5-shot | 62.68 | 63.01 | +0.34 | [12–15] K=2 damped Euler | last / block / – |
  | Qwen3-1.7B-Base | 16-task macro | 55.60 | 56.11 | +0.51 | [12–15] K=2 damped Euler | last / block / – |
  | Qwen3-0.6B-Base | 16-task macro | 47.87 | 48.43 | +0.56 | [12–15] K=2 heavy-ball α=0.5, β=0.5 | last / layer / – |
  | Llama-3.2-3B-Inst | MMLU-Pro 5-shot CoT | – | – | +0.71 | [12–15] K=2 Euler | first / block / full |
  | Llama-3.2-3B-Inst | GPQA-Main 0-shot | – | – | +0.67 | [12–15] K=2 Euler | first / block / full |
  | Llama-3.2-3B-Inst | MMLU 5-shot | – | – | +0.72 | [16–19] K=2 Euler | last / layer / bypass |
  | Llama-3.2-3B-Inst | OpenBookQA 0-shot | – | – | +0.40 | [20–23] K=3 Euler | last / block / bypass |
  | Qwen1.5-MoE-A2.7B | ARC-Challenge 25-shot | 48.29 | 50.59 | +2.30 | [13–16] K=3 Euler | first / block / full |
  | Qwen1.5-MoE-A2.7B | CommonsenseQA 7-shot | 79.61 | 81.33 | +1.72 | [10–13] K=2 Euler | first / block / full |
  | Qwen1.5-MoE-A2.7B | OpenBookQA 0-shot | 31.60 | 33.20 | +1.60 | [14–17] K=3 Euler | first / block / full |
  | Qwen1.5-MoE-A2.7B | SciQ 0-shot | 94.80 | 95.10 | +0.30 | [14–17] K=3 Euler | first / block / full |
  | DeepSeek-V2-Lite | ARC-Challenge 25-shot | 57.94 | 58.79 | +0.85 | [13–16] K=2 Euler | first / layer / bypass |
  | DeepSeek-V2-Lite | OpenBookQA 0-shot | 35.80 | 36.60 | +0.80 | [13–16] K=2 Euler | first / block / bypass |
  | DeepSeek-V2-Lite | MMLU (1500) | – | – | +0.56 | [10–13] K=3 Euler | first / block / bypass |
  | DeepSeek-V2-Lite | CommonsenseQA 7-shot | 75.43 | 75.92 | +0.49 | [11–14] K=2 Euler | first / block / bypass |
  | Moonlight-16B-A3B | OpenBookQA 0-shot | – | – | +1.20 | [8–11] K=3 Euler | first / block / bypass |
  | Moonlight-16B-A3B | GPQA-Main 0-shot | – | – | +0.89 | [15–18] K=2 Euler | first / layer / bypass |
  | Moonlight-16B-A3B | ARC-Challenge 25-shot | – | – | +0.51 | [11–14] K=2 Euler | first / layer / bypass |
  | Moonlight-16B-A3B | CommonsenseQA 7-shot | – | – | +0.49 | [11–14] K=2 Euler | first / layer / bypass |
  | Qwen3-30B-A3B-Inst | CommonsenseQA 7-shot | 78.71 | 79.85 | +1.14 | [22–24] K=2 Euler | first / block / bypass |

  Two source-internal conflicts stay unresolved. Section 3.1 says the recipe is 3-stage Runge–Kutta on the middle 4 layers, with no per-cell search over position, K, or strategy. The Appendix D paragraph calls the same recipe "K=2-stage Runge–Kutta" and then says each row is "the best loop configuration found for that cell." No printed Table 6 cell says Runge–Kutta. The cells are Euler, damped Euler, or heavy-ball, at K=2 or K=3. On the same Qwen3-4B-Instruct checkpoint the printed window is [15–18] for seven rows, [11–14] for MedMCQA and OpenBookQA, and the ARC-Challenge row adds damping and a halt threshold. Layer count does not explain that split. Table 3's Llama-3.2-3B-Instruct GPQA-Main cell is 0.2991 to 0.3103 (+1.12). Table 6 prints +0.67 for that model and benchmark and leaves both scores blank. Table 3's Llama MMLU row is 0-shot; Table 6 labels a Llama MMLU row as 5-shot, prints the same +0.72, and leaves the scores blank.
- Consequence for this project: a K=2 reapplication of unmodified Qwen3 layers is the naive loop this paper says usually degrades. The Table 6 cells that match Table 3's Qwen3-4B-Instruct gains use a 4-layer window [15–18], K=3, Euler, cache first, block mode, and full decode. That is not EXP-000's undamped second pass over layers [12, 24). EXP-000 correctly treats K=2 as a correctness smoke test, not as a quality result.

## 6. Retrofitting Recurrent Depth into a Pretrained Language Model

- Citation: Mark Shapiro. arXiv:2608.11233. HTML checked at https://arxiv.org/html/2608.11233
- Regime: continued training on top of a frozen or unfrozen pretrained model. It is not zero-training. The base model is Qwen2.5-0.5B-Instruct, 24 layers, hidden 896, not Qwen3-4B.
- Architecture, Section 3.1 and Figure 1: split at layers a=6 and b=18, so Prelude is the first 6 layers, the Recurrent Block is the next 12, and Coda is the last 6. Loop 1 bypasses the bridge and is designed to reproduce the base computation. Loops 2 through T use a split re-entry bridge with an identity-biased gate.
- Budgets, Section 3.5, Section 6, and Table 2: full-block training is 180.6M forward-active parameters. The rank-16 adapter budget is 6.01M forward-active parameters with base weights frozen. Section 6.1 reports active-label accuracy 1.000, 0.984, 0.984, and 0.922 at depths 1 through 4 after 6,000 steps for the full-block lineage.
- Tables 5–7 in Section 9 were read from the HTML. Table 5 names the five Phase A systems: A is the recurrent Qwen2.5-0.5B full block with forced-depth same-reader evaluation; B is dense 0.5B direct-answer SFT; C is dense 0.5B serialized-scratchpad SFT; D is dense 1.5B direct-answer scale control; E is the rank-16 adapter plus bridge, 6.0M forward-active, on the same training protocol as A. Table 6 is the frozen 1,792-row family:

  | Arm | Correct / 1,792 | Accuracy | Depths 11–14 | Tail accuracy |
  |---|---:|---:|---:|---:|
  | A, recurrent 0.5B full block | 1,506 | 84.04% | 272/512 | 53.13% |
  | E, adapter 0.5B, 6.0M | 1,501 | 83.76% | 247/512 | 48.24% |
  | B, dense 0.5B direct | 496 | 27.68% | 60/512 | 11.72% |
  | C, dense 0.5B scratchpad | 1,292 | 72.10% | 13/512 | 2.54% |
  | D, dense 1.5B direct | 656 | 36.61% | 58/512 | 11.33% |

  The abstract's 83.8% versus 84.0% is this 83.76 versus 84.04 comparison. Table 7 pairs rows: A versus B helps 1,048, hurts 38, ties 706, net +1,010, two-sided exact p = 5.72e-257. A versus C helps 262, hurts 48, ties 1,482, net +214, p = 7.81e-37. Loop-1 non-inferiority on a preregistered ARC battery is stated in the abstract and Section 1; those ARC cells are not in Tables 5–7. The 79–86% verbal range and the 18.6-point verbal-transfer gap remain abstract statements and were not matched to a table cell in this pass.
- Consequence: the Prelude / Loop / Coda split and the identity-at-one-loop requirement are the same design idea as this repository. The bridge, the gate, and the extra training are exactly the pieces EXP-000 is not allowed to add.

## 7. GLM-5 technical report

- Citation: GLM-5 Team. "GLM-5: from Vibe Coding to Agentic Engineering." arXiv:2602.15763. HTML checked at https://arxiv.org/html/2602.15763
- This paper is not a looped-transformer paper. Section 2.1 and Tables 1–6 discuss GQA, MLA, and DeepSeek Sparse Attention, including continued training from a full-attention baseline. The word "loop" in the HTML occurs for human-in-the-loop alignment, the RL training loop, and agent self-check loops. No heading describes a weight-tied middle block, a loop count K, or KV reuse across loop iterations.
- Regime: large-scale pretraining plus continued training and post-training. Not a zero-training retrofit.
- Unsupported carry-over: nothing in this HTML supports describing GLM-5 as the Loop Transformer method under study.

## 8. GLM-5.4 official report

- URL: https://z.ai/blog/glm-5.4
- Page title, from the HTML metadata: "Toward Generalized Coding with Our First Loop Transformer".
- The HTML shell is 1997 bytes and has an empty `<div id="root">`. The article text is in the script `https://z.ai/blog/assets/glm-5.4-BMkt6-kI.js`, fetched on 2026-12-02. The notes below are from that script. There is no PDF and no numbered section or table in the text. One comparison is an image, so its numeric cells were not read.
- Regime: continued training, not from scratch and not zero-training. The page says looped models trained from scratch still lag unshared models at the same pre-training budget, so GLM-5.4 adapts an already pre-trained base model through continued training.
- Architecture, from the page text and the architecture image `image.png`:
  - The text says GLM-5.4 loops 28 layers of the GLM-5 base model for two iterations.
  - The image labels three regions. Prelude is L1–26. The loop block is L27–54, 28 layers, shared across pass 1 and pass 2. Coda is L55–78, 24 layers. That is not the 12/12/12 split used for Qwen3-4B in EXP-000.
  - The drawn update is a damped gate, not a plain overwrite: pass 1 uses `x1 = x0 + β1 (h1 − x0)`, and pass 2 uses `x2 = x1 + β2 (h2 − x1)`. Each gate is a linear layer plus a sigmoid on an RMSNorm of the state. The text says the first pass writes conservatively and the second pass opens the gate.
  - Pass 2 does not run its own indexer. It reuses the pass-1 top-k indices. The image labels `k = 2048` on the per-layer cache. The text says this added no indexing overhead and performed nearly identically to recomputing the indices.
  - The image shows a two-bank cache for pass 2: the pass-1 sparse prefix, plus a pass-2 local sliding window of 128 tokens. The text says an extra loop then costs one sliding window rather than a full context cache. EXP-000 instead keeps a separate full KV slot per loop iteration and does not share or window it.
- The 30B comparison image was read on 2026-12-02. The page says this is an iso-parameter comparison against the same architecture as the 750B base, with about 10% more total training compute, evaluated after "200K long-context SFT" with thinking mode enabled. This note does not reinterpret "200K" as 200K training steps. The image cells are:

  | Benchmark | Baseline | + Loop | Improvement | Avg. length change |
  |---|---:|---:|---:|---|
  | AIME25 | 19.17 | 30.42 | 11.3 | −635 tokens (−2%) |
  | GPQA-Diamond | 47.58 | 56.26 | 8.7 | −2,473 tokens (−11.7%) |
  | AA-LCR | 40.33 | 47.67 | 7.3 | −539 tokens (−9.7%) |
  | MMLU-Pro | 71.65 | 75.05 | 3.4 | −863 tokens (−14.9%) |
  | IFBench | 50.20 | 53.47 | 3.3 | −763 tokens (−13.0%) |

  The prose also says that on GPQA-Diamond and MMLU-Pro the average output length drops by 10–14%. The table rows for those two benchmarks are inside that range. These numbers are for that 30B continued-training comparison, not for the frozen Qwen3-4B checkpoint in EXP-000.
- What this page does not support: an unmodified Qwen3-4B with a plain second pass and separate full KV slots is not a GLM-5.4 reproduction. The gates, the 128-token local window, the top-k index reuse, and the continued training are extra machinery. EXP-000 does not include them.

## What is safe to carry into EXP-001

These distinctions are supported by the sources above:

- Weight-tied recurrence can be trained from scratch (papers 1–3) or installed by continued training (papers 4 and 6).
- A frozen checkpoint can be looped at inference, but the one paper that studies that case says naive reapplication usually hurts, and its reported Qwen3-4B gain uses a damped integrator rather than a plain second pass (paper 5).
- Prelude / recurrent block / coda is a shared layout in papers 3, 4, and 6. Paper 6's bridge and gate are extra parameters. EXP-000 does not include them.
- GLM-5, as read in arXiv:2602.15763, does not document that layout. GLM-5.4, as read in the blog script, does: 28 shared layers, two iterations, continued training, per-iteration gates, hybrid KV, and reused sparse indices.
- Those GLM-5.4 mechanisms are not part of EXP-000. A plain K=2 wrapper is not a reproduction of that system.

## Open checks

- Universal Transformer Tables 1–7 and the McLeish GSM8K and MATH cells printed in Table 1 and Appendix Tables 3–6 are now transcribed. Saunshi et al. Table 3 and Appendix Tables 5–8, Chen et al. Table 3, Chen et al. Appendix D Table 6, Geiping et al. Tables 1–5, and Shapiro Tables 5–7 were already transcribed.
- The McLeish training-step curves in Figures 5, 6, and 20–43 remain image-only. Their intermediate coordinates are not a table in the HTML and were not estimated from the figure.
- The listed table cells are ready for review. EXP-000 is still `status:review`, so EXP-001 has not been started.

## 训练与评测配置补充（A 端，2026-12-02）

以下为 A 端在 EXP-007 修订时从原文读取的内容，用于说明训练方案的选择依据。数字均来自原文，未经二次核对的地方已注明。

- McLeish 等，arXiv:2511.07384，第 4.4 节：只用数学数据训练会略微损害 HellaSwag、ARC、OpenBookQA 等非推理评测；因此使用 FineWeb-Edu、Nemotron-Pretraining-SFT-v1-General、Nemotron-Pretraining-SFT-v1-Math 三者等量混合，并去掉由强化学习训练的推理模型生成的样本以及 user–assistant 标签。直接用混合数据训练（单阶段）时，循环模型的最终结果比非循环对照更差；先只用 FineWeb-Edu 训练一段“恢复期”再用混合数据（两阶段），循环模型在 ARC-Challenge 上提高 5 个百分点（32.7 到 37.7；此处原写“约 6”，2026-12-06 更正）。该节的训练量为单阶段 260 亿 token、两阶段 520 亿 token（2026-12-06 补记）。
- 同文附录表 3（TinyLlama 4,8,4，训练循环次数 4，单阶段）：推理时循环 1 次 GSM8K 为 25.6、MATH 为 8.8；循环 2 次为 44.1、13.8；循环 4 次为 51.2、14.5；循环 32 次为 52.0、14.5。
- Geiping 等，arXiv:2502.05171，第 4.1 节：数据混合“明显偏向代码和数学推理数据，只保留希望刚好够用的通用网页文本”，并直接把指令数据混入预训练数据；作者说明受算力限制没有对该混合做消融。主模型训练约 795B token，非循环对照训练 180B token。
- Ouro，arXiv:2510.25741，第 4.2 节表 4 与 4.3 节：数据为 Nemotron-CC 73.4%、MAP-CC 13.0%、Ultra-FineWeb-zh 2.0%、OpenCoder-pretrain 7.5%、MegaMath-web 4.1%；分五个阶段，训练循环次数在第一阶段前期为 8，之后降为 4；作者指出循环结构比同参数量的普通 Transformer 需要更小的学习率，且未做完整的学习率扫描。

## 待核对的新增文献（A 端，2026-12-04）

**本节前三条已被文末“A 端原文核对（2026-12-06）”取代，其中有一处错误（见该节第 1 条）。** 保留原文只为留痕。arXiv:2604.02051 一条仍未核对。

以下内容来自 A 端读到的论文摘要和检索摘录，写入时尚未回到原文逐项核对。

- arXiv:2608.11233，Retrofitting Recurrent Depth into a Pretrained Language Model。摘要：把 Qwen2.5-0.5B-Instruct 分成 Prelude、共享权重的循环块（第 6–18 层）和 Coda；循环一次时与原模型完全一致；后续轮次通过带门控的桥重新注入 Prelude 的输出。两种预算：冻结基座加 rank-16 LoRA 和桥（约 600 万参数），以及全量训练循环块（约 1.8 亿参数）。在带中间步骤监督的合成任务上有效；向自然语言表述的零样本迁移很弱；循环次数的自动选择列为未解决的问题。与 EXP-007 的设置非常接近，区别是它有重注入桥，并且训练任务是合成的逐步任务。
- arXiv:2605.23872，Training-Free Looped Transformers。摘要：不训练，直接在推理时循环中间的连续若干层；直接重复通常会退化；改用阻尼小步后，Qwen3-4B-Instruct 在 MMLU-Pro 上提高 2.64 个百分点。检索摘录中的表 2(a)：Qwen3-1.7B-Base 上直接重复两轮，窗口 4 层时 16 项评测平均 +0.55，6 层 −0.82，12 层（第 8–19 层）−0.63，全部 28 层 −27.73。阻尼更新式为 x_{k+1} = (1 − 1/K) x_k + (1/K) g(x_k)。
- arXiv:2604.02051，Ouroboros。摘要：在 Qwen2.5-3B 上只保留 36 层中的 17 层，其中一层循环，用控制器为每一轮生成 LoRA 调制；报告没有门控时循环会让模型变差；在留出文本上控制器没有超过基线。
- arXiv:2511.07384，McLeish 等。检索工具的归纳称最终模型做全量微调，训练量约 500 亿 token。这个数字 A 端没有在原文中看到，可信度最低，需要优先核对。

## A 端原文核对（2026-12-06）

A 端通过网页抓取读取了 arXiv 的 HTML 全文，核对 12 月 4 日“待核对”一节中的三篇。抓取长文可能有截断，引用具体数字前请回到原文表格。B 端在第 4、5、6 节的逐表转录仍是正式证据，本节只记录核对结论和更正。

### arXiv:2605.23872，Training-Free Looped Transformers

1. **更正**。表 2(a) 与表 7(a) 的窗口扫描（Qwen3-1.7B-Base，16 项评测的宏平均相对原模型的变化）用的是**阻尼**更新、2 轮，不是直接重复：1 层 +0.18，3 层 +0.21，4 层 [12–15] +0.55，6 层 −0.82，12 层 [8–19] −0.63，全部 28 层 −27.73。12 月 4 日写成“直接重复两轮”是错的。
2. 表 7(b)：4 层窗口上直接重复 2 轮为 +0.51，与阻尼的 +0.55 几乎相同。直接重复的明显退化出现在更多轮数（Qwen3-0.6B 上 4 轮为 −10.21）。
3. Qwen3-4B-Instruct 的配置：窗口 [15–18]，3 轮，阻尼更新，KV 取第一轮。MMLU-Pro（5-shot，带推理过程）57.14 到 59.79；MMLU（0-shot）68.15 到 69.45；GPQA-Main +2.01；CSQA +1.06。评测工具为 lm-evaluation-harness 0.4.11，BF16，SDPA。
4. KV 的处理：循环的各轮不写 KV，每个循环层只保留一份 KV。取第一轮（等于原模型的 KV）或取最后一轮都可以；不保留则严重退化（文中举例 GSM8K −58.91）。解码时所有轮次读同一份历史 KV。这与我们 EXP-000 的做法（每一轮读写自己的 KV）不同。
5. 耗时（附录 I，Qwen3-4B-Instruct，GSM8K 200 题，[15–18]，3 轮）：原模型 194 秒；只在处理提示词时循环 191 秒；只在前 64 个生成 token 上循环 +4.6%；每个 token 都循环 +21.6%。12 月 4 日写“没有耗时对比”是错的。没有做的是与同耗时的其他做法比较。
6. 作者自己的限制说明：16 项宏平均不足以支撑 1 个百分点以下的结论；窗口位置的搜索有过拟合的可能。提升集中在知识型选择题。
7. 模型身份：文中的“Qwen3-4B-Instruct”是否就是我们固定的 `Qwen/Qwen3-4B` revision，A 端没有核实。复现时原模型的分数对不上，先检查这一点。

### arXiv:2511.07384，McLeish 等

1. 主要模型用约 500 亿 token 的 Nemotron-CC-Math-v1-4plus 训练（第 4.3.2 节）。12 月 4 日标为“可信度最低”的这个数字得到确认。第 4.1 节另有 1200 亿 token 的 FineWeb-Edu 实验；第 4.4 节单阶段 260 亿、两阶段 520 亿 token。
2. 全量微调，优化器 Muon。删去部分层：TinyLlama 为 (4,8,4)，OLMo 与 Llama 为 (4,6,4)。线性适配层在每一轮重新接入前段的输出。训练时的平均循环次数 4–32，反向传播只穿过最后 8 轮。
3. 评测：1-shot，不使用聊天模板；GSM8K 用宽松提取；MATH 用 Minerva 的判分标准加 Math-Verify。
4. 循环次数的作用：第 4 节表 6 中（TinyLlama，训练轮数 4，单阶段），GSM8K 在 2 轮时为 44.1，低于固定深度对照的 46.2，4 轮为 51.2。A 端另读到附录表 3 的逐轮数字为 1 轮 17.6、2 轮 32.4、4 轮 38.0（非循环对照 26.6）；B 端的转录只有 32 轮一行（37.9），这三个数字还没有经过 B 端核对。

### arXiv:2608.11233，Retrofitting Recurrent Depth into a Pretrained Language Model

1. Qwen2.5-0.5B-Instruct，24 层按 6/12/6 划分；循环 1 次时与原模型一致。重注入桥带门控，门控的初始值偏向“保持原样”但不为零。附录记录了一次失败：门控和它控制的分支都初始化为零，门控始终没有更新。
2. 冻结基座的预算：rank-16 LoRA 加桥，前向中生效的参数 601 万。
3. 训练任务是合成的指针追踪，带中间状态监督。向自然语言表述的零样本迁移 16%–17%。
4. 通用评测只在循环 1 次时不变差；强制循环 8 次时 ARC 明显下降（71 对 155）。作者写明在 GPQA Diamond、ARC-AGI、数学和代码等外部评测上没有建立优势。循环次数的自动选择是否定结果。
5. 速度：深度 14 的任务上比写出推理过程的做法快 7.6 倍（batch 1，单卡）。

### 仍未核对

- arXiv:2604.02051（Ouroboros）。
- GLM-5.4 的各项数字只来自初始讨论记录。
