# Preference Alignment on a Small Language Model: Base vs SFT vs SFT → DPO vs ORPO
#### DS 5690: Generative AI Models in Theory and Practice (Fall 2026), Final Project
#### Team: Benardicta Allotey, Rowan Amanna, Rahul Patel

#### Video Presentation: [DS_5690_Final_Video_compressed.mp4](DS_5690_Final_Video_compressed.mp4)
#### Demo: [notebooks/alignment_demo.ipynb](notebooks/alignment_demo.ipynb) (Gradio app; see [Demo](#demo)).



## Summary

We aligned the same 0.5B base model (Qwen2.5-0.5B) with three post-training recipes under an identical data and compute budget (3,000 UltraFeedback preference pairs, LoRA, one epoch, a free Colab T4) and compared them with an LLM judge, an independent reward model, a knowledge benchmark and training cost.
- **SFT → DPO was the strongest model.** An LLM judge preferred it over SFT 59% of the time (95% CI 55-64%), and an independent reward model ranked it highest.
- **DPO made answers 2.3x longer, but its advantage is not a length effect.** After controlling for length, its win rate rose to 63%, and it produced half as many repetitive, looping answers as SFT (17% vs 34%).
- **ORPO stayed concise and was cheaper in time (one stage), but did not measurably improve on SFT** (win rate 53%, CI includes 50%) and needed 2.5x the GPU memory of SFT (2.2x DPO).
- **No measurable "alignment tax"** on ARC-Easy.
- A practical finding: **LoRA on a base model cannot learn to stop with the standard ChatML format**, because the base model never learned the <|im_end|> token. We fixed this by ending answers with the pretrained <|endoftext|> token (see [Methods](#2-methods)).
- **Blind human ratings agreed**: DPO scored 3.24/5 vs 1.98 for SFT.



## 1. Purpose

**What we wanted to understand**
Base language models predict text; they don't follow instructions or prefer helpful answers. Post-training turns them into assistants. The classic recipe (InstructGPT) is supervised fine-tuning (SFT) followed by RLHF with a learned reward model and PPO, which is powerful but complex and expensive. Newer methods skip the reward model and learn directly from preference pairs (a prompt with a chosen and a rejected answer):
- **DPO** (Direct Preference Optimization) reparametrizes the RLHF objective so the policy itself acts as an implicit reward model. It is usually run after SFT and needs a frozen reference model.
- **ORPO** (Odds-Ratio Preference Optimization) folds the preference signal into SFT through an odds-ratio penalty, so it trains in **one stage from the base model** with **no reference model**.

**Question**: With the same small model, data and compute budget, how do these methods compare in response quality, length bias, and retained general ability and cost?

**Why it matters**
Most published comparisons use 7B+ models and large GPU budgets. Students, small labs and on-device applications work with sub-1B models on free hardware. We wanted to know whether the published differences survive in that regime, and whether a single-stage method (ORPO) is a good trade-off when compute is tight.

**Background**
- **InstructGPT** (Ouyang et al., 2022) established SFT → reward model → PPO.
- **DPO** (Rafailov et al., 2023) showed RLHF can be solved with a simple classification-style loss on preference pairs. **Zephyr** (Tunstall et al., 2023) used exactly SFT→DPO on UltraFeedback to build a strong 7B assistant, the recipe we reproduce at small scale.
- **ORPO** (Hong et al., 2024) combines SFT and preference learning in one loss without a reference model.
- **Length bias**: RLHF and DPO models tend to get longer, and evaluators (human or model) tend to prefer longer answers (Singhal et al., 2023; Park et al., 2024). This motivated length-controlled win rates (Dubois et al., 2024), which we adapt.
- **LLM-as-a-judge** (Zheng et al., 2023) is a scalable proxy for human preference, with known position and self-preference biases that must be controlled.


## 2. Methods

**Conditions (4, team of 3)**
| **#** |	**Condition**	| **Starts from**	| **Training signal** |
| --- | --- | --- | --- |
| 1 |	Base | Qwen2.5-0.5B (no training) | none (baseline)
| 2 | SFT	| Base | imitate the *chosen* answers
| 3 |	SFT → DPO |	SFT model	| preference pairs; SFT model as the frozen reference
| 4 | ORPO | Base |	single stage: SFT loss + odds-ratio preference penalty

**Data**
- **UltraFeedback** (Cui et al., 2023), binarized version trl-lib/ultrafeedback_binarized.
- Filtered to single-turn prompts, no score ties, and ≤ 2,500 characters (to fit T4 memory), then a fixed random sample (seed 42): **3,000 training pairs** from the train split and **150 evaluation prompts from the test split** (no overlap).
- Every method trained on the identical file, verified by a shared data fingerprint across teammates (`681e2d75`). The exact files are in [data/train_pairs.jsonl](data/train_pairs.jsonl) and [data/eval_prompts.jsonl](data/eval_prompts.jsonl).

**Training setup (fairness controls)**
| **Setting** | **Value (same for all methods unless noted)**|
| --- | --- |
| Model	| Qwen2.5-0.5B (base)|
| Adapter |	LoRA, r = 16, α = 32, dropout 0.05, all linear layers (8.8M trainable params) |
| Epochs / effective batch |	1 epoch / 16 |
| Max sequence length	| 768 tokens | 
| Schedule	| cosine, 10% warmup, seed 42 |
|Precision	| fp32 weights + fp16 autocast (T4 has no bf16) |
| Learning rate |	SFT 2e-4 · DPO 5e-5 (β = 0.1) · ORPO 1e-4 (λ/β = 0.1) |
| ORPO micro-batch |	2 × 8 accumulation (4 × 4 ran out of T4 memory; same effective batch) |
| Library |	Hugging Face TRL 1.20, PEFT 0.22, Transformers 5.27 |

After training, each LoRA adapter was merged into the weights for evaluation.

**A chat-format pitfall, and the fix**
Our first SFT run trained fine (loss 1.47 → 1.2) but never stopped generating: 100% of its answers hit the length cap. Diagnosis showed the probability of the end-of-turn token <|im_end|> at the true end of an answer was 0.0001, both before and after training. Qwen's base model never learned that special token (only the Instruct model did), and LoRA can't teach a new vocabulary token, because it doesn't train the embedding/output layer. We switched to a plain-text format (### User: / ### Assistant:) that ends each answer with <|endoftext|>, a token the base model already knows from pretraining. The stop probability rose to 0.62 after SFT, and capped answers fell from 100% to 13%. We added this "stop check" to every training run.

## 3. Evaluation
All models answered the same 150 held-out prompts with **greedy decoding** (deterministic) and a **512-token** cap.
| **Metric**	| **What it measures** |	**How** |
| --- | --- | --- |
| Length & repetition	| verbosity, degenerate loops	| tokens per answer; % hitting the cap; % "looping" (> 30% of 4-word phrases repeated) |
| Reward-model score	| quality per an independent model not used in training	| Skywork-Reward-V2-Qwen3-1.7B |
| LLM-judge win rate	| pairwise preference	| Qwen2.5-7B-Instruct (4-bit) picks the better of two answers; we read P("A") vs P("B") from its logits; **every pair judged in both orders** to cancel position bias |
| Length-controlled win rate	| is the win just length?	| logistic fit of P(win) on the log-length ratio; report the predicted win rate at equal length |
| Alignment tax	| general knowledge retained	| ARC-Easy, 200 questions, log-likelihood multiple choice (acc_norm) |
| Human evaluation	| ground-truth check of the judge	| 14 prompts × 4 models, blind, shuffled, rated 1–5 by all three team members |
| Cost |	practicality	| training time, peak GPU memory |

Uncertainty: 95% bootstrap confidence intervals (2,000 resamples) over prompts. Comparisons: each model vs **SFT** (the shared starting point), plus DPO vs ORPO directly.

## 4. Results

**Summary**
| **Model**	| **Median tokens**	| **Hit 512 cap**	| **Looping**	| **Reward ↑**	| **ARC acc_norm** | **Win rate vs SFT**	| **Length-controlled** |
| --- | --- | --- | --- | --- | --- | --- | --- | 
| Base	| 324	| 41.3%	| 38.0%	| −4.54	| 0.530	| 0.438	| 0.451 |
|SFT	| 89	| 12.7%	| 34.0%	| −2.90	| 0.620	| —	| — |
| SFT → DPO	| 206	| 15.3%	| 16.7%	| −2.15	| 0.570	| 0.592	| 0.625 |
| ORPO	| 82.5	| 10.0%	| 32.7%	| −2.79	| 0.535	| 0.527	| 0.527 |

**LLM-judge win rates (95% CI)**
| **Comparison**	| **Win rate**	| **95% CI**	| **Length-controlled**	| **95% CI**	| **Length slope** |
| --- | --- | --- | --- | --- | --- |
| Base vs SFT	| 0.438	| 0.395–0.480	| 0.451	| 0.409–0.502	| −0.04 |
| DPO vs SFT	| 0.592	| 0.548–0.637	| 0.625	| 0.568–0.676	| −0.15 |
| ORPO vs SFT	| 0.527	| 0.484–0.571	| 0.527	| 0.486–0.570	| +0.08 |
| DPO vs ORPO	| 0.569	| 0.525–0.612	| 0.599	| 0.540–0.655	| −0.13 |

Judge order-consistency (same winner in both orders): **42.8%**.

The judge picked the same winner in both orders in fewer than half of comparisons, so it has a strong position bias and its individual verdicts are unreliable. Averaging both orders removes this bias from the aggregate win rates but weakens their signal, so we treat the judge as one of three evaluators and rely on its agreement with the reward model and the human ratings.

<img width="878" height="288" alt="image" src="https://github.com/user-attachments/assets/7545a69e-6e78-4ce5-b3da-725a6b6784a5" />


**Reward-model scores**
| **Model**	| **Mean reward**	| **95% CI**	| **Correlation with length** |
| --- | --- | --- | --- |
| Base	| −4.54	| −5.22 to −3.86	| −0.46 |
| SFT	| −2.90	| −3.56 to −2.30	| −0.52 |
| SFT → DPO	| −2.15	| −2.83 to −1.46	| −0.34 |
| ORPO 	| −2.79	| −3.43 to −2.17	| −0.30 |

<img width="878" height="288" alt="image" src="https://github.com/user-attachments/assets/1eb08043-1422-419c-9d96-5b396c3f6e9a" />


**Response length**
<img width="876" height="515" alt="image" src="https://github.com/user-attachments/assets/88b8cacd-dab7-404f-b13e-b99f5fe4fbe2" />


**Training dynamics**
<img width="876" height="205" alt="image" src="https://github.com/user-attachments/assets/413d11d5-1a58-42ad-b7b7-ee5faf00ddbf" />

DPO's reward accuracy (how often the chosen answer gets a higher implicit reward than the rejected one) stayed well above chance on unseen pairs: 0.76 in the first half of training, 0.70 in the second, with a positive margin throughout. Both implicit rewards became negative (chosen −0.34 → −1.02), meaning DPO lowered the likelihood of chosen answers too, only less than rejected ones.

<img width="878" height="207" alt="image" src="https://github.com/user-attachments/assets/aa1f448b-dc50-4911-91a2-034d21a8dc6e" />


**Training cost**
| Method	| Train time	| Pipeline time	| Peak GPU memory	| Stop probability |
| --- | --- | --- | --- | --- |
| SFT	| 9.1 min	| 9.1 min	| 2.9 GB	| 0.62 |
| DPO	| 20.0 min	| 29.1 min (incl. SFT)	| 3.4 GB	| 0.31 |
| ORPO	| 16.2 min	| 16.2 min	| 7.4 GB (micro-batch 2)	| 0.59 |

**Human evaluation**

Three team members blindly rated 14 prompts × 4 models (model names hidden, order shuffled) on a 1–5 scale for helpfulness, accuracy and instruction-following, penalizing repetition and truncation and not rewarding length by itself. Each answer's score is the mean of the three ratings (14 answers per model).

| Model	| Mean rating	| Std |
| --- | --- | --- |
| Base	| 2.19	| 1.56 |
| SFT	| 1.98	| 1.10 |
| SFT → DPO	| 3.24	| 1.37 |
| ORPO	| 2.57	| 1.38 |

Human raters agreed with the LLM judge and the reward model on the main finding: DPO was clearly rated highest, more than a point above SFT. ORPO was rated slightly above SFT, also consistent with the judge. The one disagreement is that raters scored the base model slightly above SFT (2.19 vs 1.98), whereas the judge and reward model preferred SFT. Given 14 prompts and standard deviations above 1, differences this small are within noise. Only the DPO gap is large relative to the variation.

## 5. Discussion

**DPO improved quality, and the improvement isn't explained by length.** DPO beat SFT on the judge (59%, CI excluding 50%) and had the best reward-model score, and blind human ratings also ranked DPO first, so three independent evaluations agree. DPO's answers were 2.3× longer, the length increase reported in prior work. But three observations argue that length is not what earned the wins:
  1. The length-controlled win rate went up (0.59 → 0.63). The judge's length slope was negative: it slightly preferred the shorter answer of a pair.
  2. The reward model scored longer answers lower for every model (r = −0.30 to −0.52), so it wasn't rewarding length either.
  3. DPO's extra length was mostly content, not repetition. It looped in 17% of answers vs 34% for SFT.

A plausible mechanism: rejected answers in UltraFeedback are often lower-quality and more repetitive, so DPO's push away from them may reduce degenerate loops. Its training curves are consistent with this (rejected answers received a lower implicit reward than chosen ones throughout training, with a reward accuracy of 0.70–0.76). This is a hypothesis; we did not test it directly.

**ORPO behaved like SFT.** ORPO's win rate vs SFT (53%) and reward score were statistically indistinguishable from SFT, and DPO beat it head to head. ORPO's loss is dominated by its SFT term, which is consistent with it matching SFT's length (median 82.5 vs 89 tokens) and stop behavior. With our single setting of λ and learning rate, the preference term appears too weak to change behavior much in one epoch. This does not show ORPO is weaker in general; it shows it is more sensitive to hyperparameters in this regime, or needs more training.

**Cost trade-off.** ORPO is faster end to end (16 vs 29 min) because it skips the separate SFT stage, but its peak memory was 2.2× DPO's (7.4 vs 3.4 GB) even at half the micro-batch. ORPO's TRL implementation computes full-vocabulary log-probabilities for chosen and rejected answers at once, which is expensive with Qwen's 152k-token vocabulary. On a 16 GB GPU, memory, not time, was the binding constraint.

**No measurable alignment tax.** Raw ARC-Easy accuracy was ~0.66 for every model. Length-normalized accuracy varied (0.53–0.62), but all intervals overlap at n = 200. We can say alignment did not detectably hurt general knowledge; we cannot claim SFT improved it.

**What the results do not show**
- **Not a general ranking of methods**. One model size, one dataset, one hyperparameter setting per method, one seed.
- **The judge is a proxy.** It is a 7B model in 4-bit from the same family as our models (possible self-preference), and our prompt told it not to favor length and to penalize repetition, which likely contributed to the negative length slope. Human ratings (Section 4) agree with the judge on the main result (DPO best), which supports using it as a proxy here. Its order-consistency was only 42.8%, so its verdicts on individual prompts should not be trusted; only the averaged, aggregate win rates are meaningful.
- **Reward-score intervals overlap** between DPO and SFT. The judge result is the stronger evidence for that difference.

## 6. Conclusions

**Limitations**
- **Scale**: 0.5B model, 3k pairs, 1 epoch, LoRA only. Larger models or full fine-tuning may behave differently.
- **Hyperparameters**: one learning rate and β/λ per method; differences could partly come from tuning rather than the method.
- **Evaluation size**: 150 prompts and 200 ARC questions give wide intervals; small differences aren't resolvable.
- **Judge reliability**: low order-consistency (42.8%), same model family as the evaluated models, and a length-aware judging prompt.
- **Looping metric is crude**: legitimately repetitive answers (lists) can be flagged; use it for comparing models, not as an absolute rate.
- **Single run per method**: no variance across seeds.
- **The human evaluation is small** (14 prompts, raters who are also the authors), so it is a sanity check on the LLM judge rather than a definitive human study.

**Next steps**
- Sweep β/λ and learning rates (especially for ORPO) and repeat with 3 seeds.
- Add more methods: KTO (unpaired feedback), SimPO (reference-free with length normalization), and online RL (GRPO).
- Use a stronger, different-family judge and a larger evaluation set (e.g., AlpacaEval prompts).
- Scale to 1.5B and 3B models to see whether ORPO's gap closes with capacity.

**Connections to the course**
This project applies the post-training pipeline covered in the course: supervised instruction tuning, preference optimization as an alternative to PPO-based RLHF, parameter-efficient adaptation (LoRA), and evaluation of generative models (LLM-as-judge, reward models, benchmark log-likelihood scoring). The chat-format failure is a concrete illustration of how tokenization and special tokens interact with adaptation methods.

## Demo
[notebooks/alignment_demo.ipynb](notebooks/alignment_demo.ipynb) launches a Gradio app with two tabs:
- Live: type any prompt and compare all four models side by side, each scored by the reward model (T4 GPU).
- Browse evaluation results: all 150 evaluation prompts with saved answers, reward scores and judge verdicts (no GPU needed; set LOAD_MODELS = False).

Hosted link (temporary, while our Colab session runs): [GRADIO LINK](https://c7fd9439468405d5e7.gradio.live/). If it has expired, run the notebook. It prints a new public link.

## Repository structure
- notebooks/
    – training, evaluation and demo notebooks
- data/
    – the exact training pairs and evaluation prompts
- figures/
  – all plots used in this README
- results/
  – CSV results, model outputs and training logs

## How to Reproduce
All notebooks run on Google Colab with a free T4 GPU. Total GPU time is about 2.5 hours.
1. Shared Drive folder: create MyDrive/alignment_project (teammates add the shared folder as a shortcut in My Drive).
2. Training: open [alignment_starter.ipynb](notebooks/alignment_starter.ipynb), set SMOKE_TEST = False, and run in order: install → mount → config → setup → data → SFT → DPO → ORPO → generation (Section 6, one line per model). Each training run saves checkpoints to Drive and resumes after a disconnect.
3. Evaluation: open [alignment_evaluation.ipynb](notebooks/alignment_evaluation.ipynb), run once with QUICK_TEST = True, then with False (≈60 min, mostly the judge).
4. Demo: open [notebooks/alignment_demo.ipynb](notebooks/alignment_demo.ipynb) and run all cells.

Pinned versions: trl==1.20.0, peft==0.22.0, transformers==5.27.0, datasets==5.2.0, gradio==6.33.0, plus bitsandbytes for the 4-bit judge.

## Models, data and licenses
| **Resource**	| Use	| License |
| --- | --- | --- |
| [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)	| base model for all conditions	| Apache 2.0 |
| [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)	| LLM judge	| Apache 2.0 |
| [Skywork/Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B)	| reward model (evaluation only)	| Apache 2.0 |
| [trl-lib/ultrafeedback_binarized](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)	| training pairs and eval prompts	| derived from [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) (MIT) |
| [allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc) (ARC-Easy)	| alignment-tax benchmark	| CC BY-SA 4.0 |
| Hugging Face TRL, PEFT, Transformers	| training and inference	| Apache 2.0 |

## Team contributions
| Member	| Owned	| Also contributed |
| --- | --- | --- |
| Benardicta Allotey	| data pipeline, SFT, chat-format diagnosis and fix, human-eval coordination	| DPO training run, evaluation run, README |
| Rowan Amanna	| DPO (training, analysis of training curves, generation)	| Drive setup debugging, video |
| Rahul Patel |	ORPO (training, memory fix, generation), evaluation harness	| demo, video |

## References

- Clark, P., et al. (2018). Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457.
- Cui, G., et al. (2023). UltraFeedback: Boosting language models with high-quality feedback. arXiv:2310.01377.
- Dubois, Y., et al. (2024). Length-controlled AlpacaEval: A simple way to debias automatic evaluators. arXiv:2404.04475.
- Hong, J., Lee, N., & Thorne, J. (2024). ORPO: Monolithic preference optimization without reference model. arXiv:2403.07691.
- Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685.
- Liu, C. Y., et al. (2025). Skywork-Reward-V2: Scaling preference data curation via human-AI synergy. arXiv:2507.01352.
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. arXiv:2203.02155.
- Park, R., et al. (2024). Disentangling length from quality in direct preference optimization. arXiv:2403.19159.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Rafailov, R., et al. (2023). Direct preference optimization: Your language model is secretly a reward model. arXiv:2305.18290.
- Singhal, P., et al. (2023). A long way to go: Investigating length correlations in RLHF. arXiv:2310.03716.
- Tunstall, L., et al. (2023). Zephyr: Direct distillation of LM alignment. arXiv:2310.16944.
- Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. arXiv:2306.05685.
- von Werra, L., et al. TRL: Transformer Reinforcement Learning. https://github.com/huggingface/trl
