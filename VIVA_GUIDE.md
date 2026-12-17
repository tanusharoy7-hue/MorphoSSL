# MorphoSSL · R4 — Viva guide
Tanusha Roy (roll number not supplied)

## Teacher requirements
| Requirement | Status |
|---|---|
| Topic R4 confirmed | Yes — manual page 5 |
| Meaningful AI | CPU-trained masked latent SSL encoder |
| Two configurations | Frozen random and pretrained encoder |
| Limited labels | 1%, 5%, 15%, 100%, three seeds |
| Classification and segmentation | Both on synthetic data |
| Actual histopathological data | Pending — PathMNIST external download blocked; real classification script supplied |
| Source, preprocessing and license | Documented in README and paper |
| Research report, diagrams, metrics | Eight-page paper and reproducible charts |
| Frontend/backend | Local HTTP tests passed; verify browser UI personally |
| GitHub and live deployment | Pending genuine repo and hosting |
| Author contribution / AI disclosure | Disclosure included; author must fill actual contribution |
| Demo recording | Record after personally running the demo |

## Key viva questions
1. What is SSL? It learns targets from unlabeled observations rather than human labels. Here the target derives from a masked block of an image.
2. Why world-model-inspired? Predictive latent representation of missing spatial information; no actions or temporal dynamics, so it is not a complete world model.
3. What is masked? Central 3×3 pixels in each 7×7 RGB context; an extra binary visibility mask marks them.
4. What are the dimensions? 147 RGB values + 49 visibility bits = 196. Encoder 196→64→32; predictor 32→12.
5. What is the target? Whitened PCA embedding of withheld 27 RGB values, fitted only on unlabeled training target blocks.
6. What loss is used? Mean squared error between predicted and target 12-dimensional vectors. Adam updates trainable weights.
7. What are two downstream tasks? Global pooling mean/std then ridge morphology classification, and per-pixel ridge binary nucleus-mask segmentation.
8. Why frozen encoders? To compare representations under equal downstream fitting conditions.
9. How many labels at 5%? 30 tiles (10 per artificial category), 600 training images total.
10. Why synthetic data? Actual PathMNIST download unavailable; synthetic pilot is controlled, reproducible and has exact masks. It does not establish real pathology performance.
11. Main result? At 5%, accuracy 51.48→54.44%; Dice 97.77→97.76%; SSL improved latent prediction but segmentation gain was negligible.
12. What is Dice? Twice foreground intersection divided by sum of predicted and reference foreground counts.
13. Why is Dice extremely high? Clear artificial stain contrast and appended central RGB; task is artificially easy.
14. What is the next step? Obtain actual PathMNIST and run classification benchmark with official partitions. Real segmentation needs a separate annotated real dataset.
15. How does app work? Form → POST /api/analyze → load fixed encoder → extract features → heads → PNG and metrics → web page.
16. How does input validation work? Pydantic bounds tile ID and model string is explicitly validated. No real patient image upload.

## Practice modifications without AI
- Change default tile ID from 0 to 1 and demonstrate consistent output; modify default model setting.
- Change the error message for unsupported model and confirm HTTP 400.
- Explain why changing patch size requires changing dimensions and retraining.
- Add a visible note about a limited-label budget.
- Compute Dice manually for a simple binary example.
- Trace feature_maps() and image_features() and explain why target PCA is only fitted on train.
- Run a seed distinct from the delivered seeds and compare results without overwriting recorded runs.

## Submission details to fill
Roll number: __________________
College/department: __________________
Actual author contribution: __________________
GitHub URL: __________________
Public URL, after testing: __________________
Real PathMNIST results (if run): __________________
AI use: ChatGPT assisted in code, experiment execution, document and figure production.
