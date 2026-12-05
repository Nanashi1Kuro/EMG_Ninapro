UDC: 004.852, 004.93, 612.743, 615.477.2

# Everyday gesture classification from surface EMG in transradial amputees: a protocol-level comparison of templates, ensembles and neural nets on Ninapro DB3

Repository: [EMG_Ninapro](https://github.com/Nanashi1Kuro/EMG_Ninapro)

Myoelectric control of a hand prosthesis is one of the few clinical setups where intent is read from residual stump muscle. After decades of lab work the gap between intact volunteers and transradial amputees is still large. On the full 49-50 movement set, Ninapro DB3 stays around 46-55% even for strong classical pipelines [1, 2], while the same families of methods on intact DB2 subjects often go above 80% [3, 4]. The reasons are not only sample size (11 people vs 40) and dead channels on a short stump. Farina et al. describe high inter-subject sEMG variability as a basic limit of surface EMG as a window into the neural code [5]. Deep models (CNNs [6], channel-wise Transformers [4], Conv-Transformer hybrids) report 0.84 and higher after DB2 pretraining, but those numbers are rarely reproduced with the official repetitions 2 and 5 held out [1], and even more rarely checked for inference delay, which matters for a real-time prosthesis [7, 8].

Several lines of work sit next to each other. The Hudgins-Englehart loop uses a 150-200 ms window, TD features (MAV, waveform length, zero crossings, slope-sign changes) and LDA plus majority vote over nearby decisions [7-10]. A second feature school adds TD-PSD, covariance descriptors and densities [11, 12]. Zheng, Li, Zhang and Du (Fuzhou University) start from muscle synergies: after rectification and a low-pass envelope the window is factored with NMF rank 1, which up to scale is the RMS/MAV spatial profile; K-means then runs *inside each gesture*, and classification is nearest template or adaptive kNN [13, 14, 20]. On Ninapro DB1/DB5, with the task cut to 4, 8 and 12 daily gestures, they report 68-83% in a user-independent setting. Zhang et al. get about 0.77 with a channel-wise Transformer trained only on DB3, and 0.84 after DB2 pretraining [4]. Krasoulis et al. show that inertial measurements stabilize recognition versus EMG alone [15]. This work is a within-subject comparison of those lines on DB3, with a fixed protocol and a clinically sized set of 12 daily gestures, not the full 50-class lab set. Novelty: (i) Zheng templates as within-class clustering, not mixed K-means over all gestures; (ii) DualSeq, a two-path net on raw |EMG| and cluster synergies; (iii) official test reps 2 and 5, no early stopping on test; (iv) nets are scored against a fast LDA+IMU+EMA baseline, which is the bar a heavy model has to beat.

Print version (A4, tables and figures): [`paper/EMGpro_article.docx`](paper/EMGpro_article.docx). Notebook: [`notebooks/00_article.ipynb`](notebooks/00_article.ipynb).

## 1. Materials and methods

Data is Ninapro DB3: 11 transradial amputees, 12 Delsys Trigno electrodes (2 kHz), up to 49 movements plus rest, six repetitions [1]. Clinical notes are in Table 1. S1, S3 and S10 stopped early because of fatigue. Flexor/extensor digitorum channels on S6 and S7 are effectively zero. S7 has 0% remaining forearm and 10 electrodes [1]. We use the relabelled `restimulus` field. Windows are 200 ms with a 50 ms step (online-friendly [13, 16], 400 samples per channel). Train: repetitions 1, 3, 4 and 6. Test: 2 and 5 only. Early stopping on test is not allowed [1, 8]. If repetition 6 is not used for early stop, it goes into training (four train reps) so nets are not starved versus LDA.

**Table 1.** Ninapro DB3 subjects [1]

| S | Stump | Age | Remaining forearm, % | Years since amp. | Cause | DASH | Elec. | Protocol |
|---|---|---:|---:|---:|---|---:|---:|---|
| 1 | right | 32 | 50 | 13 | trauma | 1.67 | 12 | incomplete |
| 2 | left | 35 | 70 | 6 | trauma | 15.18 | 12 | complete |
| 3 | right | 50 | 30 | 5 | trauma | 22.50 | 12 | incomplete |
| 4 | right | 34 | 40 | 1 | trauma | 86.67 | 12 | complete |
| 5 | left | 67 | 90 | 1 | trauma | 11.67 | 12 | complete |
| 6 | left | 32 | 40 | 13 | trauma | 37.50 | 12 | complete |
| 7 | right | 35 | 0 | 7 | trauma | 31.67 | 10 | complete |
| 8 | right | 33 | 50 | 5 | trauma | 33.33 | 10 | complete |
| 9 | right | 44 | 90 | 14 | trauma | 3.33 | 12 | complete |
| 10 | right | 59 | 50 | 2 | trauma | 11.67 | 12 | incomplete |
| 11 | right | 45 | 90 | 5 | cancer | 12.50 | 12 | complete |

Two task sizes match a daily prosthesis, not the 50-class lab set (Table 2). **wrist4** is four wrist DOF (labels 13-16, chance 25%). **hand_wrist12** is eight isometric hand shapes (1-8) plus those four wrist moves: 12 daily gestures, chance 8.3%. Zheng et al. used the same 4/8/12 cuts on DB1/DB5 [13]. The full 1-49 set is not the target here. Atzori et al. already showed that on 50 amputee classes classical methods sit around 46-55% [1, 2].

**Table 2.** Daily gestures in `hand_wrist12` (`restimulus` ids)

| Id | Gesture | Group |
|---:|---|---|
| 1 | thumb up | hand |
| 2 | index and middle extension, others flexed | hand |
| 3 | ring and little flexion, others extended | hand |
| 4 | thumb opposing little finger | hand |
| 5 | abduction of all fingers | hand |
| 6 | fingers flexed together in a fist | hand |
| 7 | pointing index | hand |
| 8 | adduction of extended fingers | hand |
| 13 | wrist flexion | wrist |
| 14 | wrist extension | wrist |
| 15 | radial deviation | wrist |
| 16 | ulnar deviation | wrist |

The protocol is fixed (Table 3). Hudgins TD+RMS per channel: MAV, waveform length, zero crossings, slope-sign changes and RMS [9]. Spatial synergy is the min-max RMS profile of the window, same as NMF rank 1 up to scale [13, 20]. Zheng templates: K-means with k=2 *inside each class* on train only. Test windows only get distances to those centres. Mixed K-means over all gestures is not treated as the "Chinese method"; it is a negative control. IMU (36 Delsys accel axes) is pooled to 12 sensor RMS values [15]. Post-process: causal majority vote over 9 windows [8] and causal EMA of probabilities (alpha=0.75). Metric: balanced accuracy on test windows. We also log accuracy and vote.

**Table 3.** Shared protocol

| Item | Value |
|---|---|
| Dataset | Ninapro DB3, 11 transradial amputees |
| Signal | 12 ch sEMG, 2 kHz; IMU 36 axes |
| Preprocess | 50 Hz notch, 20-450 Hz bandpass |
| Window / step | 200 ms / 50 ms (400 samples) |
| Train | repetitions 1, 3, 4, 6 |
| Test | repetitions 2 and 5 (official split [1]) |
| Early stop on test | not allowed |
| Vote / EMA | causal k=9; alpha=0.75 |
| Metric | balanced accuracy (macro) |

Models: (1) TD-XGB, gradient boosting on Hudgins TD only; (2) LDA and MLP on TD + 12-D IMU RMS + window MAV; (3) ACC-XGB on inertia only; (4) Tiny CNN on the raw window; (5) DualSeq, two-path net (Fig. 1, Table 4). DualSeq concatenates raw EMG with |EMG| (24 channels), runs a conv stem and a **2-layer GRU**, and in parallel a **2-layer** channel Transformer on electrode tokens, synergy, IMU and cluster distances. The head concatenates the last GRU state and CLS. Train: 25 epochs, AdamW, mixup alpha=0.2, label smoothing 0.05, AMP on RTX 3050. Inference is about 0.15 ms/window in batch 64 (224,124 params) and 8 ms for a single window.

**Table 4.** DualSeq hyperparameters

| Block | Value |
|---|---|
| EMG in | 12x400, plus \|EMG\| -> 24 channels |
| Conv stem | 21/stride 4 then 15/stride 2, GELU, d=64 |
| GRU | 2 layers, hidden 64, dropout 0.15 |
| Channel Transformer | 2 layers, 4 heads, FFN 128, pre-norm |
| Clusters | k=2 per class, up to 24 distances |
| IMU | 12 RMS tokens |
| Optim | AdamW 1e-3, wd 2e-2, cosine, 25 epochs |
| Params | 224,124 |

Fig. 1. DualSeq: raw amplitudes and cluster synergies.

![DualSeq architecture](notebooks/figures/fig0_dualseq.png)

## 2. Results

On 12 daily gestures (Table 5, Fig. 2) the strongest reproducible inertia-only loop is ACC-XGB+EMA (0.820 ± 0.093). Among mixed EMG+IMU models, MLP on Hudgins features leads (0.797 ± 0.130 with EMA), LDA is 0.778 ± 0.103, DualSeq+EMA is 0.771 ± 0.115. Without IMU, TD-XGB drops to 0.629 ± 0.182 and Tiny CNN+EMA to 0.730. Majority vote adds 2-4 pp to raw windows when there is no EMA, and almost nothing once probabilities are already smoothed. Dropping S7 (Table 5, right column) DualSeq+EMA reaches 0.799 vs 0.804 for LDA+EMA and 0.827 for MLP+EMA. Extra GRU and attention layers do not make up for n=11 amputees without DB2 pretraining [4, 17].

**Table 5.** Mean balanced accuracy on `hand_wrist12` (test reps 2 and 5). Chance 8.3%

| Method | 11 subjects | no S7 |
|---|---:|---:|
| ACC-XGB+EMA | 0.820 ± 0.093 | 0.831 ± 0.090 |
| MLP TD+IMU+EMA | 0.797 ± 0.130 | 0.827 ± 0.090 |
| LDA TD+IMU+EMA | 0.778 ± 0.103 | 0.804 ± 0.064 |
| DualSeq+EMA | 0.771 ± 0.115 | 0.799 ± 0.071 |
| DualSeq | 0.724 ± 0.128 | 0.755 ± 0.084 |
| Tiny CNN+EMA | 0.730 ± 0.108 | 0.755 ± 0.070 |
| LDA TD+IMU | 0.746 ± 0.110 | 0.772 ± 0.070 |
| Tiny CNN | 0.684 ± 0.111 | 0.708 ± 0.082 |
| TD-XGB (no IMU) | 0.629 ± 0.182 | 0.678 ± 0.088 |

Fig. 2. Balanced accuracy on 12 daily gestures (mean ± sd over 11 subjects).

![Methods on hand_wrist12](notebooks/figures/fig1_methods_hand_wrist12.png)

Per subject (Table 6, Fig. 3) DualSeq+EMA beats LDA+EMA only on S1 (+0.043), S8 (+0.079) and S10 (+0.045). On S7 (0% forearm) every myoelectric model drops: DualSeq 0.489, LDA 0.525, MLP 0.500. ACC-XGB still holds 0.712 from stump/torso inertia. S4 and S6 fit LDA/MLP better than the net. That matches Scheme and Englehart: on short windows and a small amputee set, simple models with decent post-processing stay competitive [8, 10].

**Table 6.** Balanced accuracy per subject, `hand_wrist12`

| S | TD-XGB | DualSeq | DualSeq+EMA | LDA+EMA | MLP+EMA | ACC-XGB+EMA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.637 | 0.868 | **0.881** | 0.838 | 0.895 | 0.922 |
| 2 | 0.757 | 0.809 | 0.842 | 0.851 | 0.853 | **0.932** |
| 3 | 0.653 | 0.667 | 0.788 | **0.834** | 0.821 | 0.830 |
| 4 | 0.647 | 0.692 | 0.762 | 0.825 | **0.873** | 0.866 |
| 5 | 0.617 | 0.746 | 0.767 | **0.790** | 0.735 | 0.687 |
| 6 | 0.601 | 0.669 | 0.716 | 0.776 | 0.798 | **0.799** |
| 7 | 0.141 | 0.420 | 0.489 | 0.525 | 0.500 | **0.712** |
| 8 | 0.773 | 0.858 | 0.905 | 0.826 | **0.922** | 0.877 |
| 9 | 0.776 | 0.796 | 0.832 | 0.836 | 0.893 | **0.902** |
| 10 | 0.536 | 0.639 | **0.679** | 0.634 | 0.622 | 0.673 |
| 11 | 0.785 | 0.803 | 0.818 | 0.828 | **0.858** | 0.824 |
| **mean** | 0.629 | 0.724 | 0.771 | 0.778 | 0.797 | **0.820** |

Fig. 3. Per subject: DualSeq+EMA, LDA+IMU+EMA and ACC-XGB+EMA.

![Per subject](notebooks/figures/fig2_per_subject.png)

On four wrist gestures (Table 7) the ranking is the same, with higher absolute scores as expected from fewer classes. LDA+EMA is 0.802 (0.827 without S7). Stacking ACC-XGB and an IMU Transformer reaches 0.820, but inertia is then the main channel. An honest Conv-Transformer without IMU on wrist4 stays near 0.64. Scores around 0.88 only appear if test is leaked into early stopping. Mixed K-means over all classes, wrongly sold as Zheng's method, is about 0.24 on the same data [13].

**Table 7.** Mean balanced accuracy on `wrist4` (4 classes, chance 25%)

| Method | 11 subjects | no S7 |
|---|---:|---:|
| Stack ACC-XGB + IMU-Transformer | 0.820 ± 0.139 | 0.840 ± 0.129 |
| LDA TD+IMU+EMA | 0.802 ± 0.128 | 0.827 ± 0.101 |
| ACC-XGB+EMA | 0.801 ± 0.138 | 0.818 ± 0.134 |
| MLP TD+IMU+EMA | 0.792 ± 0.159 | 0.816 ± 0.147 |
| IMU-Transformer+EMA | 0.763 ± 0.148 | 0.793 ± 0.116 |
| Tiny CNN+EMA | 0.711 ± 0.147 | 0.744 ± 0.104 |
| TD-XGB | 0.684 ± 0.165 | 0.723 ± 0.109 |

Fig. 4. Remaining forearm vs LDA+IMU+EMA on 12 gestures. S7 (0%) is a clear outlier.

![Remaining forearm](notebooks/figures/fig3_forearm.png)

The 12-class EMG+IMU scores (0.78-0.82) sit in the same band as Zheng's 4/8/12 results on intact databases [13], and below the 0.84 ceiling from DB2 pretraining [4]. DB2 download is wired (`scripts/download_db2.py`) but the ~18 GB dump is not fetched by default. Transfer from intact subjects to amputees is still the most plausible way around n=11 [4, 17].

## 3. Discussion and conclusions

For the life cycle of a myoelectric device the bottleneck is not net capacity. It is the protocol, the gesture set and the modality. For 12 daily classes on DB3 amputees, a reproducible clinical baseline is LDA or MLP on TD+IMU with causal EMA (0.78-0.80). DualSeq with cluster and amplitude preprocessing matches that level (0.771 / 0.799 without S7) but does not beat it. A net is worth it if it beats this loop on the same split, or if it drops IMU at similar latency. IMU adds 15-20 pp over TD-XGB alone, and at the same time takes the system out of pure myoelectric control [15]. Mixed K-means over all gestures is not Zheng's method [13]. A sensible next step is DB2 pretrain then DB3 transfer [4, 17], or stacking DualSeq logits with LDA, not a deeper net on 11 subjects.

Limits are visible in Table 1 and Fig. 4: three incomplete protocols, two subjects with dead channels, one subject with no forearm, within-subject rather than cross-subject design. That is on purpose. Cross-subject DB3 without adaptation, according to Zheng, needs a separate procedure [13] and has not been shown on amputees at the intact DB1/DB5 level. All numbers in Tables 5-7 are on the fixed 2+5 test. Code and tests in this repo rebuild the tables without using test for model choice.

## Reproduce

Ninapro `.mat` files are not in git. After clone:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_db3.py
PYTHONPATH=. python3 -m pytest -q
python3 scripts/build_article_docx.py
```

Notebooks `01`-`04` are EDA, templates and boosts. `notebooks/00_article.ipynb` is this paper with live tables. DualSeq: `scripts/train_seq_hybrid.py --groups hand_wrist12 --subjects 1-11`. Fast loop: `scripts/run_fast.py --groups hand_wrist12`. Results go to `data/processed/stage_results.parquet`.

## References

1. Atzori M., Gijsberts A., Castellini C. et al. Electromyography data for non-invasive naturally-controlled robotic hand prostheses. Scientific Data, vol. 1, Art. 140053, 2014. DOI: 10.1038/sdata.2014.53.

2. Atzori M., Gijsberts A., Kuzborskij I. et al. Characterization of a benchmark database for myoelectric movement classification. IEEE TNSRE, vol. 23, no. 1, pp. 73-83, 2015.

3. Atzori M., Cognolato M., Muller H. Deep learning with convolutional neural networks applied to electromyography data: a resource for the classification of movements for prosthetic hands. Frontiers in Neurorobotics, vol. 10, Art. 9, 2016.

4. Zhang J., Matsuda Y., Fujimoto M., Suwa H., Yasumoto K. Movement recognition via channel-activation-wise sEMG attention. Methods, vol. 218, pp. 30-38, 2023. DOI: 10.1016/j.ymeth.2023.06.011.

5. Farina D., Jiang N., Rehbaum H. et al. The extraction of neural information from the surface EMG for the control of upper-limb prostheses: emerging opportunities and challenges. IEEE TNSRE, vol. 22, no. 4, pp. 797-809, 2014.

6. Geng W., Du Y., Jin W., Wei W., Hu Y., Li J. Gesture recognition by instantaneous surface EMG images. Scientific Reports, vol. 6, Art. 36571, 2016.

7. Englehart K., Hudgins B. A robust, real-time control scheme for multifunction myoelectric control. IEEE TBME, vol. 50, no. 7, pp. 848-854, 2003.

8. Scheme E., Englehart K. Electromyogram pattern recognition for control of powered upper-limb prostheses: state of the art and challenges for clinical use. JRRRD, vol. 48, no. 6, pp. 643-660, 2011.

9. Hudgins B., Parker P., Scott R. N. A new strategy for multifunction myoelectric control. IEEE TBME, vol. 40, no. 1, pp. 82-94, 1993.

10. Scheme E. J., Englehart K. B., Hudgins B. S. Selective classification for improved robustness of myoelectric control under nonideal conditions. IEEE TBME, vol. 58, no. 6, pp. 1698-1705, 2011.

11. Khushaba R. N., Kodagoda S., Takruri M., Dissanayake G. Toward improved control of prosthetic fingers using surface electromyography (EMG) signals. Expert Systems with Applications, vol. 39, no. 12, pp. 10731-10738, 2012.

12. Phinyomark A., Phukpattaranont P., Limsakul C. Feature reduction and selection for EMG signal classification. Expert Systems with Applications, vol. 39, no. 8, pp. 7420-7431, 2012.

13. Zheng N., Li Y., Zhang W., Du M. User-independent EMG gesture recognition method based on adaptive learning. Frontiers in Neuroscience, vol. 16, Art. 847180, 2022. DOI: 10.3389/fnins.2022.847180.

14. Zheng N., Li Y., Zhang W., Li J. User-independent EMG gesture recognition based on task-specific muscle synergy. Chinese Journal of Scientific Instrument, vol. 42, no. 9, 2021.

15. Krasoulis A., Kyranou I., Erden M. S., Nazarpour K., Vijayakumar S. Improved prosthetic hand control with concurrent use of myoelectric and inertial measurements. JNER, vol. 14, Art. 71, 2017.

16. Jaramillo-Yanez A., Benalcazar M. E., Mena-Maldonado E. Real-time hand gesture recognition using surface electromyography and machine learning: a systematic literature review. Sensors, vol. 20, no. 9, Art. 2467, 2020.

17. Cote-Allard U., Fall C. L., Drouin A. et al. Deep learning for electromyographic hand gesture signal classification using transfer learning. IEEE TNSRE, vol. 27, no. 4, pp. 760-771, 2019.

18. Pizzolato S., Tagliapietra L., Cognolato M. et al. Comparison of six electromyography acquisition setups on hand movement classification tasks. PLOS ONE, vol. 12, no. 10, e0186132, 2017.

19. Sun J. et al. Gesture recognition based on the combination of GMM and AdaBoost using sEMG. Proc. IMechE Part H, 2019.

20. Tresch M. C., Cheung V. C. K., d'Avella A. Matrix factorization algorithms for the identification of muscle synergies: evaluation on simulated and experimental data sets. Journal of Neurophysiology, vol. 95, no. 4, pp. 2199-2212, 2006.
