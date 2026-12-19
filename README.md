<div align="center">
  <h1>Uncertainty-Aware Trajectory Prediction</h1>
  <p><strong>A Unified Framework Harnessing Positional and Semantic Uncertainties</strong></p>
  <p>Jintao Sun · Hu Zhang · Gangyi Ding · Zhedong Zheng</p>

  <p>
    <a href="https://arxiv.org/abs/2603.29362"><img alt="arXiv 2603.29362" src="https://img.shields.io/badge/arXiv-2603.29362-b31b1b?style=for-the-badge"></a>
    <a href="docs/getting-started.md#prepare-the-dataset"><img alt="Dataset nuScenes" src="https://img.shields.io/badge/Dataset-nuScenes-167B83?style=for-the-badge"></a>
  </p>

  <p>
    <a href="https://arxiv.org/pdf/2603.29362v1">Paper PDF</a> ·
    <a href="#getting-started">Getting Started</a> ·
    <a href="#main-results">Main Results</a> ·
    <a href="#citation">Citation</a>
  </p>
</div>

---

## 📌 Overview

**UATP** estimates positional and semantic uncertainty in online HD maps and feeds both signals into downstream trajectory predictors.

<p align="center">
  <img src="icmlarch.png" alt="UATP framework for uncertainty-aware online mapping and trajectory prediction" width="96%">
</p>

---

<a name="getting-started"></a>

## 🚀 Getting Started

- [Environment setup](docs/getting-started.md#environment-setup)
- [nuScenes dataset layout and preprocessing](docs/getting-started.md#prepare-the-dataset)
- [MapTR training, evaluation, and export](docs/getting-started.md#train-and-evaluate-the-mapper)
- [Merge maps and trajectories with the UATP adaptor](docs/getting-started.md#merge-maps-and-trajectories)
- [Trajectory training and evaluation](docs/getting-started.md#train-and-evaluate-the-trajectory-predictor)
- [Visualization](docs/getting-started.md#visualize-the-results)

The MapTR dual-head mapper, training configuration, map exporter, and UATP adaptor are available. [MapTR source](maptr/) · [UATP adaptor](adaptor/uatp_adaptor.py) · [Scene file schema](docs/getting-started.md#uatp-scene-file-schema)

---

<a name="main-results"></a>

## 📊 Main Results

The nuScenes benchmark pairs four online HD map estimators with HiVT and DenseTNT. Bold marks the lowest value for each metric within a map group. [Paper Table I](https://arxiv.org/html/2603.29362v1#S4.T1)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Online HD Map</th>
      <th rowspan="2" align="left">Method</th>
      <th colspan="3" align="center">HiVT</th>
      <th colspan="3" align="center">DenseTNT</th>
    </tr>
    <tr>
      <th align="right">minADE ↓</th>
      <th align="right">minFDE ↓</th>
      <th align="right">MR ↓</th>
      <th align="right">minADE ↓</th>
      <th align="right">minFDE ↓</th>
      <th align="right">MR ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="3" align="left">MapTR</th>
      <td>Base</td>
      <td align="right">0.4015</td>
      <td align="right">0.8418</td>
      <td align="right">0.0981</td>
      <td align="right">1.091</td>
      <td align="right">2.058</td>
      <td align="right">0.3543</td>
    </tr>
    <tr>
      <td>Gu et al.</td>
      <td align="right">0.3854</td>
      <td align="right">0.7909</td>
      <td align="right">0.0834</td>
      <td align="right">1.089</td>
      <td align="right">2.006</td>
      <td align="right">0.3499</td>
    </tr>
    <tr>
      <td><strong>UATP</strong></td>
      <td align="right"><strong>0.3660</strong><br><sub>−5%</sub></td>
      <td align="right"><strong>0.7564</strong><br><sub>−5%</sub></td>
      <td align="right"><strong>0.0745</strong><br><sub>−11%</sub></td>
      <td align="right"><strong>0.954</strong><br><sub>−13%</sub></td>
      <td align="right"><strong>1.909</strong><br><sub>−5%</sub></td>
      <td align="right"><strong>0.3429</strong><br><sub>−2%</sub></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="3" align="left">MapTRv2</th>
      <td>Base</td>
      <td align="right">0.4057</td>
      <td align="right">0.8499</td>
      <td align="right">0.0992</td>
      <td align="right">1.214</td>
      <td align="right">2.312</td>
      <td align="right">0.4138</td>
    </tr>
    <tr>
      <td>Gu et al.</td>
      <td align="right">0.3930</td>
      <td align="right">0.8127</td>
      <td align="right">0.0857</td>
      <td align="right">1.262</td>
      <td align="right">2.340</td>
      <td align="right"><strong>0.3912</strong></td>
    </tr>
    <tr>
      <td><strong>UATP</strong></td>
      <td align="right"><strong>0.3697</strong><br><sub>−3%</sub></td>
      <td align="right"><strong>0.7621</strong><br><sub>−6%</sub></td>
      <td align="right"><strong>0.0787</strong><br><sub>−8%</sub></td>
      <td align="right"><strong>1.099</strong><br><sub>−13%</sub></td>
      <td align="right"><strong>2.235</strong><br><sub>−5%</sub></td>
      <td align="right">0.4230<br><sub>+8%</sub></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="3" align="left">MapTRv2-Centerline</th>
      <td>Base</td>
      <td align="right">0.3790</td>
      <td align="right">0.7822</td>
      <td align="right">0.0853</td>
      <td align="right">0.8466</td>
      <td align="right">1.345</td>
      <td align="right">0.1520</td>
    </tr>
    <tr>
      <td>Gu et al.</td>
      <td align="right">0.3727</td>
      <td align="right">0.7492</td>
      <td align="right">0.0726</td>
      <td align="right">0.8135</td>
      <td align="right"><strong>1.311</strong></td>
      <td align="right">0.1593</td>
    </tr>
    <tr>
      <td><strong>UATP</strong></td>
      <td align="right"><strong>0.3427</strong><br><sub>−8%</sub></td>
      <td align="right"><strong>0.6763</strong><br><sub>−10%</sub></td>
      <td align="right"><strong>0.0570</strong><br><sub>−22%</sub></td>
      <td align="right"><strong>0.7419</strong><br><sub>−9%</sub></td>
      <td align="right">1.341<br><sub>+2%</sub></td>
      <td align="right"><strong>0.1506</strong><br><sub>−6%</sub></td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <th rowspan="3" align="left">StreamMapNet</th>
      <td>Base</td>
      <td align="right">0.3972</td>
      <td align="right">0.8186</td>
      <td align="right">0.0926</td>
      <td align="right">0.9492</td>
      <td align="right">1.740</td>
      <td align="right">0.2569</td>
    </tr>
    <tr>
      <td>Gu et al.</td>
      <td align="right">0.3848</td>
      <td align="right">0.7954</td>
      <td align="right">0.0861</td>
      <td align="right">0.9036</td>
      <td align="right">1.645</td>
      <td align="right"><strong>0.2359</strong></td>
    </tr>
    <tr>
      <td><strong>UATP</strong></td>
      <td align="right"><strong>0.3711</strong><br><sub>−7%</sub></td>
      <td align="right"><strong>0.7745</strong><br><sub>−10%</sub></td>
      <td align="right"><strong>0.0796</strong><br><sub>−22%</sub></td>
      <td align="right"><strong>0.8065</strong><br><sub>−11%</sub></td>
      <td align="right"><strong>1.600</strong><br><sub>−3%</sub></td>
      <td align="right">0.2418<br><sub>+2%</sub></td>
    </tr>
  </tbody>
</table>

minADE and minFDE are measured in meters. MR is a fraction. The percentage changes are shown as reported in Table I.

---

<a name="citation"></a>

## 📚 Citation

```bibtex
@misc{sun2026uncertaintyawaretrajectorypredictionunified,
  title         = {Uncertainty-Aware Trajectory Prediction: A Unified Framework Harnessing Positional and Semantic Uncertainties},
  author        = {Sun, Jintao and Zhang, Hu and Ding, Gangyi and Zheng, Zhedong},
  year          = {2026},
  eprint        = {2603.29362},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2603.29362}
}
```

## 🙏 Acknowledgments

UATP builds on the CVPR 2024 work *Producing and Leveraging Online Map Uncertainty in Trajectory Prediction*. [MapUncertaintyPrediction](https://github.com/alfredgu001324/MapUncertaintyPrediction)
