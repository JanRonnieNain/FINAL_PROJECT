# EDS_[StudentNumber]_[Surname]
### AQU-03: Turbidity vs. Dissolved Oxygen Generation
**Course:** Computer Programming 1 | Academic Year 2026  
**Topic:** Turbidity vs. DO Generation (Aquaculture & Hydrobiology — Pillar 3)  
**Dataset:** Multi-station aquatic IoT sensor telemetry (74,758 records, 3 stations, 12 months)

---

## Project Description

This project implements a fully automated, production-grade Python data engineering pipeline to investigate the relationship between **water turbidity** and **dissolved oxygen (DO) generation** across three aquatic monitoring stations.

The pipeline follows a strict modular OOP architecture with five classes:

| Class | Responsibility |
|---|---|
| `DataIngestor` | Load raw CSV, validate columns, save original |
| `DataCleaner` | Handle nulls, remove duplicates, fix types, apply unique filter |
| `StatisticalAnalyzer` | NumPy-based descriptive stats, correlation, distribution, comparison |
| `Visualizer` | 5 static plots + 2 animations |
| `PipelineOrchestrator` | Wire all stages together |

---

## Repository Structure

```
EDS_[StudentNumber]_[Surname]/
├── main.py                          ← Full Python pipeline
├── requirements.txt                 ← Required libraries
├── README.md                        ← This file
├── data/
│   ├── dataset_original.csv         ← Raw dataset (auto-saved on first run)
│   └── dataset_cleaned.csv          ← Cleaned full dataset
│   └── dataset_station3.csv         ← Unique filter: Station 3 subset
└── outputs/
    ├── fig1_scatter_turbidity_DO.png
    ├── fig2_histogram_turbidity_DO.png
    ├── fig3_boxplot_by_station.png
    ├── fig4_correlation_heatmap.png
    ├── fig5_DO_by_turbidity_bin.png
    ├── anim1_monthly_trend.html      ← Plotly interactive animation
    └── anim2_rolling_DO_station3.gif ← Matplotlib animation
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/[YourUsername]/EDS_[StudentNumber]_[Surname].git
cd EDS_[StudentNumber]_[Surname]
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Place your dataset
Copy your CSV file into the `data/` folder and rename it `dataset_original.csv`:
```bash
cp /path/to/Dataset2222222.csv data/dataset_original.csv
```

### 4. Run the pipeline
```bash
python main.py
```

Or pass a custom path:
```bash
python main.py data/dataset_original.csv
```

### 5. View outputs
- Static plots → `outputs/fig*.png`
- Plotly animation → open `outputs/anim1_monthly_trend.html` in any browser
- Matplotlib GIF → `outputs/anim2_rolling_DO_station3.gif`

---

## Unique Filter

Per project requirements, this study applies a **programmatic unique filter** selecting only **Station 3** records (n = 25,461) as the primary analysis subset.

**Justification:** Station 3 has the highest mean turbidity (39.22 NTU) of all three stations, making it the most analytically informative unit for the AQU-03 turbidity vs. DO research question.

---

## Key Findings

| Metric | Value |
|---|---|
| Pearson r (Turbidity vs DO) | 0.010 (near-zero — not linearly correlated) |
| Mean Turbidity | 31.59 NTU (σ = 11.63) |
| Mean DO | 10.76 mg/L (σ = 5.51) |
| Turbidity Outliers (IQR) | 2,210 records (3.0%) |
| Station 3 Mean Turbidity | 39.22 NTU (highest) |
| Station 3 Mean DO | 11.56 mg/L (highest) |

---

## Libraries Used

- **NumPy** — mandatory statistical computation (mean, std, variance, correlation)
- **pandas** — DataFrame I/O and groupby operations
- **SciPy** — Pearson r p-value, ANOVA, skewness
- **Matplotlib** — static plots + GIF animation
- **Plotly** — interactive animated HTML visualization
- **Pillow** — GIF writer for Matplotlib animation
