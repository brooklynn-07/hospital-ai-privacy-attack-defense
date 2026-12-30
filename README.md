
@'
# Hospital AI Privacy: Model Inversion Attacks and Defences

## Overview

This project explores privacy risks in machine learning models used in healthcare.

It investigates whether an attacker with limited access to a trained hospital-related machine learning model can infer sensitive information about its training data.

The project implements and evaluates model inversion attacks and examines a confidence-based defence mechanism.

## Research Objectives

- Understand privacy vulnerabilities in healthcare machine learning.
- Implement black-box model inversion attacks.
- Investigate label-only attacks.
- Evaluate the reconstruction of hidden patient-related features.
- Compare attack performance using evaluation metrics.
- Explore confidence-based defence techniques.

## Attack Methodology

### 1. Model Inversion Attack

Attempts to reconstruct hidden features using information obtained from a trained machine learning model.

### 2. Label-Only Attack

Investigates what an attacker can infer when only predicted class labels are accessible, rather than model probabilities.

### 3. Attack Evaluation

Compares reconstructed features against the corresponding actual hidden features using metrics such as Mean Absolute Error (MAE).

## Defence Mechanism

The project explores a confidence-based defence approach to investigate whether restricting or modifying model confidence information can reduce privacy leakage.

## Project Structure

```text
hospital-ai-project/
│
├── data/                  # Private datasets (not uploaded)
├── results/               # Experimental outputs (not uploaded)
│
├── src/
│   ├── preprocess.py
│   ├── split_data.py
│   ├── train_model.py
│   ├── evaluate_baseline.py
│   ├── prepare_inversion_data.py
│   ├── attack_preprocess.py
│   ├── model_inversion_attack.py
│   ├── label_only_attack.py
│   ├── confidence_defense.py
│   ├── evaluate_reconstruction.py
│   ├── compare_attacks.py
│   └── visualize_results.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Additional experiment and diagnostic scripts are also included in `src/`.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Machine Learning
- Privacy-Preserving Machine Learning
- Model Inversion Attacks

## Dataset

The experiments use the Diabetes 130-US Hospitals dataset, covering hospital encounters from 1999 to 2008.

The dataset is used for research and educational experimentation.

Raw datasets and derived patient-level information are intentionally excluded from this public repository.

## Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd hospital-ai-project
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Experimental Evaluation

The project evaluates privacy leakage through:

- Reconstruction error.
- Mean Absolute Error (MAE).
- Comparison between model inversion and label-only attacks.
- Analysis of hidden feature reconstruction.
- Evaluation of confidence-based defence.

Experimental outputs are generated locally and are not included in this repository.

## Privacy and Ethical Considerations

Healthcare data is highly sensitive.

This project is intended strictly for educational and research purposes.

- No real hospital systems are targeted.
- No unauthorized access is performed.
- Patient-level datasets and experimental reconstruction outputs are excluded from the public repository.
- Results should not be interpreted as evidence of a successful attack against a deployed hospital system.

## Future Improvements

- Investigate additional privacy-preserving techniques.
- Compare different attack strategies.
- Improve reconstruction accuracy evaluation.
- Explore differential privacy and other privacy-enhancing mechanisms.
- Evaluate defence effectiveness under different attack settings.

## Author

Developed as a cybersecurity and machine learning research project focused on healthcare data privacy.

---

**Keywords:** Healthcare AI, Cybersecurity, Model Inversion, Privacy Attacks, Label-Only Attack, Machine Learning Security, Data Privacy.
'@ | Set-Content -Encoding UTF8 README.md