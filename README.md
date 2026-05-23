# XSS Attack Detection and Classification

I wanted to see how well machine learning could catch XSS attacks compared to the traditional signature-based systems that attackers have learned to bypass. So I built a detection system from scratch, engineered 67 features from real web traffic, and tested three classifiers against 138,567 samples.

## Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| XGBoost | 99.89% | 99.91% | 99.87% | 99.89% |
| Random Forest | 99.78% | 99.82% | 99.74% | 99.78% |
| SVM | 98.45% | 98.50% | 98.40% | 98.45% |

XGBoost came out on top. It corrects its own mistakes tree by tree which matters most on the harder edge cases sitting right at the boundary between benign and malicious payloads.

## Dataset

138,567 samples covering reflected, stored, DOM-based, and obfuscation-based XSS types:
- Around 70,000 benign samples from legitimate web application logs, Alexa Top 1M, and HTTP Dataset CSIC 2010
- Around 68,567 malicious payloads from CVE, Exploit-DB, and security research forums

The dataset CSV and trained model pkl file are not included due to file size limits.

## Features (67 total)

- Lexical (22): payload length, character entropy, special character frequency
- Syntactic (25): HTML tags like script and img, JS keywords like eval and alert, event handlers like onload and onerror
- Behavioral (12): DOM API calls like document.cookie, remote script sources, function call counts
- Obfuscation (8): hex and Unicode encoding, comment-based obfuscation, string manipulation patterns

The syntactic and obfuscation features ended up being the most important — especially for catching payloads deliberately disguised to look legitimate.

## How to run

pip install scikit-learn xgboost pandas numpy

The notebook walks through the full pipeline from preprocessing through feature extraction to model training and evaluation. You will need to bring your own dataset.

## Why ML over signatures

Traditional firewalls block known patterns. The problem is attackers write new payloads specifically designed to get around them. ML models trained across diverse feature sets can generalize to attack patterns they have not seen before. That adaptability is what makes this approach worth building.

## Author

Anupama Upadhyay
https://github.com/anupama0795
