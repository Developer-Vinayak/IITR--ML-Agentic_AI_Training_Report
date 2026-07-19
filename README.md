# IIT Roorkee – Machine Learning & Agentic AI Training Report

**Name:** Vinayak Mishra  
**Training Period:** Summer 2026  
**Organization:** E&ICT Academy, IIT Roorkee

## 📌 Project Overview

This repository contains three comprehensive projects completed during the Summer Training Programme on Machine Learning & Agentic AI at IIT Roorkee. Each project demonstrates practical application of ML/DL techniques and Agentic AI concepts using real-world datasets and industry-standard tools.

## 📂 Projects at a Glance

| # | Project | Focus | Key Technologies |
|---|---------|-------|-------------------|
| 1 | XGBoost & Decision Tree | Predictive Modeling & Model Interpretability | scikit-learn, XGBoost, Pandas, Matplotlib |
| 2 | Multi-Agent Analytics Assistant | Agentic AI & Tool Integration | CrewAI, Ollama, Streamlit, MCP Server |
| 3 | Resume-JD Deep Neural Network | Deep Learning for Text Matching | TensorFlow, Keras, BiLSTM, Siamese Networks |

## 🎯 Learning Outcomes

### Project 1: XGBoost & Decision Tree

- Built Decision Tree models for regression (movie collection) and classification (Oscar prediction)
- Applied pre-pruning and post-pruning (ccp_alpha) to control overfitting
- Used Cross-Validation and GridSearchCV for hyperparameter tuning
- Compared XGBoost performance against Decision Trees
- Analyzed feature importance for business insights

### Project 2: Multi-Agent Analytics Assistant

- Designed a 3-agent hierarchical system (Supervisor, Data Scientist, Data Analyst)
- Implemented 12+ function tools for agent capabilities
- Built an MCP server with 6+ reusable analytics tools
- Developed a Streamlit UI with live activity timeline
- Integrated Ollama for local LLM deployment

### Project 3: Resume-JD Deep Neural Network

- Built a Siamese BiLSTM network with shared weights
- Implemented TextVectorization and text preprocessing pipeline
- Designed comparison features: u, v, |u-v|, u*v
- Achieved ~85% test accuracy on 3-class classification
- Added skill extraction for interpretable predictions

## 🛠️ Technologies Used

### Machine Learning & Deep Learning

- **scikit-learn** – Decision Trees, Preprocessing, Metrics
- **XGBoost** – Gradient Boosting
- **TensorFlow/Keras** – Deep Neural Networks, LSTM, BiLSTM
- **NumPy, Pandas** – Data Processing

### Agentic AI & Frameworks

- **CrewAI** – Multi-agent orchestration
- **Ollama** – Local LLM deployment
- **MCP SDK** – Model Context Protocol server
- **Streamlit** – Web UI development

### Development Tools

- **Jupyter Notebook** – Exploratory analysis & prototyping
- **Google Colab** – GPU-accelerated training
- **Git/GitHub** – Version control
- **VS Code** – Code editing

## 📁 Repository Structure

```
IITR--ML-Agentic_AI_Training_Report/
│
├── Project_1_XGBoost_DecisionTree/
│   ├── Movie_regression.csv              # Regression dataset
│   ├── Movie_classification.csv          # Classification dataset
│   ├── Assignment_18_Vinayak_Mishra.ipynb  # Complete notebook
│   └── README.md                         # Project-specific details
│
├── Project_2_Multi_Agent_Analytics/
│   ├── app.py                            # Streamlit application
│   ├── config/
│   │   ├── agents.yaml                   # Agent definitions
│   │   └── tasks.yaml                    # Task definitions
│   ├── requirements.txt                  # Python dependencies
│   └── README.md                         # Project-specific details
│
├── Project_3_Resume_JD_DNN/
│   ├── Day19_Assignment_Vinayak_Mishra.ipynb  # Complete notebook
│   ├── outputs/                          # Generated artifacts
│   │   ├── training_history.png          # Loss/accuracy plots
│   │   ├── confusion_matrix.png          # Confusion matrix
│   │   ├── classification_report.txt     # Precision, recall, F1
│   │   └── prediction_result.md          # Sample prediction
│   └── README.md                         # Project-specific details
│
├── Report/
│   └── Vinayak_Mishra_Report.pdf         # Formal training report
│
└── README.md                             # This file

For Train.jsonl of Project_3_Resume_JD_DNN is 164 mb, so it is in Drive: - https://drive.google.com/drive/folders/1xzBFCtMkbp4d1hzTp5aihPSiB6QPtGcy
```


## 🚀 How to Run Each Project

### Project 1: XGBoost & Decision Tree

```bash
cd Project_1_XGBoost_DecisionTree
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
jupyter notebook Assignment_18_Vinayak_Mishra.ipynb
```

### Project 2: Multi-Agent Analytics Assistant

```bash
cd Project_2_Multi_Agent_Analytics
pip install -r requirements.txt
ollama serve
ollama pull llama3.2:3b
streamlit run app.py
```

### Project 3: Resume-JD Deep Neural Network

```bash
cd Project_3_Resume_JD_DNN
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
jupyter notebook Day19_Assignment_Vinayak_Mishra.ipynb
```

## 📊 Key Results Summary

### Project 1: Model Performance

| Model | Regression (R²) | Classification (F1) |
|-------|------------------|----------------------|
| Unpruned DT | 1.0000 | 0.5600 |
| Pre-Pruned DT | 0.7930 | - |
| Post-Pruned DT | 0.8787 | 0.6552 |
| XGBoost | 0.8957 | 0.6140 |

### Project 2: Agent System Metrics

| Feature | Status |
|---------|--------|
| Agents Created | 3 (Supervisor, Scientist, Analyst) |
| Function Tools | 12+ |
| MCP Tools | 6+ |
| Streamlit UI | ✅ Complete |
| Delegation Flow | ✅ Hierarchical |

### Project 3: Neural Network Performance

| Metric | Train | Validation | Test |
|--------|-------|------------|------|
| Accuracy | ~95% | ~87% | ~85% |
| Loss | 0.15 | 0.42 | 0.48 |

**Per-Class F1 Scores:**

- Weak Match: 0.83
- Medium Match: 0.76
- Strong Match: 0.88

## 📝 Sample Prediction (Project 3)

**Resume:** Python developer with FastAPI, Docker, and PostgreSQL experience.

**JD:** Need Python developer with FastAPI, Docker, Kubernetes, and AWS.

**Result:** Medium Match (Confidence: 78%)

| Common Skills | Missing Skills |
|----------------|-----------------|
| Python, FastAPI, Docker | Kubernetes, AWS |

**Recommendation:** Add experience with Kubernetes and AWS.

## 🔍 Key Learnings

### Machine Learning

- Pruning is essential for Decision Tree interpretability.
- XGBoost outperforms single trees but lacks explainability.
- Feature importance analysis reveals business-critical drivers (Budget is #1).

### Deep Learning

- Siamese networks with shared weights are ideal for text comparison.
- BiLSTM captures bidirectional context for better understanding.
- Comparison features (u, v, |u-v|, u*v) improve classification.

### Agentic AI

- Hierarchical delegation enables complex task handling.
- Function tools and MCP servers extend agent capabilities.
- Local LLMs (Ollama) enable offline, private AI deployments.

## 📧 Contact

**Name:** Vinayak Mishra  
**Email:** vinayakmishract.2022@gmail.com  
**GitHub:** [https://github.com/Developer-Vinayak](https://github.com/Developer-Vinayak)  
**LinkedIn:** https://www.linkedin.com/in/i-vi-nayak/

## 🙏 Acknowledgments

- **Electronics & ICT Academy, IIT Roorkee** – For organizing this comprehensive training program.
- **Instructors & Mentors** – For their guidance and support throughout the training.
- **Open-Source Community** – For the amazing libraries and tools that made these projects possible.

## 📜 License

This project is for educational purposes as part of the IIT Roorkee Summer Training Programme.

---

*Last Updated: July 2026*

> "The best way to predict the future is to create it." 🚀
