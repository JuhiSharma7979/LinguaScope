#!/usr/bin/env bash
python -m pip install -r requirements.txt
# The trained model ships in outputs/model.joblib. To rebuild everything:
#   python download_sources.py && python get_data.py && python train.py && python evaluate.py
streamlit run app.py
