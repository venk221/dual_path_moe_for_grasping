#!/bin/bash

# echo "--Setting up conda environment--"
# conda create -n "ensemble_learning" python=3.8.20
# conda activate ensemble_learning
# echo "--Installing repo requirements--"
# pip install -r requirements.txt

# echo "--Installing Expert requiremetns--"
# cd ./Experts/Generative
# virtualenv env
# source env/bin/activate
# pip install -r requirements.txt
# deactivate
# cd ..

# cd ./Residual
# virtualenv env
# source env/bin/activate
# pip install -r requirements.txt
# deactivate
# cd ../../

echo "--Installing Ensemble requirements--"
cd ./Ensembles
python3.8 -m venv "env"
source env/bin/activate
pip install -r requirements_UP01.txt
deactivate
cd ..

# cd ../../
# mkdir data
# cd data
# mkdir experts
# cd experts
# touch experts.txt
# cd ../../

echo "You're all set!"
