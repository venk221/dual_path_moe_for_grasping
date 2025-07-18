#!/bin/bash

echo "===Setting up local env==="
python3 -m venv env
env/bin/pip install -r requirements.txt

echo "===Setting up Experts==="
echo "Setting up generative env"
python3 -m venv Experts/Generative/env
Experts/Generative/env/bin/pip install -r Experts/Generative/requirements.txt
echo "Setting up residual env"
python3 -m venv Experts/Residual/env
Experts/Residual/env/bin/pip install -r Experts/Residual/requirements.txt

echo "===Setting up Ensembles==="
python3 -m venv Ensembles/env
Ensembles/env/bin/pip install -r Ensembles/requirements.txt

echo "===All done==="