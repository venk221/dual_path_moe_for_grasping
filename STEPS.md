1. Download cornell dataset
2. Setup virtual environment
  `python3 -m venv env`
  source env/bin/activate
  pip install -r requirements.txt
3. Install cpu pytorch
  pip install torch torchvision torchaudio
4. Change config_alt.yaml's Cornell dataset dir
  Point it to where it was downloaded
5. python3 eval_expert_alt EXPERT_A,EXPERT_B... Cornell /path/to/output
6. python3 diversity_calc_alt.py /path/to/output --iou IOU