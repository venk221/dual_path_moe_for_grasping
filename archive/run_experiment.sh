# python3 eval_expert.py 'GGCNND_Cornell,GGCNND_Jacquard,GGCNNRGB_Cornell,GGCNNRGB_Jacquard,GRCNN_Cornell,GRCNN_Jacquard,GPNN_Cornell,GPNN_Jacquard' Cornell ./data/experts/Cornell 
python3 eval_expert.py 'GGCNND_Cornell,GGCNND_Jacquard,GGCNNRGB_Cornell,GGCNNRGB_Jacquard,GRCNN_Cornell,GRCNN_Jacquard,GPNN_Cornell,GPNN_Jacquard' Jacquard ./data/experts/Jacquard --end 0.2
# python3 train_ensemble.py --out-dir ./data/ensemble/Cornell --dataset-path ./data/experts/Cornell --epochs 20
python3 train_ensemble.py --out-dir ./data/ensemble/Jacquard --dataset-path ./data/experts/Jacquard --epochs 20


