
## Getting Started
### Install Conda and venv
- Install conda from [here](https://docs.conda.io/projects/conda/en/latest/user-guide/install/linux.html) if you haven't already!
- `sudo apt install virtualenv`

### Setup all the environments (yes, its that easy :P)
`sh ./setup.sh`

### Downloading the datasets
- We will be using the **Cornell** and **Jacquard** datasets for this project
- Both are present on MerLab's network drive (). 
- P.S. - If you are using the original Cornell dataset, **make sure to remove the "Background" folder**

### Setting up the config file
- In the config.yaml file, update the dir to point to the respective datasets on your laptop. 
- For example, I you have extracted the Cornell dataset in the home/data folder, use `/home/vinayak/data/Cornell`

### Evaluating the experts

> python3 eval_expert_alt.py [-h] [--start START] [--end END] experts dataset out_dir

`python3 eval_expert.py 'GGCNND_Cornell,GGCNNRGB_Cornell,GRCNN_Cornell' Cornell ./data/experts/
`
Do this for all the experts you want to evaluate

### Training ensemble

> usage: train_ensemble.py [-h] [--network NETWORK] [--input-size INPUT_SIZE] [--use-dropout USE_DROPOUT] [--dropout-prob DROPOUT_PROB] [--iou-threshold IOU_THRESHOLD] --out-dir OUT_DIR --dataset-path
                         DATASET_PATH [--split SPLIT] [--ds-shuffle] [--ds-rotate DS_ROTATE] [--num-workers NUM_WORKERS] [--batch-size BATCH_SIZE] [--epochs EPOCHS] [--batches-per-epoch BATCHES_PER_EPOCH]
                         [--optim OPTIM] [--val-batches VAL_BATCHES] [--num-grasps NUM_GRASPS] [--num-samples NUM_SAMPLES] [--description DESCRIPTION] [--logdir LOGDIR] [--vis] [--cpu]
                         [--random-seed RANDOM_SEED]


`python3 train_ensemble.py ./data/ensemble ./data/experts`

`python train_main/train.py \
    --model CBAMEnsemble \
    --net_type ensemble \
    --dataset_path /path/to/your/jacquard_dataset \
    --n_folds 5 \
    --n_trials_per_fold 10 \
    --log_base_dir ./logs \
    --out_dir ./output`

### Evaluating ensemble

> usage: eval_ensemble.py [-h] [--start START] [--end END] [--iou IOU] dir net


`python3 eval_ensemble.py ./data/experts/ ./data/ensemble/epoch_02_iou_0.89`

# -------------------OLD-------------------
# Ensemble Learning
This is the ensemble learning project for improving planar grasp quality estimation.
The repository contains all necessary experts and dataset processing code to evaluate/train experts/ensembles
Configuration for the project is found in the `config.yaml` file.  To get started, see the **Getting Started** section.  For more information, start at the **Project Structure** section, and go into subsections as needed.
## Getting Started
To start, we must first download all required datasets.  See the **Datasets** subsection under **Project Structure** for a list of supported datasets.

After downloading and extracting the datasets needed, update the `config.yaml` file to point to the locations of those datasets (Datasets that have not been downloaded can be removed/commented out) and pre-trained **Experts**.  The `Combined` Dataset is a special one which is created by a script (**eval_expert**) and contains all the other datasets.  See the **Datasets** section for more details.

With the datasets downloaded, the experts must now be setup.  First, create virtual environments under each expert directory (e.g. `Generative`) under the name `env` (**setup_envs.sh**) and install all required packages for that expert there.  For an example of what the command used to run each expert looks like, refer to the `config.yaml` file, under the `cmd` item for each expert.

After the above has been done, experts can now be evaluated.  The `eval_expert.py` script evaluates a given expert on a given dataset, and the results are output according to the `out_dir` in the `config.yaml`.  Running the script is simple: `python3 eval_expert.py {EXPERT} {DATASET}`, example: `python3 eval_expert.py GGCNND Cornell`.

## Project Structure
The project is divided into three main folders:
1. Datasets
2. Ensembles
3. Experts
### Datasets
The datasets directory does not necessarily contain the datasets themselves.  It contains the python files needed to load and obtain data from those datasets.  The python files are named after the dataset they load (e.g. `cornell.py`, `jacquard.py`, etc...).  The files load the dataset and provide output in a common format that is the same across all datasets.  These files are `pytorch` Datasets, and inherit from the Dataset defined in `grasp_dataset.py`.

The currently supported datasets are:
1. **Cornell Grasping Dataset**
2. **Jacquard Dataset**

The `grasp_dataset.py` file defines a base class that the other dataset files inherit from.  The base class allows for implementation of cropping of images into common output sizes, normalization of images, rotations and scalings (not implemented yet) and other transformations on the base input data.  This allows the base classes to focus purely on loading in the data from disk into a standard format, as the previous methods are the same across datasets.

The combined dataset is a dataset created by combining the data of all the existing supported datasets (the ones listed in the `config.yaml` file other than `Combined`).  To combine the datasets into a single unified dataset for training/testing, run the `eval_expert.py` script, which will combine all datasets listed in the `config.yaml` into the `Combined` dataset and place the output accordingly. 
<!-- The format of the Combined dataset can be found in the `Media/ProposedDataset.png` file -->

The way a dataset is loaded is simple.  Each file in the dataset directory defines a `Dataset` object, as described above.  These files are loaded based on the `py` item in the `config.yaml` file, under `datasets`.  This lets scripts know where the python file for loading in that specific dataset exists, and they can use that to load in the correct `Dataset` object.

To visualize any dataset item/file, the `vis.py` script can be used.  Provided a dataset and either a filename or id, it can display the item for visualization and debugging.
### Ensembles
Evaluating ensembles has not yet been automated, but a reference ensemble has been created.  In the `Ensembles` folder, a list of ensembles may be found.  Currently, only the `Averaging` and **`FullyGenerative`** Ensemble works.

To run it, you may pass the `--help` argument to obtain an explanation of its input.  All arguments are required.  The experts passed in through the `--expert_dirs` argument is a colon (:) separated list of directories where the expert outputs exist (these obtained after evaluation)
### Experts
The experts directory contains each individual expert that can be evaluated or trained on any of the above datasets.  Some experts may share the same directory (e.g. Same model but different training).  Each expert is self-contained in that it may have it's own virtual environment through which it runs.  The environment for each expert is in the `env` folder under that expert's folder (e.g. `Experts/Generative/env/...`).

Each expert's source code has been modified to accept the data from any of the datasets described above, and load in the data by appending the Datasets folder to the system path and importing the chosen dataset.  For more details, see `eval_expert.py`.  The `eval_expert.py` script, in fact, is the primary script for evaluating experts on a given dataset.  It runs the appropriate command found in the expert's `cmd` item in the `config.yaml` file.  Each `cmd` MUST have five `{}` placeholders to be filled in by the code, containing, in order:

1. Dataset Name
2. Dataset Path
3. Start of split
4. End of split
5. Output Directory

As the experts do not read the `config.yaml` file directly, these details must be passed in by the `eval_expert.py` script.

The output of each expert is after evaluation is placed in the `out_dir` in the `config.yaml` file, and for now that directory contains a simple `results.npy` file, which is a correct/incorrect binary value on each input it was given.  For future ensembling and training, expert output will be more detailed.  It is important to keep all expert output uniform, as the ensemble networks should be as expert-agnostic as possible, to allow for easy swapping.

### Running Full Pipeline
After completing the steps you can easily run the `run_full_pipeline` to run the evaluation diversity and training at the same time, just before running the script make sure that you have checked the config file and that the file has access to the directories. Running the script is simple: `python3 run_full_pipeline.py --expert_names {EXPERTS} --output_dir {RESULT_DIR}`; example: `python3 run_full_pipeline.py  --expert_names ''GGCNND_Cornell','GPNN_Cornell','GPNN_Jacquard'' --output_dir ./run_full`## Getting Started
### Install Conda



# -------------------OLD-------------------
# Ensemble Learning
This is the ensemble learning project for improving planar grasp quality estimation.
The repository contains all necessary experts and dataset processing code to evaluate/train experts/ensembles
Configuration for the project is found in the `config.yaml` file.  To get started, see the **Getting Started** section.  For more information, start at the **Project Structure** section, and go into subsections as needed.
## Getting Started
To start, we must first download all required datasets.  See the **Datasets** subsection under **Project Structure** for a list of supported datasets.

After downloading and extracting the datasets needed, update the `config.yaml` file to point to the locations of those datasets (Datasets that have not been downloaded can be removed/commented out) and pre-trained **Experts**.  The `Combined` Dataset is a special one which is created by a script (**eval_expert**) and contains all the other datasets.  See the **Datasets** section for more details.

With the datasets downloaded, the experts must now be setup.  First, create virtual environments under each expert directory (e.g. `Generative`) under the name `env` (**setup_envs.sh**) and install all required packages for that expert there.  For an example of what the command used to run each expert looks like, refer to the `config.yaml` file, under the `cmd` item for each expert.

After the above has been done, experts can now be evaluated.  The `eval_expert.py` script evaluates a given expert on a given dataset, and the results are output according to the `out_dir` in the `config.yaml`.  Running the script is simple: `python3 eval_expert.py {EXPERT} {DATASET}`, example: `python3 eval_expert.py GGCNND Cornell`.

## Project Structure
The project is divided into three main folders:
1. Datasets
2. Ensembles
3. Experts
### Datasets
The datasets directory does not necessarily contain the datasets themselves.  It contains the python files needed to load and obtain data from those datasets.  The python files are named after the dataset they load (e.g. `cornell.py`, `jacquard.py`, etc...).  The files load the dataset and provide output in a common format that is the same across all datasets.  These files are `pytorch` Datasets, and inherit from the Dataset defined in `grasp_dataset.py`.

The currently supported datasets are:
1. **Cornell Grasping Dataset**
2. **Jacquard Dataset**

The `grasp_dataset.py` file defines a base class that the other dataset files inherit from.  The base class allows for implementation of cropping of images into common output sizes, normalization of images, rotations and scalings (not implemented yet) and other transformations on the base input data.  This allows the base classes to focus purely on loading in the data from disk into a standard format, as the previous methods are the same across datasets.

The combined dataset is a dataset created by combining the data of all the existing supported datasets (the ones listed in the `config.yaml` file other than `Combined`).  To combine the datasets into a single unified dataset for training/testing, run the `eval_expert.py` script, which will combine all datasets listed in the `config.yaml` into the `Combined` dataset and place the output accordingly. 
<!-- The format of the Combined dataset can be found in the `Media/ProposedDataset.png` file -->

The way a dataset is loaded is simple.  Each file in the dataset directory defines a `Dataset` object, as described above.  These files are loaded based on the `py` item in the `config.yaml` file, under `datasets`.  This lets scripts know where the python file for loading in that specific dataset exists, and they can use that to load in the correct `Dataset` object.

To visualize any dataset item/file, the `vis.py` script can be used.  Provided a dataset and either a filename or id, it can display the item for visualization and debugging.
### Ensembles
Evaluating ensembles has not yet been automated, but a reference ensemble has been created.  In the `Ensembles` folder, a list of ensembles may be found.  Currently, only the `Averaging` and **`FullyGenerative`** Ensemble works.

To run it, you may pass the `--help` argument to obtain an explanation of its input.  All arguments are required.  The experts passed in through the `--expert_dirs` argument is a colon (:) separated list of directories where the expert outputs exist (these obtained after evaluation)
### Experts
The experts directory contains each individual expert that can be evaluated or trained on any of the above datasets.  Some experts may share the same directory (e.g. Same model but different training).  Each expert is self-contained in that it may have it's own virtual environment through which it runs.  The environment for each expert is in the `env` folder under that expert's folder (e.g. `Experts/Generative/env/...`).

Each expert's source code has been modified to accept the data from any of the datasets described above, and load in the data by appending the Datasets folder to the system path and importing the chosen dataset.  For more details, see `eval_expert.py`.  The `eval_expert.py` script, in fact, is the primary script for evaluating experts on a given dataset.  It runs the appropriate command found in the expert's `cmd` item in the `config.yaml` file.  Each `cmd` MUST have five `{}` placeholders to be filled in by the code, containing, in order:

1. Dataset Name
2. Dataset Path
3. Start of split
4. End of split
5. Output Directory

As the experts do not read the `config.yaml` file directly, these details must be passed in by the `eval_expert.py` script.

The output of each expert is after evaluation is placed in the `out_dir` in the `config.yaml` file, and for now that directory contains a simple `results.npy` file, which is a correct/incorrect binary value on each input it was given.  For future ensembling and training, expert output will be more detailed.  It is important to keep all expert output uniform, as the ensemble networks should be as expert-agnostic as possible, to allow for easy swapping.

### Running Full Pipeline
After completing the steps you can easily run the `run_full_pipeline` to run the evaluation diversity and training at the same time, just before running the script make sure that you have checked the config file and that the file has access to the directories. Running the script is simple: `python3 run_full_pipeline.py --expert_names {EXPERTS} --output_dir {RESULT_DIR}`; example: `python3 run_full_pipeline.py  --expert_names ''GGCNND_Cornell','GPNN_Cornell','GPNN_Jacquard'' --output_dir ./run_full`# ensemble_learning
# ensemble_learning
# ensemble_learning
# dual_path_moe
# dual_path_moe_for_grasping
