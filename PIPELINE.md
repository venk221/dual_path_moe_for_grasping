# Pipeline Explanation

## Datasets
Datasets are composed of a large amount of objects and data that can be used to train a grasping neural network.
Each object in a dataset has the following pieces of information:
 1. _RGB Images_ These are regular color images taken of that object
 2. _Depth Images_ These are images taken where each pixel represents how far away that point is from the camera
 3. _Grasp Rectangles_ These are a collection of rectangles that represent good places for how and where to grasp this object

The datasets can vary in how they are stored on disk, and may or may not contain all of the above information.

For this repository, we support the Cornell and Jacquard datasets.
Those datasets contain all of the above information.
Those datasets are represented in the config file under the `datasets` label.
Primarily, the `dir` key under each dataset contains a filepath to its stored location on disk.
That can be changed if the dataset is located somewhere else.

Datasets are loaded by a specific file in the `Datasets` folder.
The `cornell.py` file loads the Cornell dataset, while the `jacquard.py` file loads the Jacquard dataset.
Those files allow you to retrieve all the above object information from the dataset in a uniform and simple way.
All they need is a path to the dataset and they can make all of the information available by indexing them (`dataset[index]`)

## Experts
An expert is a neural network that is evaluated against one of the above datasets.
Each expert is expected to take in some input containing information on an object, and produce some output that can help in grasping that object.

The experts in this repository take different input data from the above datasets.
Some, like GGCNND, take depth images only.
Others, like GGCNNRGB, take color images only.
Some take both.

The output of each expert usually varies as well, however all experts in this repository are generative experts.
This means they all have the sample output
 1. An image of size 300x300 where each pixel represents how good a grasp at that location is
 2. An image of size 300x300 where each pixel represents the depth of the grasp at that location
 3. An image of size 300x300 where each pixel represents the angle of the grasp at that location
 
Each expert is listed under the `experts` key in the config file.
The experts themselves are stored under the `Experts` folder, and each have their own virtual environment called `env`.
The config file describes several expert properties, but most important of which is the `out_dir`.
That property mentions where this expert outputs its data, and is used by ensembles for combining.
The output of the experts is a set of 3 x dataset_size images, corresponding to 3 images per input, where the images are as described above.  

Running an expert is as simple as running `python eval_expert.py {EXPERT_NAME} {DATASET}`.
`{EXPERT_NAME}` is the name of the expert that should be run, as written in the config file.
`{DATASET}` is the dataset we want to evaluate this expert over, again as written in the config file.

## Ensembles
Ensembles are a layer above experts.
They combine the output of multiple individual experts to produce (hopefully) better results.
The way ensembles can combine expert output is practically limitless, and is the main point of this work.

Each ensemble is listed under the `ensembles` key in the config file.
Ensembles require a different set of arguments to run compared to experts.
For starters, ensembles require you to have already run some experts and produced output.
If you can find the output of the expert in the directory listed in the expert's config entry, then that expert can be ensembled.

So, to run an ensemble, first evaluate all the experts whose results are required and will be ensembled on the same dataset.
Afterwards, you can just run the command `python3 eval_ensemble.py {ENSEMBLE} {DATASET}`.
`{ENSEMBLE}` is the ensemble that will be evaluated as written in the config file.
`{DATASET}` is the dataset that ensemble will be evaluated against, as written in the config file.
NOTE: That dataset should match the one the experts were evaluated against.
You cannot ensemble results of exeprts evaluated on different datasets!
An optional argument, `--experts {EXPERTS}` can be passed to tell it what experts to ensemble.
`{EXPERTS}` is a colon-separate list of experts as written in the config file (e.g. `--experts GGCNND_Cornell:GGCNNRGB_Cornell`)