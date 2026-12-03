#  G2Contra: Graph-Guided Correlation Tuning for Retrieval-Augmented Time Series Forecasting
AAAI 2027

## Prerequisites

Ensure you are using Python >= 3.8 and install the necessary dependencies in the requirements.txt

## Prepare Datastes

Begin by downloading the required datasets. All datasets are conveniently available at [URL](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link). We thank all iTransformer authors who provide the dataset URL. Create a separate folder named `./data` and neatly organize all the csv files as shown below:
```
data
└── chronos_2_cache (file folder)
└── retrieval_0121 (file folder)
└── sundial_cache (file folder) 
└── timer_cache (file folder) 
└── PEMS
└── electricity.csv
└── ETTh1.csv
└── ETTh2.csv
└── ETTm1.csv
└── ETTm2.csv
└── exchange_rate.csv
└── solar_AL.txt
└── traffic.csv
└── weather.csv
```
## Generate Foundation Prior from the pre-trained foundation models
Step1: download models and the corresponding weights:[Sundial](https://huggingface.co/thuml/sundial-base-128m) & [Timer](https://huggingface.co/thuml/timer-base-84m)

Step2: run generate_sundial_cache.py and generate_Timer_cache.py

you can also download our generated data from [URL](https://drive.google.com/file/d/1wBdjrli2d_MmJIlSHFsXnLkf53n9_MR6/view?usp=drive_link)

## Training

All scripts are located in `./scripts`. For instance, to train or test a model using the ETTh1 dataset with an input length of 96, simply run:

```shell
bash ./scripts/ETTh1.sh
```

After training:

- Your trained model will be safely stored in `./checkpoints`.


## Acknowledgement
Special thanks to the following repositories for their invaluable code and datasets:


- [iTransformer](https://github.com/thuml/iTransformer)
- [Sundial](https://github.com/thuml/Sundial)
- [Timer](https://github.com/thuml/Large-Time-Series-Model)
- [Chronos2](https://github.com/amazon-science/chronos-forecasting)


