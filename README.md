# Instructions for the MCAN Model

## Step 1 : Download Source Data  

from Github URL https://github.com/Liudd-BJUT/WT-planetary-gearbox-dataset 

## Step 2 : Data preprocessing-precess.py 

1. '. / WindTurbine / WTPG ' is the address where the source data is stored and the downloaded data is stored. The user can change the address by himself or herself. 
2. small-sample-path = '. / WindTurbine / Small _ sample ' is the address where the small sample data is stored for the small sample experiment, and the user can change the address by himself / herself at the root of the individual project 
3. / WindTurbine / npy / train.npy or. / WindTurbine / npy / test.npy... , the preprocessed data is saved as the address of npy file, and the user can change the address by himself.

## Step 3 : Run and train the model -- run.py 

1. -checkpoints : is the address where the model stores weights 
2. -is-training : When training the model, set it to True 
3. -small-sample-test : When conducting small sample experiments, set it to True. Note that when conducting a small sample experiment, please preprocess in presss.py first, as described below.

**Option step 1 : small sample pretreatment-precess.py** 

1. is-small-sample = False When conducting small sample experiments, please first set it to True so that small sample data can be generated 
2. small-sample-ratio is the number of small samples, the user can adjust the ratio. 

**Option step 2 : Noise experiment - precess.py** 

1. SNR is an adjustable noise decibels. Note that when performing a separate noise experiment, set is-small-sample = False 

**Option step 3 : small sample + noise experiment-precess.py** 

1. Please set SNR and is-small-sample = True 

**Note : If you need to load weights to test after training, set is-training = False in run.py**