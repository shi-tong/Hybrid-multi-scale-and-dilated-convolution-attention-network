import argparse
import torch
from exp_classification import Exp_Classification
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2025
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='Fault Diagnosis')

    # Task settings
    parser.add_argument('--task_name', type=str, default='classification', help='Fault diagnosis in Wind Turbine')
    parser.add_argument('--is_training', type=bool, default=False, help='status')
    parser.add_argument('--model_id', type=str, default='0', help='model id')
    parser.add_argument('--model', type=str, default='Ours',
                        help='Supported model:[CNN, MCAN, BiLSTM, MCNN_LSTM, WDCNN, ResNet]')
    parser.add_argument('--data_set', type=str, default='WT', help='options: WT')
    parser.add_argument('--is_save_acc_loss', type=bool, default=False, help='whether to save accuracy and loss for ploting when training')
    # small sample test
    parser.add_argument('--small_sample_level', type=str, default='level_1',
                        help='options: level_1, level_2, leel_3, level_4, level_5')
    parser.add_argument('--small_sample_test', type=bool, default=False,
                        help='Using small samples to test or not')

    # model-weight position
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    # Dataloader and Model initial parameters
    parser.add_argument('--seq_len', type=int, default=512, help='input sequence length')
    parser.add_argument('--input_dim', type=int, default=2, help='for initial dimersion')
    parser.add_argument('--num_class', type=int, default=5, help='Number of fault classifications')
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.000035, help='optimizer learning rate')

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    
    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() else False

    print(torch.cuda.is_available())
    
    if args.task_name == 'classification':
        Exp = Exp_Classification
    else:
        raise ValueError("Only support classification task now")

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_T{}'.format(
                args.task_name, 
                args.model_id, #
                args.model,
                args.data_set,
                args.seq_len, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_{}_{}_{}_T{}'.format(
                args.task_name, 
                args.model_id, 
                args.model,
                args.data_set,
                args.seq_len,ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        print("Normal test")
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
