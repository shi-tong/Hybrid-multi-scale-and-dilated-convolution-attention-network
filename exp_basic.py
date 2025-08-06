import os
import torch
import numpy as np
from Model import CNN, MCAN, MCNN_LSTM, BiLSTM, ResNet, WDCNN

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            "CNN":CNN,
            'Ours':MCAN,
            'BiLSTM':BiLSTM,
            'ResNet':ResNet,
            'WDCNN':WDCNN,
            'MCNN_LSTM':MCNN_LSTM
        }

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu)
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass


def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf 
        self.delta = delta

    def __call__(self, val_loss, model, path):
        if self.best_score is None:
            self.best_score = val_loss
            self.save_checkpoint(val_loss, model, path)
        elif val_loss > self.best_score - self.delta:  
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss