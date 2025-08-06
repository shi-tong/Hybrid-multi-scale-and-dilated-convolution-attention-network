from exp_basic import Exp_Basic, EarlyStopping, cal_accuracy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import os
import time
import warnings
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import classification_report
from torch.utils.data import Dataset, DataLoader
from collections import Counter

warnings.filterwarnings('ignore')

class MyData(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class Exp_Classification(Exp_Basic):
    def __init__(self, args):
        super(Exp_Classification, self).__init__(args)
        self.All_train_loss = []
        self.All_train_acc = []
        self.All_test_loss = []
        self.All_test_acc = []
        # Pint model parameters
        self._paramerers()
        self.print_mes =  False
        if args.data_set == 'WT':
            if args.small_sample_test:
                print("Use small sample")
                small_sample_path = './WindTurbine/Small_sample'
                level_path = os.path.join(small_sample_path, args.small_sample_level)
                # Tese with small samples
                # Data-set
                self.X_train = np.load(os.path.join(level_path,'train.npy')).astype(np.float32)
                self.X_test = np.load(os.path.join(level_path,'test.npy')).astype(np.float32)
                self.X_valid = np.load(os.path.join(level_path,'valid.npy')).astype(np.float32)
                # Label
                self.y_train = np.load(os.path.join(level_path,'train_label.npy')).astype(np.int64)
                self.y_valid = np.load(os.path.join(level_path,'valid_label.npy')).astype(np.int64)
                self.y_test = np.load(os.path.join(level_path,'test_label.npy')).astype(np.int64)
            else:
                print("Use normal sample")
                # Data-set
                self.X_train = np.load("./WindTurbine/npy/train.npy").astype(np.float32)
                self.X_test = np.load("./WindTurbine/npy/test.npy").astype(np.float32)
                self.X_valid = np.load("./WindTurbine/npy/valid.npy").astype(np.float32)
                # Label
                self.y_train = np.load("./WindTurbine/npy/train_label.npy").astype(np.int64)
                self.y_valid = np.load("./WindTurbine/npy/valid_label.npy").astype(np.int64)
                self.y_test = np.load("./WindTurbine/npy/test_label.npy").astype(np.int64)
        else:
            raise ValueError("please check the data_set name")
    
    def print_batch_label_distribution(self, data_loader, data_type="train"):
        print(f"{data_type} batch label distribution:")
        total_labels = []
        for i, (X_batch, y_batch) in enumerate(data_loader):
            total_labels.extend(y_batch.numpy())
        label_count = Counter(total_labels)
        print(dict(label_count))
        print(f"End of {data_type} data\n")
    
    def _build_model(self):
        # model init
        model = self.model_dict[self.args.model].Model(self.args).float()
        return model
    
    def _paramerers(self):
        all_paras = sum(p.numel() for p in self.model.parameters())
        print("Total parameters of the model:", all_paras)
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print("The model can train the parameter quantity:", trainable_params)

    def _get_data(self, flag):
        # create DataLoader
        if flag == 'train':
            data_set = MyData(self.X_train, self.y_train)
            data_loader = DataLoader(data_set, batch_size=self.args.batch_size, shuffle=True, drop_last=True)
        elif flag == 'test':
            data_set = MyData(self.X_test, self.y_test)
            data_loader = DataLoader(data_set, batch_size=self.args.batch_size, shuffle=False, drop_last=True)
        elif flag == 'valid':
            data_set = MyData(self.X_valid, self.y_valid)
            data_loader = DataLoader(data_set, batch_size=self.args.batch_size, shuffle=False, drop_last=True)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        # model_optim = optim.RAdam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    
    def _select_scheduler(self, model_optim):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=30)
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     model_optim, mode='min', factor=0.1, patience=3, verbose=True)
        return scheduler
    
    def _select_criterion(self):
        criterion = nn.CrossEntropyLoss()
        return criterion
    
    def _inf_check(self, outputs):
    # Check output --------------------------
        if torch.isnan(outputs).any():
            print("Outputs have NaN!")
        if torch.isinf(outputs).any():
            print("Outputs have Inf!")
    # -----------------------------------

    def train(self, setting):
        train_data_set, train_loader = self._get_data(flag='train')
        valid_data_set, valid_loader = self._get_data(flag='valid')
        test_data_set, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        scheduler = self._select_scheduler(model_optim)
        # -------------------------->Train<-------------------------- #
        pred = []
        actual = []
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            total_loss = 0

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, label) in enumerate(train_loader):
                '''print parameter'''
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                label = label.to(self.device)

                if self.args.model == 'Ours':
                    outputs, _ = self.model(batch_x)
                else:
                    outputs = self.model(batch_x)
                if i == 0:
                    print("batch_x shape", batch_x.shape)
                    print("label shape", label.shape)
                    print("outputs shape", outputs.shape)
                
                loss = criterion(outputs, label.long())

                total_loss += loss.item()
                # Save results
                pred.append(outputs.detach())
                actual.append(label.detach())
                # total_correct += (outputs.argmax(1) == label).sum().item()

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
                model_optim.step()
            
            avg_train_loss = total_loss / len(train_loader)
            self.All_train_loss.append(avg_train_loss)

            # Calculate training accuracy
            train_pred_res = torch.cat(pred, dim=0)
            train_true_res = torch.cat(actual, dim=0)
            train_predictions = torch.argmax(train_pred_res, dim=1).cpu().numpy()
            train_trues = train_true_res.flatten().cpu().numpy()
            train_accuracy = cal_accuracy(train_predictions, train_trues)

            self.All_train_acc.append(train_accuracy)
        # -------------------------->Valid<-------------------------- #
            # Validation phase
            self.model.eval()
            valid_loss = 0
            valid_pred = []
            valid_actual = []
        
            with torch.no_grad():
                for i, (batch_x, label) in enumerate(valid_loader):
                    batch_x = batch_x.float().to(self.device)
                    label = label.to(self.device)
                    if self.args.model == 'Ours':
                        outputs, attn = self.model(batch_x)
                    else:
                        outputs = self.model(batch_x)
                    loss = criterion(outputs, label.long())
                    valid_loss += loss.item()
                
                    valid_pred.append(outputs.detach())
                    valid_actual.append(label.detach())
        
            # Calculate validation accuracy
            valid_pred_res = torch.cat(valid_pred, dim=0)
            valid_true_res = torch.cat(valid_actual, dim=0)
            valid_predictions = torch.argmax(valid_pred_res, dim=1).cpu().numpy()
            valid_trues = valid_true_res.flatten().cpu().numpy()
            valid_accuracy = cal_accuracy(valid_predictions, valid_trues)

            avg_valid_loss = valid_loss / len(valid_loader)
        
            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            print(f"Epoch [{epoch+1}/{self.args.train_epochs}], Train Loss: {total_loss:.4f}, Train Accuracy: {train_accuracy:.4f}")
            print(f"Validation Loss: {avg_valid_loss:.4f}, Validation Accuracy: {valid_accuracy:.4f}")
            
            # -------------------------->Test<-------------------------- #
            self.model.eval()
            test_pred = []
            test_true = []
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    test_loss = 0
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    # print("X_batch shape", X_batch.shape)
                    if self.args.model == 'Ours':
                        outputs, _ = self.model(X_batch)
                    else:
                        outputs = self.model(X_batch)
                    loss = criterion(outputs, y_batch.long())
                    test_loss += loss.item()
                    # total_correct += (outputs.argmax(1) == y_batch).sum().item()
                    # Save outputs
                    test_pred.append(outputs.detach())
                    test_true.append(y_batch.detach())
            avg_test_loss = test_loss / len(test_loader)
            # Calculate accuracy
            test_pred_res = torch.cat(test_pred, dim=0)
            test_true_res = torch.cat(test_true, dim=0)
            test_predictions = torch.argmax(test_pred_res, dim=1).cpu().numpy()  # (total_samples,) int class index for each sample
            test_trues = test_true_res.flatten().cpu().numpy()
            test_accuracy = cal_accuracy(test_predictions, test_trues)

            self.All_test_loss.append(avg_test_loss)
            self.All_test_acc.append(test_accuracy)
            
            # -------------------------->EarlyStopping<-------------------------- #
            # Use validation loss for early stopping
            early_stopping(avg_valid_loss, self.model, path)
            scheduler.step(avg_valid_loss)  # Also using validation loss for scheduler
            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        # print label distribution after training
        self.print_batch_label_distribution(train_loader, data_type='train')
        self.print_batch_label_distribution(test_loader, data_type='test')
        self.print_batch_label_distribution(valid_loader, data_type='valid')

        return self.model

    def test(self, setting, test=0):
        # save loss and acc
        if self.args.is_save_acc_loss:
            file = './WindTurbine/Temp'
            model_file = os.path.join(file, self.args.model)
            train_loss_path = model_file + '/' + self.args.model + '_loss_train' + '.npy'
            train_acc_path = model_file + '/' + self.args.model + '_acc_train' + '.npy'
            test_loss_path = model_file + '/' + self.args.model + '_loss_test' + '.npy'
            test_acc_path = model_file + '/' + self.args.model + '_acc_test' + '.npy'
            os.makedirs(model_file, exist_ok=True)
            if len(self.All_train_acc) == 0 or len(self.All_test_acc) == 0:
                pass
            else:
                np.save(train_loss_path, np.array(self.All_train_loss))
                np.save(train_acc_path, np.array(self.All_train_acc))
                np.save(test_loss_path, np.array(self.All_test_loss))
                np.save(test_acc_path, np.array(self.All_test_acc))

        test_data_set, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            print(os.path.join('./checkpoints/' + setting, 'checkpoint.pth'))
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))
            
            
        
        criterion = self._select_criterion()
        # Parameters
        self._paramerers()
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        test_pred = []
        test_true = []
        test_pr_softmax = []
        features = []
        attn_weights = []
        samples = []
        view_labels = []
        msc_feaures = []
        mdc_features = []
        atten_features = []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                test_loss = 0
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                # print("X_batch shape", X_batch.shape)
                if self.args.model == 'Ours':
                    outputs, total = self.model(X_batch)
                    attn_weights.append(total[0])
                    # Tsne
                    msc_feaures.append(total[1].detach())
                    mdc_features.append(total[2].detach())
                    atten_features.append(total[3].detach())
                    samples.append(X_batch)
                    view_labels.append(y_batch)
                else:
                    outputs = self.model(X_batch)
                probs_PR = F.softmax(outputs, dim=1)
                feature = self.model.extractor()
                # T-sne Plot
                features.append(feature.detach())
                loss = criterion(outputs, y_batch.long())
                test_loss += loss.item()
                # Save results
                test_pred.append(outputs.detach())
                test_true.append(y_batch.detach())
                test_pr_softmax.append(probs_PR.cpu())

        # Calculate accuracy
        test_pred_res = torch.cat(test_pred, dim=0)
        test_true_res = torch.cat(test_true, dim=0)
        print(test_true_res.shape)
        print(torch.cat(test_pr_softmax, dim=0).shape)
        
        test_predictions = torch.argmax(test_pred_res, dim=1).cpu().numpy()  # (total_samples,) int class index for each sample
        test_trues = test_true_res.flatten().cpu().numpy()
        
        accuracy = cal_accuracy(test_predictions, test_trues)
        print(f"Test accuracy: {accuracy:.4f}")
        print("*------>>Output/n")
        # Print report
        report = classification_report(test_trues, test_predictions, digits=4)
        print(report)
        print("*------>>End/n")

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        print('accuracy:{}'.format(accuracy))
        file_name='result_classification.txt'
        f = open(os.path.join(folder_path,file_name), 'a')
        f.write(setting + "  \n")
        f.write('accuracy:{}'.format(accuracy))
        f.write('\n')
        f.write('\n')
        f.close()
        return accuracy