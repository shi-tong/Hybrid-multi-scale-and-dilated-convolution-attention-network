import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import scipy.io as io
sys.stdout.reconfigure(encoding='utf-8')
# Data-set
gear_type = ['broken', 'healthy', 'missing_tooth', 'root_crack', 'wear']
gear_file = ['1', '2']
# File path
file_path = "./WindTurbine/WTPG"
def read_file(gear_type = 'broken', gear_file = '1'):
    file_folder = os.path.join(file_path, gear_type+'/'+gear_file)
    file_list = []
    for sub_file in os.listdir(file_folder):
        if os.path.isfile(os.path.join(file_folder, sub_file)):
            file_list.append(os.path.join(file_folder, sub_file))
    return np.array(file_list)

def read_data(data_path, drop_label = [2, 3], max_length = None) -> np.ndarray:
    data_dict = io.loadmat(data_path)
    if max_length is not None:
        data = np.array(data_dict['Data'])[:max_length] # truncation if needed
    else:
        data = np.array(data_dict['Data'])
    data_clean = np.delete(data, drop_label, axis=1)
    return data_clean

# Take the first file of each data set file '1'
examples = [read_file(item, gear_file[0])[0] for item in gear_type]

# Pre-process
class Data_preprocess:
    def __init__(self, data_path):
        self.data_path = data_path # data path
        self.labels = [0, 1, 2, 3, 4]
        self.window_size = 512
        self.jump_step = 512
        self.test_ratio = 0.3 # test ratio
        self.valid_ratio = 0.125 # valid sample = (1 - test_ratio)*valid_ratio
        self.SNR = None # if don't need noise, set SNR = None
        self.scale = StandardScaler()
        # Small sample
        self.is_small_sample = False # if need small sample test, set it ture
        self.small_sample_ratio = [0.05, 0.06, 0.07, 0.08, 0.09] # small sample ratio
        self.small_sample_level = ['level_1', 'level_2', 'level_3', 'level_4', 'level_5']
        self.small_sample_path = './WindTurbine/Small_sample' # save path
    
    def add_gaussian_noise(self, X, snr_db):
        # signal power
        signal_power = np.mean(np.square(X))
        # noise power
        noise_power = signal_power / (10 ** (snr_db / 10))
        # generate noise
        noise = np.random.randn(*X.shape) * np.sqrt(noise_power)
        # add noise
        X_noisy = X + noise
        return X_noisy
    
    def SlideWindowSample(self, data, label, step, window_size):
        T, _ = data.shape
        # slide window
        move_times = (T - window_size) // step + 1
        if (T - window_size) % step != 0:
            # if can not be completely sampled
            left_length = (T - window_size) % step
            padding_length = window_size - left_length
            padding_data = np.zeros((padding_length, data.shape[1]))
            data = np.vstack((data, padding_data))
            move_times = move_times + 1
        sample_data = []
        labels = []
        for j in range(move_times):
            begin = j*step
            end = begin + window_size
            window_data = np.array(data[begin:end])
            sample_data.append(window_data)
            labels.append(label)
        return sample_data, labels
        
    def data_to_train_test(self):
        data_list_train = []
        data_list_test = []
        labels_train = []
        labels_test = []
        for i, label in enumerate(self.labels):
            data = read_data(self.data_path[i], max_length=150000)
            # normalization
            data = self.scale.fit_transform(data)
            # add noise
            if self.SNR is None:
                pass
            else:
                data = self.add_gaussian_noise(data, self.SNR)
            T, _ = data.shape
            # slide window
            move_times = (T - self.window_size) // self.jump_step + 1
            if (T - self.window_size) % self.jump_step != 0:
                # if can not be completely sampled
                left_length = (T - self.window_size) % self.jump_step
                padding_length = self.window_size - left_length
                padding_data = np.zeros((padding_length, data.shape[1]))
                data = np.vstack((data, padding_data))
                move_times = move_times + 1
            
            # Divided into training set and test set
            test_length = int(self.test_ratio*data.shape[0])
            test_data = data[:test_length]
            train_data = data[test_length:]
            
            sample_test_data, sample_test_label = self.SlideWindowSample(test_data, label, self.jump_step, self.window_size)
            sample_train_data, sample_train_label = self.SlideWindowSample(train_data, label, self.jump_step, self.window_size)
            
            data_list_train.append(sample_train_data)
            data_list_test.append(sample_test_data)
            labels_train.append(sample_train_label)
            labels_test.append(sample_test_label)

        train = np.concatenate(data_list_train, axis=0)
        train_label = np.concatenate(labels_train, axis=0)
        test = np.concatenate(data_list_test, axis=0)
        test_label = np.concatenate(labels_test, axis=0)
        # only shuffle train data-set
        perm = np.random.permutation(train.shape[0])
        train = train[perm]
        train_label = train_label[perm]
        # split valid data-set
        train_new, valid, train_label_new, valid_label = train_test_split(
            train, train_label, test_size=self.valid_ratio, random_state=42, shuffle=False)
        
        # small sample test
        if self.is_small_sample:
            for i, level in enumerate(self.small_sample_level):
                path = os.path.join(self.small_sample_path, level)
                if not os.path.exists(path):
                    os.makedirs(path)
                train_new_small, _, train_label_new_small, _ = train_test_split(
                    train_new, train_label_new, test_size=1 - self.small_sample_ratio[i],stratify=train_label_new, random_state=42, shuffle=True)
                print("Train set:", train_new_small.shape)
                print("Test set:", test.shape)
                print("Valid set", valid.shape)
                print("Train label:", train_label_new_small.shape)
                print("Valid label", valid_label.shape)
                print("Test label", test_label.shape)
                # print distribution of Train label
                unique_train, counts_train = np.unique(train_label_new_small, return_counts=True)
                print("Train distribution:", dict(zip(unique_train, counts_train)))
                # print distribution of Valid label
                unique_valid, counts_valid = np.unique(valid_label, return_counts=True)
                print("Valid distribution:", dict(zip(unique_valid, counts_valid)))
                # print distribution of Test label
                unique_test, counts_test = np.unique(test_label, return_counts=True)
                print("Test distribution:", dict(zip(unique_test, counts_test)))
                np.save(os.path.join(path,'train.npy'), train_new_small)
                np.save(os.path.join(path,'train_label.npy'), train_label_new_small)
                np.save(os.path.join(path,'test.npy'), test)
                np.save(os.path.join(path,'test_label.npy'), test_label)
                np.save(os.path.join(path,'valid.npy'), valid)
                np.save(os.path.join(path,'valid_label.npy'), valid_label)
        else:
            print("Train set:", train_new.shape)
            print("Test set:", test.shape)
            print("Valid set", valid.shape)
            print("Train label:", train_label_new.shape)
            print("Valid label", valid_label.shape)
            print("Test label", test_label.shape)
            np.save('./WindTurbine/npy/train.npy', train_new)
            np.save('./WindTurbine/npy/train_label.npy', train_label_new)
            np.save('./WindTurbine/npy/test.npy', test)
            np.save('./WindTurbine/npy/test_label.npy', test_label)
            np.save('./WindTurbine/npy/valid.npy', valid)
            np.save('./WindTurbine/npy/valid_label.npy', valid_label)
        
        return train_new, test, valid, train_label_new, valid_label, test_label
        

Mat = Data_preprocess(examples)
train, test, valid, train_label, valid_label, test_label = Mat.data_to_train_test()
if not Mat.is_small_sample:
    # print distribution of Train label
    unique_train, counts_train = np.unique(train_label, return_counts=True)
    print("Train label:", dict(zip(unique_train, counts_train)))

    # print distribution of Valid label
    unique_valid, counts_valid = np.unique(valid_label, return_counts=True)
    print("Valid label:", dict(zip(unique_valid, counts_valid)))

    # print distribution of Test label
    unique_test, counts_test = np.unique(test_label, return_counts=True)
    print("Test label:", dict(zip(unique_test, counts_test)))