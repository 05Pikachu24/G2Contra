import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')

def load_rag_index(dataset_obj, flag_name, data_name_prefix, pred_len):
    if not dataset_obj.use_rag:
        return

    # for example: Solar_test_idx.pt or ETTh1_train_idx.pt      {data_name}_{flag}_idx.pt
    idx_file = f"{data_name_prefix}_{flag_name}_idx_{pred_len}.pt"  # todo
    idx_full_path = os.path.join(dataset_obj.retrieval_path, idx_file)

    if os.path.exists(idx_full_path):
        dataset_obj.reference_idx = torch.load(idx_full_path)
        max_db_idx = len(dataset_obj.database) - dataset_obj.seq_len - dataset_obj.pred_len

        # num_clamped = (dataset_obj.reference_idx > max_db_idx).sum().item()
        # if num_clamped > 0:  # ---delete
        #     print(f"!!! 警告 !!! 有 {num_clamped} 个检索索引越界并被强行截断。")
        #     print("这会导致检索到错误的邻居。建议重新生成对应 Pred Len 的索引文件！")

        dataset_obj.reference_idx = torch.clamp(dataset_obj.reference_idx, min=0, max=max_db_idx)
        print(f"[{flag_name}] RAG Index Loaded: {idx_file} | Shape: {dataset_obj.reference_idx.shape}")
    else:
        print(f"Warning: RAG enabled but index file NOT found: {idx_full_path}. RAG disabled for this dataset.")
        dataset_obj.use_rag = False
def get_rag_sample_correct(dataset_obj, index):
    retrieved_seqs = []

    ref_idx_tensor = dataset_obj.reference_idx

    # remove top-1
    # is_train = hasattr(dataset_obj, 'set_type') and dataset_obj.set_type == 0
    # # print(f"Debug: set_type={dataset_obj.set_type}, is_train={is_train}")
    # offset = 1 if is_train else 0
    offset = 0

    if ref_idx_tensor.dim() == 2:
        max_available_k = ref_idx_tensor.shape[1]
    else:  # 1D
        max_available_k = 5

    required_k = dataset_obj.top_k + offset
    if required_k > max_available_k:
        offset = 0

    if ref_idx_tensor.dim() == 2:
        for k in range(dataset_obj.top_k):
            real_k_idx = k + offset
            neighbor_idx = int(ref_idx_tensor[index, real_k_idx])

            r_start = neighbor_idx
            r_stop = neighbor_idx + dataset_obj.seq_len + dataset_obj.pred_len

            seq_ref = dataset_obj.database[r_start:r_stop]
            retrieved_seqs.append(seq_ref)

    elif ref_idx_tensor.dim() == 1:
        saved_top_k = 5
        start_pos = index * saved_top_k

        for k in range(dataset_obj.top_k):
            real_k_idx = k + offset
            neighbor_idx = int(ref_idx_tensor[start_pos + real_k_idx])

            r_start = neighbor_idx
            r_stop = neighbor_idx + dataset_obj.seq_len + dataset_obj.pred_len

            seq_ref = dataset_obj.database[r_start:r_stop]
            retrieved_seqs.append(seq_ref)
    else:
        raise ValueError(f"Unsupported reference index shape: {ref_idx_tensor.shape}")

    return np.stack(retrieved_seqs, axis=0)

def get_rag_sample(dataset_obj, index):
    retrieved_seqs = []

    ref_idx_tensor = dataset_obj.reference_idx

    if ref_idx_tensor.dim() == 2:
        for k in range(dataset_obj.top_k):
            neighbor_idx = int(ref_idx_tensor[index, k])
            r_start = neighbor_idx
            r_stop = neighbor_idx + dataset_obj.seq_len + dataset_obj.pred_len

            seq_ref = dataset_obj.database[r_start:r_stop]
            retrieved_seqs.append(seq_ref)

    elif ref_idx_tensor.dim() == 1:
        saved_top_k = 5
        start_pos = index * saved_top_k

        for k in range(dataset_obj.top_k):
            neighbor_idx = int(ref_idx_tensor[start_pos + k])

            r_start = neighbor_idx
            r_stop = neighbor_idx + dataset_obj.seq_len + dataset_obj.pred_len

            seq_ref = dataset_obj.database[r_start:r_stop]
            retrieved_seqs.append(seq_ref)
    else:
        raise ValueError(f"Unsupported reference index shape: {ref_idx_tensor.shape}")

    # [TopK, Seq+Pred, D]
    return np.stack(retrieved_seqs, axis=0)

class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 use_rag=False, top_k=3, retrieval_path='./data/retrieval/',sundial_cache_path='./data/sundial_cache/'):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.use_rag = use_rag
        self.top_k = top_k
        self.retrieval_path = retrieval_path
        self.sundial_cache_path = sundial_cache_path

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # --- RAG Setup ---
        self.database = data[border1s[0]:border2s[0]]
        data_name = self.data_path.split('.')[0]
        flag_name = ['train', 'val', 'test'][self.set_type]
        load_rag_index(self, flag_name, data_name, self.pred_len)
        # -----------------

        # Sundial Cache Loading ---  # cached filename: {data_name}_{flag}_sundial_cache.npy
        cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_sundial_cache.npy")  # Sundial
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_timer_cache.npy")  # timer
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_chronos2_cache.npy")  # Chronos2

        if os.path.exists(cache_file):
            self.sundial_cache = np.load(cache_file, mmap_mode='r')
            print(f"[{flag_name}] Sundial Cache Loaded: {cache_file} | Shape: {self.sundial_cache.shape}")

            expected_len = len(data[border1:border2]) - self.seq_len - self.pred_len + 1
            if len(self.sundial_cache) != expected_len:
                print(
                    f"Warning: Cache length ({len(self.sundial_cache)}) != Dataset length ({expected_len}). Check generation logic.")
        else:
            print(f"Warning: Sundial cache file not found: {cache_file}. Returning zeros.")
            self.sundial_cache = None
        # ------------------------------------

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # get Sundial Cache
        if self.sundial_cache is not None:
            seq_sundial = torch.from_numpy(self.sundial_cache[index].copy()).float()
        else:
            print('No cached sundial outputs!')
            N = seq_x.shape[1]
            seq_sundial = torch.zeros((N, self.pred_len)).float()
        # --------------------------------

        if self.use_rag:
            seq_retrieved = get_rag_sample_correct(self, index)  # get_rag_sample
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_retrieved, seq_sundial

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t',
                 use_rag=False, top_k=3, retrieval_path='./data/retrieval/',sundial_cache_path='./data/sundial_cache/'):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.use_rag = use_rag
        self.top_k = top_k
        self.retrieval_path = retrieval_path
        self.sundial_cache_path = sundial_cache_path

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # --- RAG Setup ---
        self.database = data[border1s[0]:border2s[0]]
        data_name = self.data_path.split('.')[0]
        flag_name = ['train', 'val', 'test'][self.set_type]
        load_rag_index(self, flag_name, data_name, self.pred_len)
        # -----------------

        # Sundial Cache Loading ---  # cached filename: {data_name}_{flag}_sundial_cache.npy
        cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_sundial_cache.npy")  # Sundial
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_timer_cache.npy")  # timer
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_chronos2_cache.npy")  # Chronos2

        if os.path.exists(cache_file):
            self.sundial_cache = np.load(cache_file, mmap_mode='r')
            print(f"[{flag_name}] Sundial Cache Loaded: {cache_file} | Shape: {self.sundial_cache.shape}")

            expected_len = len(data[border1:border2]) - self.seq_len - self.pred_len + 1
            if len(self.sundial_cache) != expected_len:
                print(
                    f"Warning: Cache length ({len(self.sundial_cache)}) != Dataset length ({expected_len}). Check generation logic.")
        else:
            print(f"Warning: Sundial cache file not found: {cache_file}. Returning zeros.")
            self.sundial_cache = None
        # ------------------------------------

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # get Sundial Cache ---
        if self.sundial_cache is not None:
            seq_sundial = torch.from_numpy(self.sundial_cache[index].copy()).float()
        else:
            print('No cached sundial outputs!')
            N = seq_x.shape[1]
            seq_sundial = torch.zeros((N, self.pred_len)).float()
        # --------------------------------

        if self.use_rag:
            seq_retrieved = get_rag_sample_correct(self, index)  # get_rag_sample
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_retrieved, seq_sundial

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 use_rag=False, top_k=3, retrieval_path='./data/retrieval/',sundial_cache_path='./data/sundial_cache/'):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.use_rag = use_rag
        self.top_k = top_k
        self.retrieval_path = retrieval_path
        self.sundial_cache_path = sundial_cache_path

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # --- RAG Setup ---
        self.database = data[border1s[0]:border2s[0]]
        data_name = self.data_path.split('.')[0]
        flag_name = ['train', 'val', 'test'][self.set_type]
        load_rag_index(self, flag_name, data_name, self.pred_len)
        # -----------------

        # Sundial Cache Loading ---  # cached filename: {data_name}_{flag}_sundial_cache.npy
        cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_sundial_cache.npy")  # Sundial
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_timer_cache.npy")  # timer
        # cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_chronos2_cache.npy")  # Chronos2

        if os.path.exists(cache_file):
            self.sundial_cache = np.load(cache_file, mmap_mode='r')
            print(f"[{flag_name}] Sundial Cache Loaded: {cache_file} | Shape: {self.sundial_cache.shape}")

            expected_len = len(data[border1:border2]) - self.seq_len - self.pred_len + 1
            if len(self.sundial_cache) != expected_len:
                print(
                    f"Warning: Cache length ({len(self.sundial_cache)}) != Dataset length ({expected_len}). Check generation logic.")
        else:
            print(f"Warning: Sundial cache file not found: {cache_file}. Returning zeros.")
            self.sundial_cache = None
        # ------------------------------------

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # get Sundial Cache ---
        if self.sundial_cache is not None:
            seq_sundial = torch.from_numpy(self.sundial_cache[index].copy()).float()
        else:
            print('No cached sundial outputs!')
            N = seq_x.shape[1]
            seq_sundial = torch.zeros((N, self.pred_len)).float()
        # --------------------------------

        if self.use_rag:
            seq_retrieved = get_rag_sample_correct(self, index)  # get_rag_sample
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_retrieved, seq_sundial

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_PEMS(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='PEMS04.npz',
                 target='OT', scale=True, timeenc=0, freq='h',
                 use_rag=False, top_k=3, retrieval_path='./data/retrieval/',
                 sundial_cache_path='./data/sundial_cache/'):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.use_rag = use_rag
        self.top_k = top_k
        self.retrieval_path = retrieval_path
        self.sundial_cache_path = sundial_cache_path

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        data_file = os.path.join(self.root_path, self.data_path)
        data = np.load(data_file, allow_pickle=True)
        data = data['data'][:, :, 0]

        train_ratio = 0.6
        valid_ratio = 0.2
        train_data = data[:int(train_ratio * len(data))]
        valid_data = data[int(train_ratio * len(data)): int((train_ratio + valid_ratio) * len(data))]
        test_data = data[int((train_ratio + valid_ratio) * len(data)):]
        total_data = [train_data, valid_data, test_data]

        # --- RAG Setup ---
        if self.scale:
            self.scaler.fit(train_data)
            self.database = self.scaler.transform(train_data)
            data = self.scaler.transform(total_data[self.set_type])
        else:
            self.database = train_data
            data = total_data[self.set_type]

        data_name = self.data_path.split('.')[0]
        flag_name = ['train', 'val', 'test'][self.set_type]

        load_rag_index(self, flag_name, data_name, self.pred_len)
        # -----------------

        df = pd.DataFrame(data)
        df = df.fillna(method='ffill', limit=len(df)).fillna(method='bfill', limit=len(df)).values

        self.data_x = df
        self.data_y = df

        # load Sundial Cache ---
        # {data_name}_{flag}_sundial_cache.npy
        cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_sundial_cache.npy")

        if os.path.exists(cache_file): # 使用 mmap_mode='r' 零拷贝读取
            self.sundial_cache = np.load(cache_file, mmap_mode='r')
            print(f"[{flag_name}] Sundial Cache Loaded: {cache_file} | Shape: {self.sundial_cache.shape}")

            expected_len = len(self.data_x) - self.seq_len - self.pred_len + 1
            if len(self.sundial_cache) != expected_len:
                print(
                    f"Warning: Cache length ({len(self.sundial_cache)}) != Dataset length ({expected_len}). Check generation.")
        else:
            print(f"Warning: Sundial cache not found at {cache_file}. Returning zeros.")
            self.sundial_cache = None
        # --------------------------------

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = torch.zeros((seq_x.shape[0], 1))
        seq_y_mark = torch.zeros((seq_x.shape[0], 1))

        if self.sundial_cache is not None:
            seq_sundial = torch.from_numpy(self.sundial_cache[index].copy()).float()
        else:
            N = seq_x.shape[1]
            seq_sundial = torch.zeros((N, self.pred_len)).float()
        # -------------------------------

        if self.use_rag:
            seq_retrieved = get_rag_sample_correct(self, index)
            # 返回 6 个元素
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_retrieved, seq_sundial

        return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_sundial

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Solar(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='Solar.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 use_rag=False, top_k=3, retrieval_path='./data/retrieval/',sundial_cache_path='./data/sundial_cache/'):
        # size [seq_len, label_len, pred_len]
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.use_rag = use_rag
        self.top_k = top_k
        self.retrieval_path = retrieval_path
        self.sundial_cache_path = sundial_cache_path

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = []
        with open(os.path.join(self.root_path, self.data_path), "r", encoding='utf-8') as f:
            for line in f.readlines():
                line = line.strip('\n').split(',')
                data_line = np.stack([float(i) for i in line])
                df_raw.append(data_line)
        df_raw = np.stack(df_raw, 0)
        df_raw = pd.DataFrame(df_raw)

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_valid = int(len(df_raw) * 0.1)
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_valid, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        df_data = df_raw.values

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data)
            data = self.scaler.transform(df_data)
        else:
            data = df_data

        # --- RAG Setup ---
        self.database = data[border1s[0]:border2s[0]]
        data_name = 'Solar'
        flag_name = ['train', 'val', 'test'][self.set_type]
        load_rag_index(self, flag_name, data_name,self.pred_len)
        # -----------------

        # Sundial Cache Loading ---  # cached filename: {data_name}_{flag}_sundial_cache.npy
        cache_file = os.path.join(self.sundial_cache_path, f"{data_name}_{flag_name}_sundial_cache.npy")

        if os.path.exists(cache_file):
            self.sundial_cache = np.load(cache_file, mmap_mode='r')
            print(f"[{flag_name}] Sundial Cache Loaded: {cache_file} | Shape: {self.sundial_cache.shape}")

            expected_len = len(data[border1:border2]) - self.seq_len - self.pred_len + 1
            if len(self.sundial_cache) != expected_len:
                print(
                    f"Warning: Cache length ({len(self.sundial_cache)}) != Dataset length ({expected_len}). Check generation logic.")
        else:
            print(f"Warning: Sundial cache file not found: {cache_file}. Returning zeros.")
            self.sundial_cache = None
        # ------------------------------------

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = torch.zeros((seq_x.shape[0], 1))
        seq_y_mark = torch.zeros((seq_x.shape[0], 1))

        # load Sundial Cache ---
        if self.sundial_cache is not None:
            seq_sundial = torch.from_numpy(self.sundial_cache[index].copy()).float()
        else:
            print('No cached sundial outputs!')
            N = seq_x.shape[1]
            seq_sundial = torch.zeros((N, self.pred_len)).float()
        # --------------------------------

        if self.use_rag:
            seq_retrieved = get_rag_sample_correct(self, index)  # get_rag_sample
            return seq_x, seq_y, seq_x_mark, seq_y_mark, seq_retrieved, seq_sundial

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None,
                 **kwargs):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        
        assert flag in ['pred']

        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)