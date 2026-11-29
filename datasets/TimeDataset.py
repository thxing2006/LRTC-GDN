import torch
from torch.utils.data import Dataset


class TimeDataset(Dataset):

    def __init__(self, raw_data, edge_index, mode='train', config=None):
        self.edge_index = edge_index
        self.mode = mode
        self.config = config

        x_data = raw_data[:-1]
        labels = raw_data[-1]

        self.data = torch.tensor(x_data, dtype=torch.double)
        self.labels = torch.tensor(labels, dtype=torch.double)

        self.slide_win = config['slide_win']
        self.slide_stride = config['slide_stride']
        self.node_num, self.time_len = self.data.shape

        if mode == 'train':
            self.index_list = list(range(self.slide_win, self.time_len, self.slide_stride))
        else:
            self.index_list = list(range(self.slide_win, self.time_len))

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, idx):
        i = self.index_list[idx]

        ft = self.data[:, i - self.slide_win:i]
        target = self.data[:, i]
        label = self.labels[i]

        ft = ft.contiguous()

        if self.mode == 'train':
            return ft, target, label, self.edge_index.long(), i
        else:
            return ft, target, label, self.edge_index.long()
