'''
    Dataset for lab 2.

    TODO: replace this stub with the lab's real dataset.

    Notebooks in this directory import from here directly (`from dataset import
    Lab2Dataset`) because Jupyter puts the notebook's own folder on sys.path.
    To pull SDO data from the Surya archive instead of writing a loader from
    scratch, see hss_common/surya and notebooks/surya_data_quickstart.ipynb.
'''

import numpy as np
from torch.utils.data import Dataset


class Lab2Dataset(Dataset):
    '''
        TODO: describe what this dataset yields and where the data comes from.
    '''
    def __init__(self, data_path: str, datatype=np.float32):
        '''
            Args:
                data_path (str): path to the folder containing the data
                datatype (numpy.dtype): datatype to use for the samples
        '''
        self.data_path = data_path
        self.datatype = datatype
        # TODO: build the list of samples, e.g. glob the data_path.
        self.samples = []

    def __len__(self):
        '''
            Returns:
                int: number of samples in the dataset
        '''
        return len(self.samples)

    def __getitem__(self, idx):
        '''
            Args:
                idx (int): index of the sample to retrieve

            Returns:
                TODO: describe the return value
        '''
        raise NotImplementedError("TODO: load and return sample `idx`")
