import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class HAM10000(Dataset):
    def __init__(self, img_dir, csv_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.df = pd.read_csv(csv_file)

        # Map dx (diagnosis) to numeric labels
        self.diagnosis_to_idx = {d:i for i,d in enumerate(self.df['dx'].unique())}
        self.idx_to_diagnosis = {i:d for d,i in self.diagnosis_to_idx.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])  # <-- use filename instead of image_id
        img = Image.open(img_path).convert('RGB')
        label = self.diagnosis_to_idx[row['dx']]  # use diagnosis as class

        if self.transform:
            img = self.transform(img)
        return img, label
