# TITRec: Target-Interaction-Time Fusion for Sequential Recommendation Based on Temporal State Modulated Mamba

Official implementation of “TITRec: Target-Interaction-Time Fusion for Sequential Recommendation Based on Temporal State Modulated Mamba.”


## Dataset Statistics

Statistics for the datasets used in our experiments.

| Dataset    | Users    | Items      | Interactions  | Sparsity | Avg. Interactions Per User | Avg. Interactions Per Item |
|------------|----------|------------|---------------|----------|----------------------------|----------------------------|
| Beauty     | 22,363    | 12,101      | 198,502        | 99.93\%  | 8.88                       | 16.40                      |
| Games      | 54,955    | 17,256      | 494,934        | 99.95\%  | 9.01                       | 28.68                      |
| Supplies   | 236,506   | 42,351      | 2,093,662       | 99.98\%  | 8.85                       | 49.44                      |
| Scientific | 10,646    | 4,991       | 74,357         | 99.86\%  | 6.98                       | 14.90                      |
| ML-1M      | 6,040     | 3,416       | 999,611        | 95.16\%  | 165.50                     | 292.63                     |
| Yelp       | 213,170  | 94,304     | 3,277,932     | 99.98%   | 15.38                      | 34.76                      |

## Reproducing the Results

### 1. Set Up the Environment

**Requirements:**

* Python 3.10.22
* CUDA 12.8

Install the dependencies from `requirements.txt`:

```
conda install --yes --file requirements.txt
```

You may need to install a PyTorch version compatible with your CUDA version.

### 2. Download the Open-Source Pretrained Language Model

Download [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5):

```
   ├── bge-base-en-v1.5
   │ ├── config.json
   │ ├── config_sentence_transformers.json
   │ ├── model.safetensors
   │ ├── ...
```

### 3. Download the Datasets

Download the datasets from [this Google Drive folder](https://drive.google.com/drive/folders/1aJ9D_hqlYxOxvAirfzjhs5SQnBuKbgPq?usp=sharing). The directory structure should look like this:

```
   ├── dataset
   │ ├── amazon-beauty
   │ │ ├── amazon-beauty.inter
   │ │ ├── amazon-beauty.item
   │ ├── Amazon_Video_Games
   │ │ ├── ...
   │ ├── Amazon_Pet_Supplies
   │ │ ├── ...
   │ ├── Amazon_Industrial_and_Scientific
   │ │ ├── ...
   │ ├── ml-1m
   │ │ ├── ...
   │ ├── yelp2018
   │ │ ├── ...
```

Set `data_path` in the relevant `config/data/*.yaml` file to the parent directory containing the dataset folders. For example:

```yaml
data_path: /path/to/dataset/
```

### 4. Train and Evaluate the Model

Run the following command from the repository root. Optional arguments:

```bash
python run_custrainer.py
```

  - `--data_config_file`: dataset configuration filename in `config/data/` (default: `beauty.yaml`).
  - `--model_config_file`: model configuration filename in `config/model/` (default: `TITRec.yaml`).
