import argparse
import yaml
import numpy as np
import torch

# from src.model import AnomalyDetector
from src.data import load_data, split_data
from src.utils import set_seed, normalize_data, evaluate_anomaly_detection, get_batch_size, normalize_data_old
from src.model import DDAE, DiffusionScheduler
from src.model_gaussian_noise import GDAE


def parse_args():
    parser = argparse.ArgumentParser(description="Run anomaly detection experiment.")
    parser.add_argument('--config', type=str, default='src/config.yaml',
                        help='Path to the config file.')
    parser.add_argument('--model', type=str, default='GDAE',
                        help='DDAE or GDAE')
    parser.add_argument('--point_selection', type=str, default='random',
                        help='random, low or high. For metric point sampling')
    return parser.parse_args()


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

print("here")
args = parse_args()
config = load_config(args.config)
model_name = args.model
point_selection = args.point_selection
seed = config.get('seed', 111)

# Set seed for reproducibility
set_seed(0)

# Load data
X, y = load_data(config['data']['path'], config['data']['name'], max_num=50000)
# normalize data
x_train,x_test, y_train, y_test = normalize_data(X,y)
# split data

# X = normalize_data_old(X)
# # split data
# x_train, x_test, y_train, y_test = split_data(X, y, train_setting=config['train']['setting'], random_state=seed)


# convert to tensors
x_train = torch.tensor(x_train, dtype=torch.float32)
x_test = torch.tensor(x_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

# Initialize and train model
if model_name == "DDAE":
    model = DDAE(
        input_dim=x_train.shape[1],
        hidden_dim=config['model']['hidden_dim'],
        activation=config['model']['activation'],
        num_timesteps=config['diffusion']['num_timesteps'],
        beta_start=config['diffusion']['beta_start'],
        beta_end=config['diffusion']['beta_end'],
        scheduler=config['diffusion']['scheduler'],
        time_emb_dim=config['diffusion']['time_emb_dim'],
        time_emb_type=config['diffusion']['time_emb_type'],
        epochs=config['train']['epochs'],
        batch_size=get_batch_size(X.shape[0]),
        learning_rate=config['train']['lr'],
        eval_epochs= config['train']['eval_epochs']
        )
elif model_name == "GDAE_time_embedding":
    model = GDAE(
        input_dim=x_train.shape[1],
        hidden_dim=config['model']['hidden_dim'],
        activation=config['model']['activation'],
        num_timesteps=config['diffusion']['num_timesteps'],
        beta_start=config['diffusion']['beta_start'],
        beta_end=config['diffusion']['beta_end'],
        scheduler=config['diffusion']['scheduler'],
        time_emb_dim=config['diffusion']['time_emb_dim'],
        time_emb_type=config['diffusion']['time_emb_type'],
        epochs=config['train']['epochs'],
        batch_size=get_batch_size(X.shape[0]),
        learning_rate=config['train']['lr'],
        eval_epochs= config['train']['eval_epochs'],
        point_selection=point_selection
        )
elif model_name == "GDAE_no_annealing":
    model = GDAE(
        input_dim=x_train.shape[1],
        hidden_dim=config['model']['hidden_dim'],
        activation=config['model']['activation'],
        num_timesteps=config['diffusion']['num_timesteps'],
        beta_start=config['diffusion']['beta_start'],
        beta_end=config['diffusion']['beta_end'],
        scheduler=config['diffusion']['scheduler'],
        time_emb_dim=0,
        time_emb_type=config['diffusion']['time_emb_type'],
        epochs=config['train']['epochs'],
        batch_size=get_batch_size(X.shape[0]),
        learning_rate=config['train']['lr'],
        eval_epochs= config['train']['eval_epochs'],
        no_annealing=True,
        point_selection=point_selection
        )
else:
    model = GDAE(
        input_dim=x_train.shape[1],
        hidden_dim=config['model']['hidden_dim'],
        activation=config['model']['activation'],
        num_timesteps=config['diffusion']['num_timesteps'],
        beta_start=config['diffusion']['beta_start'],
        beta_end=config['diffusion']['beta_end'],
        scheduler=config['diffusion']['scheduler'],
        time_emb_dim=0,
        time_emb_type=config['diffusion']['time_emb_type'],
        epochs=config['train']['epochs'],
        batch_size=get_batch_size(X.shape[0]),
        learning_rate=config['train']['lr'],
        eval_epochs= config['train']['eval_epochs'],
        no_annealing=False,
        point_selection=point_selection
        )


print("Batch size:", get_batch_size(X.shape[0]))
model.fit(x_train, x_test, y_train, y_test,name=config['data']['name'])

# Predict anomaly scores
scores = model.predict(x_test)

# Evaluate
results = evaluate_anomaly_detection(scores=scores.numpy(), labels=y_test.numpy())
print("Evaluation Results:")
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")

with open("result.csv", "a") as File:
    File.write(f"{config['data']['name']},")
    for metric, value in results.items():
        File.write(f"{value:.4f},")
    File.write(f"\n")
    
