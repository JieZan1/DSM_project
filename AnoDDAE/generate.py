import yaml
import os

def generate_dataset_yaml():
    """Generate a dataset.yaml file with all the specified datasets."""
    
    npz_files = [
        "10_cover.npz", "11_donors.npz", "12_fault.npz", "13_fraud.npz", "14_glass.npz",
        "15_Hepatitis.npz", "16_http.npz", "17_InternetAds.npz", "18_Ionosphere.npz", "19_landsat.npz",
        "1_ALOI.npz", "20_letter.npz", "21_Lymphography.npz", "22_magic.gamma.npz", "23_mammography.npz",
        "24_mnist.npz", "25_musk.npz", "26_optdigits.npz", "27_PageBlocks.npz", "28_pendigits.npz",
        "29_Pima.npz", "2_annthyroid.npz", "30_satellite.npz", "31_satimage-2.npz", "32_shuttle.npz",
        "33_skin.npz", "34_smtp.npz", "35_SpamBase.npz", "36_speech.npz", "37_Stamps.npz",
        "38_thyroid.npz", "39_vertebral.npz", "3_backdoor.npz", "40_vowels.npz", "41_Waveform.npz",
        "42_WBC.npz", "43_WDBC.npz", "44_Wilt.npz", "45_wine.npz", "46_WPBC.npz",
        "47_yeast.npz", "4_breastw.npz", "5_campaign.npz", "6_cardio.npz", "7_Cardiotocography.npz",
        "8_celeba.npz", "9_census.npz"
    ]
    
    # Create dataset configuration
    dataset_config = {
        'datasets': []
    }
    
    # Add each dataset as a separate entry
    for npz_file in sorted(npz_files):  # Sort for better organization
        dataset_name = npz_file.replace('.npz', '')
        dataset_entry = {
            'name': npz_file,
            'id': dataset_name,
            'path': 'ad_bench',  # Assuming same path structure as the original config
            'normalize': True,
            'format': 'npz'
        }
        dataset_config['datasets'].append(dataset_entry)
    
    # Write to dataset.yaml
    with open('dataset.yaml', 'w') as file:
        yaml.dump(dataset_config, file, default_flow_style=False, indent=2, sort_keys=False)
    
    print(f"dataset.yaml has been generated with {len(npz_files)} datasets!")
    return dataset_config

def generate_simple_dataset_yaml():
    """Generate a simpler dataset.yaml file with just the list of files."""
    
    npz_files = [
        "10_cover.npz", "11_donors.npz", "12_fault.npz", "13_fraud.npz", "14_glass.npz",
        "15_Hepatitis.npz", "16_http.npz", "17_InternetAds.npz", "18_Ionosphere.npz", "19_landsat.npz",
        "1_ALOI.npz", "20_letter.npz", "21_Lymphography.npz", "22_magic.gamma.npz", "23_mammography.npz",
        "24_mnist.npz", "25_musk.npz", "26_optdigits.npz", "27_PageBlocks.npz", "28_pendigits.npz",
        "29_Pima.npz", "2_annthyroid.npz", "30_satellite.npz", "31_satimage-2.npz", "32_shuttle.npz",
        "33_skin.npz", "34_smtp.npz", "35_SpamBase.npz", "36_speech.npz", "37_Stamps.npz",
        "38_thyroid.npz", "39_vertebral.npz", "3_backdoor.npz", "40_vowels.npz", "41_Waveform.npz",
        "42_WBC.npz", "43_WDBC.npz", "44_Wilt.npz", "45_wine.npz", "46_WPBC.npz",
        "47_yeast.npz", "4_breastw.npz", "5_campaign.npz", "6_cardio.npz", "7_Cardiotocography.npz",
        "8_celeba.npz", "9_census.npz"
    ]
    
    # Simple structure - just a list of datasets
    dataset_config = {
        'npz_files': sorted(npz_files),
        'base_path': 'ad_bench',
        'total_datasets': len(npz_files)
    }
    
    # Write to dataset.yaml
    with open('dataset.yaml', 'w') as file:
        yaml.dump(dataset_config, file, default_flow_style=False, indent=2, sort_keys=False)
    
    print(f"Simple dataset.yaml has been generated with {len(npz_files)} datasets!")
    return dataset_config

def generate_config_for_each_dataset():
    """Generate individual config files for each dataset."""
    
    npz_files = [
        "10_cover.npz", "11_donors.npz", "12_fault.npz", "13_fraud.npz", "14_glass.npz",
        "15_Hepatitis.npz", "16_http.npz", "17_InternetAds.npz", "18_Ionosphere.npz", "19_landsat.npz",
        "1_ALOI.npz", "20_letter.npz", "21_Lymphography.npz", "22_magic.gamma.npz", "23_mammography.npz",
        "24_mnist.npz", "25_musk.npz", "26_optdigits.npz", "27_PageBlocks.npz", "28_pendigits.npz",
        "29_Pima.npz", "2_annthyroid.npz", "30_satellite.npz", "31_satimage-2.npz", "32_shuttle.npz",
        "33_skin.npz", "34_smtp.npz", "35_SpamBase.npz", "36_speech.npz", "37_Stamps.npz",
        "38_thyroid.npz", "39_vertebral.npz", "3_backdoor.npz", "40_vowels.npz", "41_Waveform.npz",
        "42_WBC.npz", "43_WDBC.npz", "44_Wilt.npz", "45_wine.npz", "46_WPBC.npz",
        "47_yeast.npz", "4_breastw.npz", "5_campaign.npz", "6_cardio.npz", "7_Cardiotocography.npz",
        "8_celeba.npz", "9_census.npz"
    ]
    
    # Base config template
    base_config = {
        'seed': 111,
        'train': {
            'setting': 'semi-supervised',
            'lr': 0.001,
            'epochs': 1000,
            'eval_epochs': 10,
            'batch_size': 128
        },
        'data': {
            'name': '',  # Will be filled for each dataset
            'path': 'ad_bench',
            'normalize': True
        },
        'model': {
            'hidden_dim': [512, 256, 128, 128, 256, 512],
            'activation': 'lrelu'
        },
        'diffusion': {
            'num_timesteps': 50,
            'beta_start': 0.001,
            'beta_end': 1.0,
            'scheduler': 'linear',
            'time_emb_dim': 4,
            'time_emb_type': 'sinusoidal'
        }
    }
    
    # Create configs directory if it doesn't exist
    os.makedirs('configs', exist_ok=True)
    
    # Generate config for each dataset
    for npz_file in npz_files:
        config = base_config.copy()
        config['data'] = config['data'].copy()  # Deep copy the data section
        config['data']['name'] = npz_file
        
        dataset_name = npz_file.replace('.npz', '')
        config_filename = f'configs/{dataset_name}.yaml'
        
        with open(config_filename, 'w') as file:
            yaml.dump(config, file, default_flow_style=True, indent=2, sort_keys=False)
    
    print(f"Generated {len(npz_files)} individual config files in 'configs/' directory!")

if __name__ == "__main__":
    print("Choose an option:")
    print("1. Generate dataset.yaml with detailed structure")
    print("2. Generate simple dataset.yaml with file list")
    print("3. Generate individual config files for each dataset")
    
    choice = input("Enter choice (1/2/3) or press Enter for option 1: ").strip()
    
    if choice == "2":
        generate_simple_dataset_yaml()
    elif choice == "3":
        generate_config_for_each_dataset()
    else:
        generate_dataset_yaml()
    
    print("Done!")